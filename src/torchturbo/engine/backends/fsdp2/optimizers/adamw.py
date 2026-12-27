"""AdamW construction and optimizer-state CPU offload for FSDP2."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from itertools import chain, groupby
from typing import Any, Union

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer

from .....logging import get_logger
from .....runtime import DeviceRuntime, TurboDevice
from ....optimizers.plan import ParamGroup
from ..config import CPUOffloadConfig, CPUOffloadMode
from .state import wrap_cpu_state

__all__ = [
    "AdamWSwap",
    "prepare_fsdp_adamw_optimizer",
]

logger = get_logger(__name__)

_FATAL, _OOM, _OK = 0, 1, 2


def prepare_fsdp_adamw_optimizer(
    groups: Sequence[ParamGroup],
    optimizer_kwargs: Mapping[str, Any],
    *,
    device_runtime: DeviceRuntime,
    cpu_offload: CPUOffloadConfig,
    split_param_groups: Callable[
        [Sequence[Mapping[str, Any]]],
        list[dict[str, Any]],
    ],
) -> Optimizer:
    """Build native AdamW, or AdamWSwap under optimizer-state offload.

    Native AdamW plans and the Muon fallback both use this function, so they
    apply the same offload policy and FSDP topology split.
    """
    param_groups = split_param_groups(
        tuple(group.get_optimizer_param_group() for group in groups)
    )
    options = dict(optimizer_kwargs)
    if cpu_offload.enabled and cpu_offload.mode is CPUOffloadMode.OPTIMIZER:
        # AdamWSwap always runs the fused kernel and has no fused option.
        options.pop("fused", None)
        return AdamWSwap(
            param_groups,
            **options,
            device_runtime=device_runtime,
            optimizer_memory_fraction=cpu_offload.optimizer_memory_fraction,
            param_names={
                param: name
                for group in groups
                for name, param in group.params_by_fqn.items()
            },
        )
    return torch.optim.AdamW(param_groups, **options)


class DeviceWorkspace:
    """Byte-backed temporary device storage that yields typed tensor views."""

    _ALIGNMENT_BYTES = 16

    def __init__(
        self,
        device_runtime: DeviceRuntime,
        capacity_bytes: int,
    ) -> None:
        """Reserve temporary device storage for the selected workspace plan."""
        self._storage: torch.Tensor | None = None
        if device_runtime.turbo_device is TurboDevice.CPU:
            return

        if capacity_bytes < self._ALIGNMENT_BYTES:
            raise RuntimeError(f"workspace capacity {capacity_bytes} bytes is too small")
        self._storage = torch.empty(
            capacity_bytes, dtype=torch.uint8, device=device_runtime.device
        )

    @property
    def is_available(self) -> bool:
        return self._storage is not None

    def _require_storage(self) -> torch.Tensor:
        if self._storage is None:
            raise RuntimeError("workspace is unavailable")
        return self._storage

    @property
    def device(self) -> torch.device:
        return self._require_storage().device

    @property
    def capacity_bytes(self) -> int:
        return self._require_storage().numel()

    @classmethod
    def align(cls, offset: int) -> int:
        alignment = cls._ALIGNMENT_BYTES
        return (offset + alignment - 1) // alignment * alignment

    def view_like(self, offset: int, tensor: torch.Tensor) -> torch.Tensor:
        nbytes = tensor.numel() * tensor.element_size()
        if offset % tensor.element_size() != 0:
            raise ValueError("workspace offset is not aligned for tensor dtype")
        if offset + nbytes > self.capacity_bytes:
            raise RuntimeError("workspace capacity exceeded")
        raw = self._require_storage().narrow(0, offset, nbytes)
        return raw.view(tensor.dtype).view(tensor.shape)


def _reduce_min(tensor: Tensor) -> None:
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=dist.group.WORLD)


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, (torch.OutOfMemoryError, MemoryError)):
        return True
    if isinstance(exc, RuntimeError):
        message = str(exc).lower()
        return "out of memory" in message or "can't allocate memory" in message
    return False


def _clear_tracebacks(exc: BaseException) -> BaseException:
    """Release temporary tensors held by chained exceptions before retrying."""
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending:
        error = pending.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        error.__traceback__ = None
        pending.extend((error.__cause__, error.__context__))
    return exc


class AdamWSwapMixin:
    """Run AdamW with CPU-resident optimizer state."""

    state_keys = ("exp_avg", "exp_avg_sq")

    def __init__(
        self,
        device_runtime: DeviceRuntime,
        optimizer_memory_fraction: float | None = None,
        param_names: Mapping[torch.Tensor, str] | None = None,
    ) -> None:
        self.device_runtime = device_runtime
        self.optimizer_memory_fraction = optimizer_memory_fraction
        self.param_to_name_map = (
            dict(param_names) if param_names is not None else {}
        )
        self.param_to_cpu_states_map = {}
        self.param_to_step_map = {}
        self.workspace: DeviceWorkspace | None = None
        self._pipeline = None
        self._tuned_workspace_plan: tuple[int, int] | None = None
        self._tuned_workspace_shape: tuple[int, int] | None = None
        self._workspace_update_failed = False
        self._checkpoint_meshes: dict[DeviceMesh, DeviceMesh] = {}
        self._opt_states_initialization()

    @property
    def _pin_memory(self) -> bool:
        return self.device_runtime.device.type != "cpu"

    def release_workspace(self) -> None:
        """Synchronize and release the workspace."""
        if self.workspace is None:
            return
        self.device_runtime.synchronize()
        capacity_mib = self.workspace.capacity_bytes // (1024 * 1024)
        self.workspace = None
        logger.info_rank0(
            "FSDP2 workspace released: capacity=%d MiB",
            capacity_mib,
        )

    def _opt_states_initialization(self) -> None:
        """Zero the swap state and publish it under ``self.state``, to avoid
        the helper faking a zero-grad / lr-0 ``step()``, which would decay the
        CPU moments and bump the step counters on every checkpoint save/load.
        """
        for group in self.param_groups:
            for param in group["params"]:
                local_param = param.to_local() if isinstance(param, DTensor) else param
                cpu_state = {
                    key: torch.empty_like(
                        local_param,
                        device="cpu",
                        pin_memory=self.optimizer_memory_fraction != 0 and self._pin_memory,
                    ).zero_()
                    for key in self.state_keys
                }
                step = torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=(
                        "cpu"
                        if self.optimizer_memory_fraction == 0
                        else local_param.device
                    ),
                )
                state = {"step": step, **cpu_state}
                self.state[param] = state
                self.param_to_cpu_states_map[param] = state
                self.param_to_step_map[param] = step

    def _run_adamw(
        self,
        params: list[torch.Tensor],
        grads: list[torch.Tensor],
        exp_avgs: list[torch.Tensor],
        exp_avg_sqs: list[torch.Tensor],
        steps: list[torch.Tensor],
        group: dict,
    ) -> None:
        beta1, beta2 = group["betas"]
        torch._fused_adamw_(
            params,
            grads,
            exp_avgs,
            exp_avg_sqs,
            [],
            steps,
            lr=group["lr"],
            beta1=beta1,
            beta2=beta2,
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            amsgrad=False,
            maximize=group["maximize"],
        )

    def _parameter_name(self, param: torch.Tensor) -> str:
        return self.param_to_name_map.get(param, "<unnamed parameter>")

    def _wrap_checkpoint_tensor(
        self, tensor: torch.Tensor, param: torch.Tensor
    ) -> torch.Tensor:
        return wrap_cpu_state(tensor, param, self._checkpoint_meshes)

    @staticmethod
    def _iter_chunks(entries, slot_bytes):
        """Pack aligned slices into equal halves for the two AdamW moments."""
        if slot_bytes < 32 or slot_bytes % 32:
            raise ValueError("slot_bytes must be a positive multiple of 32")
        half, used, chunk = slot_bytes // 2, 0, []
        for p, g, avg, sq, step, group in entries:
            p, g, avg, sq = p.view(-1), g.view(-1), avg.view(-1), sq.view(-1)
            width, start = avg.element_size(), 0
            while start < p.numel():
                stop = min(p.numel(), start + (half - used) // width)
                span = slice(start, stop)
                chunk.append((p[span], g[span], avg[span], sq[span], step, group, used))
                used += DeviceWorkspace.align((stop - start) * width)
                start = stop
                if used == half:
                    yield chunk
                    chunk, used = [], 0
        if chunk:
            yield chunk

    def _ensure_pipeline(self):
        if self._pipeline is None:
            runtime = self.device_runtime
            event = runtime.new_event
            slots = [(event(), event(), event()) for _ in range(2)]
            self._pipeline = runtime.new_stream(), runtime.new_stream(), event(), slots
        return self._pipeline

    def _run_workspace(self, entries, workspace, num_slots, slot_bytes, *, cpu_sink=None):
        runtime = self.device_runtime
        caller = runtime.current_stream()
        h2d, d2h, streams = None, None, (caller,)
        try:
            if num_slots == 2:
                h2d, d2h, caller_ready, slots = self._ensure_pipeline()
                streams = (h2d, caller, d2h)
                for stream in (caller, h2d, d2h):
                    runtime.record_stream(workspace._require_storage(), stream)
                caller_ready.record(caller)
                h2d.wait_event(caller_ready)
            for index, chunk in enumerate(self._iter_chunks(entries, slot_bytes)):
                slot = index % num_slots
                if num_slots == 2:
                    ready, computed, done = slots[slot]
                    if index >= 2:
                        h2d.wait_event(done)
                staged, batches = [], {}
                with runtime.stream(h2d):
                    for p, g, avg, sq, step, group, offset in chunk:
                        base = slot * slot_bytes + offset
                        m = workspace.view_like(base, avg).copy_(avg, non_blocking=True)
                        v = workspace.view_like(base + slot_bytes // 2, sq).copy_(sq, non_blocking=True)
                        staged.append((avg, sq, m, v))
                        batches.setdefault((id(group), p.dtype), []).append((p, g, m, v, step, group))
                if num_slots == 2:
                    ready.record(h2d)
                    caller.wait_event(ready)
                for batch in batches.values():
                    params, grads, avgs, sqs, steps, groups = map(list, zip(*batch))
                    self._run_adamw(params, grads, avgs, sqs, steps, groups[0])
                if num_slots == 2:
                    computed.record(caller)
                    d2h.wait_event(computed)
                with runtime.stream(d2h):
                    for avg, sq, m, v in staged:
                        if cpu_sink is not None:
                            # A single D2H stream serializes writes to the shared sink.
                            avg = sq = cpu_sink[:avg.nbytes].view(avg.dtype)
                        avg.copy_(m, non_blocking=True)
                        sq.copy_(v, non_blocking=True)
                if num_slots == 2:
                    done.record(d2h)
            runtime.synchronize_stream(streams[-1])
        except BaseException as cause:
            error = cause
            for stream in streams:
                try:
                    runtime.synchronize_stream(stream)
                except BaseException as exc:
                    self._workspace_update_failed = True
                    error = exc
            raise error

    def _workspace_budget(self) -> int:
        runtime = self.device_runtime
        if runtime.turbo_device is TurboDevice.CPU:
            raise RuntimeError("workspace is unavailable on a CPU runtime")
        free, _ = runtime.memory_info()
        cached = max(0, runtime.memory_reserved() - runtime.memory_allocated())
        fraction = self.optimizer_memory_fraction
        budget = int((free + cached) * (0.9 if fraction is None else fraction)) // 32 * 32
        if budget < 32:
            raise RuntimeError(f"AdamW workspace budget {budget} bytes is too small, need at least 32")
        return budget

    def _plan_info(self, params_with_groups):
        entries, error = [], None
        max_shard, full_slot, budget, overlap = 0, 0, torch.iinfo(torch.int64).max, True
        try:
            for param, group in params_with_groups:
                p = param.to_local() if isinstance(param, DTensor) else param
                g = param.grad.to_local() if isinstance(param.grad, DTensor) else param.grad
                if not p.is_contiguous() or not g.is_contiguous():
                    raise RuntimeError("AdamWSwap requires contiguous local parameters and gradients")
                state = self.state[param]
                entries.append((p, g, state["exp_avg"], state["exp_avg_sq"], state["step"], group))
                max_shard = max(max_shard, p.nbytes)
                full_slot += 2 * DeviceWorkspace.align(p.nbytes)
            if full_slot:
                budget, overlap = self._workspace_budget(), self.device_runtime.supports_async_streams
        except BaseException as exc:
            error = exc
        # Negated sizes give both maxima. Empty ranks impose no limits.
        sizes = [-max_shard, -full_slot, -1 if error else budget, int(overlap)]
        info = torch.tensor(sizes, dtype=torch.int64, device=self.device_runtime.device)
        _reduce_min(info)
        neg_shard, neg_slot, budget, overlap = info.tolist()
        if budget < 0:
            raise error or RuntimeError("AdamW workspace planning failed on another rank")
        return entries, -neg_shard, -neg_slot, budget, bool(overlap)

    @staticmethod
    def _workspace_candidates(max_shard, full_slot, budget, overlap):
        def grid(low, high):
            if low >= high:
                return [high]
            ratio = high / low
            steps = min(3, max(1, int(math.log2(ratio))))
            middle = [int(low * ratio ** (i / steps)) // 32 * 32 for i in range(1, steps)]
            return [low, *middle, high]

        start = (max_shard + 31) // 32 * 32
        plans = [(1, size) for size in grid(start, min(full_slot, budget))]
        max_2 = min(full_slot // 2, budget // 2) // 32 * 32
        if overlap and max_2 >= 32:
            plans.extend((2, size) for size in grid(start, max_2))
        return sorted(plans, key=lambda p: p[0] * p[1])

    def _sync_status(self, coord, error, stage):
        local = _OK
        if error is not None:
            local = _OOM if not self._workspace_update_failed and _is_oom(error) else _FATAL
        coord[0].fill_(local)
        _reduce_min(coord)
        values = coord.tolist()
        if values[0] == _FATAL:
            message = f"AdamW workspace {stage} failed on another rank"
            raise error if local == _FATAL else RuntimeError(message)
        return values

    def _autotune_workspace(self, entries, candidates) -> tuple[tuple[int, int], bool]:
        first = candidates[0]
        if len(candidates) == 1:
            return first, False
        runtime = self.device_runtime
        coord = torch.zeros(3, dtype=torch.int64, device=runtime.device)
        measured, dirty, error = [], False, None
        try:
            active = [e[0] for e in entries if e[0].numel()]
            if active:
                # Trials mutate parameters in place but leave the CPU moments intact.
                saved = [p.detach().to("cpu", copy=True) for p in active]
                trial_entries = [(*e[:4], e[4].clone().add_(1), e[5]) for e in entries]
                half = max(size for _, size in candidates) // 2
                span = min(half, DeviceWorkspace.align(max(p.nbytes for p in active)))
                cpu_sink = torch.empty(span, dtype=torch.uint8, device="cpu", pin_memory=self._pin_memory)
        except BaseException as exc:
            error = _clear_tracebacks(exc)
        if self._sync_status(coord[:1], error, "autotune preparation")[0] == _OOM:
            if not dist.is_initialized() or dist.get_rank() == 0:
                logger.warning("AdamW autotune ran out of memory. Using the smallest plan.")
            return first, False

        loop_error = restore_error = None
        try:
            for plan in candidates:
                error, times = None, [0, 0, 0]
                try:
                    if active:
                        ws, dirty = DeviceWorkspace(runtime, plan[0] * plan[1]), True
                        for i in range(3):
                            start = time.perf_counter()
                            self._run_workspace(trial_entries, ws, *plan, cpu_sink=cpu_sink)
                            times[i] = int((time.perf_counter() - start) * 1e6)
                    # Skip warmup and take the worst rank for each timed trial.
                    coord[1].fill_(-times[1])
                    coord[2].fill_(-times[2])
                except BaseException as exc:
                    error = _clear_tracebacks(exc)
                finally:
                    ws = None
                status, neg_t1, neg_t2 = self._sync_status(coord, error, "autotuning")
                if status == _OOM:
                    break
                measured.append((plan, (-neg_t1 - neg_t2) / 2))
        except BaseException as exc:
            loop_error = exc
        finally:
            trial_entries = cpu_sink = None
            if dirty:
                try:
                    for index, param in enumerate(active):
                        param.copy_(saved[index])
                    runtime.synchronize_stream(runtime.current_stream())
                except BaseException as exc:
                    self._workspace_update_failed = True
                    restore_error = exc
            saved = None

        # A trial is retryable only if every rank drained its streams and restored parameters.
        coord[0].fill_(_FATAL if self._workspace_update_failed else _OK)
        _reduce_min(coord[:1])
        if coord[0].item() == _FATAL:
            self._workspace_update_failed = True
            if loop_error is not None and restore_error is not None:
                raise restore_error from loop_error
            raise loop_error or restore_error or RuntimeError(
                "AdamW workspace autotune cleanup failed on another rank"
            )
        if loop_error is not None:
            raise loop_error

        if not measured:
            if (cap := first[0] * first[1]) <= 32:
                raise torch.OutOfMemoryError("AdamW autotuning ran out of memory at 32 bytes")
            return (1, cap // 2 // 32 * 32), False
        limit = 1.03 * min(avg for _, avg in measured)
        _, _, best = min((math.prod(plan), avg, plan) for plan, avg in measured if avg <= limit)
        return best, True

    def _step_on_device(self, params_with_groups) -> None:
        entries, max_shard, full_slot, budget, overlap = self._plan_info(params_with_groups)
        shape = self._tuned_workspace_shape
        if shape is not None and (max_shard > 2 * shape[0] or full_slot > 2 * shape[1]):
            self._tuned_workspace_plan = self._tuned_workspace_shape = None

        if not full_slot or self.optimizer_memory_fraction is not None:
            num_slots, slot_bytes = 1, min(full_slot, budget)
        elif self._tuned_workspace_plan is not None:
            slots, size = self._tuned_workspace_plan
            slot_bytes = min(size, full_slot, budget)
            num_slots = slots if overlap and size < full_slot and 2 * size <= budget else 1
        else:
            candidates = self._workspace_candidates(max_shard, full_slot, budget, overlap)
            (num_slots, slot_bytes), should_cache = self._autotune_workspace(entries, candidates)
            if should_cache:
                self._tuned_workspace_plan = num_slots, slot_bytes
                self._tuned_workspace_shape = max_shard, full_slot

        ws, active = None, any(entry[0].numel() for entry in entries)
        status = torch.empty(1, dtype=torch.int64, device=self.device_runtime.device)
        try:
            while slot_bytes:
                cap, error = num_slots * slot_bytes, None
                try:
                    ws = DeviceWorkspace(self.device_runtime, cap) if active else None
                    if active and num_slots == 2:
                        self._ensure_pipeline()
                except BaseException as exc:
                    error = _clear_tracebacks(exc)
                if self._sync_status(status, error, "allocation")[0] == _OK:
                    break
                ws = None
                if self.optimizer_memory_fraction is not None or cap <= 32:
                    raise torch.OutOfMemoryError(f"AdamW workspace allocation failed for {cap} bytes") from error
                num_slots, slot_bytes = 1, cap // 2 // 32 * 32
        except BaseException:
            ws = None
            raise

        update_error = None
        try:
            self._workspace_update_failed = True
            # Increment once per parameter before updating its chunks.
            for _, _, _, _, step, _ in entries:
                step.add_(1)
            if ws is not None:
                self._run_workspace(entries, ws, num_slots, slot_bytes)
        except BaseException as exc:
            update_error = exc
        finally:
            ws = None
        status.fill_(_OK if update_error is None else _FATAL)
        _reduce_min(status)
        if status[0].item() != _OK:
            if update_error is not None:
                raise update_error
            raise RuntimeError("AdamW workspace update failed on another rank")
        self._workspace_update_failed = False

    def _step_on_host(self, params_with_groups) -> None:
        for _, group_entries in groupby(
            params_with_groups, key=lambda entry: id(entry[1])
        ):
            batch = list(group_entries)
            group = batch[0][1]
            local_params = [
                param.to_local() if isinstance(param, DTensor) else param
                for param, _ in batch
            ]
            local_grads = [
                param.grad.to_local() if isinstance(param.grad, DTensor) else param.grad
                for param, _ in batch
            ]
            cpu_params = [
                torch.empty_like(param, device="cpu", pin_memory=self._pin_memory)
                for param in local_params
            ]
            cpu_grads = [
                torch.empty_like(grad, device="cpu", pin_memory=self._pin_memory)
                for grad in local_grads
            ]
            for cpu_param, local_param in zip(cpu_params, local_params):
                cpu_param.copy_(local_param.detach())
            for cpu_grad, local_grad in zip(cpu_grads, local_grads):
                cpu_grad.copy_(local_grad)
            states = [self.param_to_cpu_states_map[param] for param, _ in batch]
            steps = [self.param_to_step_map[param] for param, _ in batch]
            self._workspace_update_failed = True
            for step in steps:
                step.add_(1)
            self._run_adamw(
                cpu_params,
                cpu_grads,
                [state["exp_avg"] for state in states],
                [state["exp_avg_sq"] for state in states],
                steps,
                group,
            )
            for local_param, cpu_param in zip(local_params, cpu_params):
                local_param.copy_(cpu_param)
        self._workspace_update_failed = False


class AdamWSwap(torch.optim.AdamW, AdamWSwapMixin):
    """Fused AdamW that keeps optimizer state on CPU between steps."""

    def __init__(
        self,
        params,
        lr: Union[float, Tensor] = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        *,
        maximize: bool = False,
        device_runtime: DeviceRuntime,
        optimizer_memory_fraction: float | None = None,
        param_names: Mapping[torch.Tensor, str] | None = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=False,
            foreach=False,
            maximize=maximize,
            capturable=False,
            differentiable=False,
            fused=True,
        )
        # Let GradScaler unscale and check overflow before the low-level fused call.
        self._step_supports_amp_scaling = False
        AdamWSwapMixin.__init__(
            self, device_runtime, optimizer_memory_fraction, param_names
        )

    def state_dict(self, *args, **kwargs):
        """Return a standard AdamW-format checkpoint view of the swap state.

        Sharded moments are wrapped in metadata-only CPU DTensors while the
        state and param_groups keys remain standard packed integer IDs.
        """
        state_dict = super().state_dict(*args, **kwargs)
        params = chain.from_iterable(group["params"] for group in self.param_groups)
        for (param_id, entry), param in zip(state_dict["state"].items(), params):
            checkpoint_entry = dict(entry)
            for key in self.state_keys:
                checkpoint_entry[key] = self._wrap_checkpoint_tensor(
                    entry[key], param
                )
            state_dict["state"][param_id] = checkpoint_entry
        return state_dict

    def load_state_dict(self, state_dict):
        """Restore swap state from a standard AdamW-format state dict.

        Unlike the base implementation, the loaded tensors are copied into the
        existing buffers instead of being adopted.
        """
        state_dict = state_dict.copy()
        for hook in self._optimizer_load_state_dict_pre_hooks.values():
            replacement = hook(self, state_dict)
            if replacement is not None:
                state_dict = replacement
        saved_groups = state_dict["param_groups"]
        groups = self.param_groups
        if len(groups) != len(saved_groups):
            raise ValueError(
                f"loaded state dict has {len(saved_groups)} parameter groups; "
                f"optimizer has {len(groups)}"
            )
        if [len(group["params"]) for group in groups] != [
            len(group["params"]) for group in saved_groups
        ]:
            raise ValueError(
                "loaded state dict has a different number of parameters per "
                "group than the optimizer"
            )

        for group, saved in zip(groups, saved_groups):
            for key, value in saved.items():
                if key != "params":
                    group[key] = value

        current_params = [p for group in groups for p in group["params"]]
        saved_ids = [p for group in saved_groups for p in group["params"]]
        param_map = dict(zip(saved_ids, current_params))

        for saved_id, saved_state in state_dict["state"].items():
            param = param_map.get(saved_id)
            if param is None:
                raise ValueError(
                    "loaded state dict contains state for unknown parameter "
                    f"id {saved_id!r}"
                )
            cpu_state = self.param_to_cpu_states_map.get(param)
            if cpu_state is None:
                raise ValueError(
                    "loaded state dict contains state for a parameter without "
                    "swap state"
                )
            for key, value in saved_state.items():
                if isinstance(value, DTensor):
                    value = value.to_local()
                if key == "step":
                    step = self.param_to_step_map[param]
                    if not torch.is_tensor(value):
                        value = torch.tensor(value)
                    self._validate_state_shape(param, key, value, step)
                    step.copy_(value)
                elif key in self.state_keys:
                    self._validate_state_shape(param, key, value, cpu_state[key])
                    cpu_state[key].copy_(value)
                # Other keys (e.g. amsgrad ``max_exp_avg_sq``) have no swap
                # counterpart and are ignored.
        for hook in self._optimizer_load_state_dict_post_hooks.values():
            hook(self)

    def _validate_state_shape(
        self,
        param: torch.Tensor,
        key: str,
        value: torch.Tensor,
        destination: torch.Tensor,
    ) -> None:
        if value.shape != destination.shape:
            raise ValueError(
                f"loaded optimizer state '{key}' for parameter "
                f"'{self._parameter_name(param)}' has shape "
                f"{tuple(value.shape)}, expected {tuple(destination.shape)}"
            )

    @torch.no_grad()
    def step(self, closure=None):
        if self._workspace_update_failed:
            raise RuntimeError(
                "AdamWSwap cannot retry a failed update. Rebuild the "
                "optimizer and restore model and optimizer state from a checkpoint."
            )
        loss = None
        try:
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            params_with_groups = [
                (param, group)
                for group in self.param_groups
                for param in group["params"]
                if param.grad is not None
            ]
            if self.optimizer_memory_fraction == 0:
                self._step_on_host(params_with_groups)
            else:
                self._step_on_device(params_with_groups)
        finally:
            self.release_workspace()
        return loss

    @torch.no_grad()
    def zero_grad(self, set_to_none: bool = True) -> None:
        """Release any retained workspace and clear parameter gradients."""
        self.release_workspace()
        return super().zero_grad(set_to_none=set_to_none)
