"""AdamW construction and optimizer-state CPU offload for FSDP2."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import chain, groupby
from typing import Any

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
from .adamw_workspace import (
    BoundParameter,
    DeviceWorkspace,
    PipelineStreams,
    WorkspacePlan,
    bind_parameters,
    choose_workspace_plan,
    run_workspace,
    single_chunk_slot_bytes,
)
from .state import wrap_cpu_state

__all__ = [
    "AdamWSwap",
    "prepare_fsdp_adamw_optimizer",
]

logger = get_logger(__name__)


class _CoordinatedWorkspaceOOM(torch.OutOfMemoryError):
    """Every rank agreed that a local workspace operation ran out of memory."""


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


class AdamWSwapMixin:
    """Run AdamW with CPU-resident optimizer state."""

    state_keys = ("exp_avg", "exp_avg_sq")
    _AUTO_WORKSPACE_FRACTION = 0.9

    def __init__(
        self,
        device_runtime: DeviceRuntime,
        optimizer_memory_fraction: float | None,
        param_names: Mapping[torch.Tensor, str] | None = None,
    ) -> None:
        self.device_runtime = device_runtime
        self.optimizer_memory_fraction = optimizer_memory_fraction
        self.param_to_name_map = dict(param_names) if param_names is not None else {}
        self.param_to_cpu_states_map = {}
        self.param_to_step_map = {}
        self.workspace: DeviceWorkspace | None = None
        self._workspace_oom_limit: int | None = None
        self._workspace_plan = WorkspacePlan(1, 0)
        self._pipeline: PipelineStreams | None = None
        self._workspace_update_failed = False
        self._workspace_adamw_logged = False
        self._checkpoint_meshes: dict[DeviceMesh, DeviceMesh] = {}
        self._opt_states_initialization()

    @staticmethod
    def _reduce_workspace_value(tensor: torch.Tensor, op) -> None:
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(tensor, op=op, group=dist.group.WORLD)

    def _active_parameters(self):
        return [
            (param, group)
            for group in self.param_groups
            for param in group["params"]
            if param.grad is not None
        ]

    def _workspace_budget(self) -> int:
        runtime = self.device_runtime
        free, _ = runtime.memory_info()
        fraction = self.optimizer_memory_fraction
        if fraction is None:
            free += runtime.memory_reserved() - runtime.memory_allocated()
            fraction = self._AUTO_WORKSPACE_FRACTION
        budget = int(free * fraction) // 32 * 32
        if budget < 32:
            raise RuntimeError(
                f"AdamW workspace budget is {budget} bytes after 32-byte alignment, "
                f"but at least 32 bytes are required for one aligned pair of moments "
                f"(available={free} bytes, fraction={fraction})"
            )
        return budget

    def _shared_workspace_plan(self, bound, error) -> tuple[WorkspacePlan, bool]:
        shard = full_slot = 0
        budget = torch.iinfo(torch.int64).max
        overlap = True
        if error is None:
            try:
                shard = max((item.local_param.nbytes for item in bound), default=0)
                if shard:
                    budget = self._workspace_budget()
                    if self.optimizer_memory_fraction is None:
                        full_slot = single_chunk_slot_bytes(bound)
                        overlap = self.device_runtime.supports_async_streams
            except Exception as exc:  # noqa: BLE001 - Report sizing errors to every rank.
                error = exc.with_traceback(None)
        # Negative sizes give the largest active shard and moment footprint
        # in the same MIN reduction as the smallest usable budget.
        limits = torch.tensor(
            [-shard, -full_slot, -1 if error is not None else budget, int(overlap)],
            device=self.device_runtime.device, dtype=torch.int64,
        )
        self._reduce_workspace_value(limits, dist.ReduceOp.MIN)
        negative_shard, negative_full, shared_budget, can_overlap = limits.tolist()
        if shared_budget < 0:
            detail = f": {error}" if error is not None else ""
            raise RuntimeError(f"AdamW workspace validation failed before any update{detail}") from error
        if negative_shard == 0:
            return WorkspacePlan(1, 0), False
        if self.optimizer_memory_fraction is not None:
            return WorkspacePlan(1, shared_budget), bool(shard)
        plan = choose_workspace_plan(-negative_shard, -negative_full, shared_budget, bool(can_overlap))
        if self._workspace_oom_limit is not None and plan.capacity_bytes > self._workspace_oom_limit:
            plan = WorkspacePlan(1, self._workspace_oom_limit)
        return plan, bool(shard)

    def _get_pipeline(self, plan: WorkspacePlan) -> PipelineStreams | None:
        if plan.num_slots == 1 or not plan.capacity_bytes:
            return None
        if self._pipeline is None:
            self._pipeline = PipelineStreams(self.device_runtime, num_slots=2)
        return self._pipeline

    def _reserve_workspace(
        self, capacity: int, *, status: torch.Tensor, error: Exception | None = None
    ) -> DeviceWorkspace | None:
        """Agree on allocation success before any rank starts its update."""
        workspace = None
        code = 2 if error is None else 0
        if capacity and error is None:
            try:
                workspace = DeviceWorkspace(self.device_runtime, capacity)
            except Exception as exc:  # noqa: BLE001 - All ranks must agree before updating.
                error = exc.with_traceback(None)
                is_oom = isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()
                code = 1 if is_oom else 0
        status.fill_(code)
        self._reduce_workspace_value(status, dist.ReduceOp.MIN)
        code = status.item()
        if code < 2:
            workspace = None
            detail = f": {error}" if error is not None else ""
            message = (
                "AdamW workspace allocation failed on a training rank "
                f"before any update (local capacity={capacity} bytes){detail}"
            )
            if code == 1:
                raise _CoordinatedWorkspaceOOM(message) from error
            raise RuntimeError(message) from error
        self.workspace = workspace
        return workspace

    def _check_update_state(self) -> None:
        if self._workspace_update_failed:
            raise RuntimeError(
                "AdamW update failed after it started on a training rank; "
                "reload the model checkpoint and recreate the optimizer before continuing"
            )

    def _bind_workspace_parameters(self, params_with_groups):
        try:
            return bind_parameters(params_with_groups, self.param_to_cpu_states_map), None
        except Exception as error:  # noqa: BLE001 - Report binding errors in the plan reduction.
            # The plan reduction communicates local binding errors to all ranks.
            return [], error.with_traceback(None)

    def _acquire_workspace(self, bound=None, *, error: Exception | None = None) -> DeviceWorkspace | None:
        """Allocate the per-step workspace; retry coordinated automatic allocation OOMs."""
        self.release_workspace()
        if bound is None and error is None:
            bound, error = self._bind_workspace_parameters(self._active_parameters())
        plan, active = self._shared_workspace_plan(bound, error)
        status = torch.empty(1, dtype=torch.int32, device=self.device_runtime.device)
        while True:
            local = plan if active else WorkspacePlan(1, 0)
            try:
                self._get_pipeline(local)
            except Exception as exc:  # noqa: BLE001 - Other ranks must skip the update too.
                error = exc.with_traceback(None)
            try:
                workspace = self._reserve_workspace(local.capacity_bytes, status=status, error=error)
            except _CoordinatedWorkspaceOOM:
                if self.optimizer_memory_fraction is not None or plan.capacity_bytes <= 32:
                    raise
                # Halve the total allocation and reuse a single slot. All ranks
                # know the global plan, including ones with an empty shard.
                limit = plan.capacity_bytes // 2 // 32 * 32
                self._workspace_oom_limit = limit
                plan = WorkspacePlan(1, limit)
                logger.warning_rank0("AdamW workspace allocation OOM; retrying with %d bytes", limit)
                continue
            self._workspace_plan = local
            return workspace

    @torch.no_grad()
    def autotune_workspace(self) -> int:
        """Return this rank's planned bytes for its active gradients.

        Call on every training rank. Planning does not allocate workspace or
        modify weights, gradients, moments, or step counters.
        """
        self._check_update_state()
        if self.optimizer_memory_fraction == 0:
            return 0
        bound, error = self._bind_workspace_parameters(self._active_parameters())
        plan, active = self._shared_workspace_plan(bound, error)
        return plan.capacity_bytes if active else 0

    def release_workspace(self) -> None:
        """Synchronize and release the workspace."""
        if self.workspace is None:
            return
        self.device_runtime.synchronize()
        self._drop_workspace()

    def _drop_workspace(self) -> None:
        """Release storage after the caller has finished all workspace operations."""
        assert self.workspace is not None
        capacity_mib = self.workspace.capacity_bytes // (1024 * 1024)
        self.workspace = None
        logger.debug(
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
                        pin_memory=self.optimizer_memory_fraction != 0,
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
        states: list[dict[str, torch.Tensor]],
        steps: list[torch.Tensor],
        group: dict,
    ) -> None:
        beta1, beta2 = group["betas"]
        torch._fused_adamw_(
            params,
            grads,
            [state["exp_avg"] for state in states],
            [state["exp_avg_sq"] for state in states],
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

    def _advance_steps(self, params_with_groups) -> None:
        steps = [self.param_to_step_map[param] for param, _ in params_with_groups]
        if steps:
            torch._foreach_add_(steps, 1)

    def _step_on_device(self, params_with_groups) -> None:
        if self.device_runtime.turbo_device is TurboDevice.CPU:
            raise RuntimeError(
                "workspace is unavailable; AdamW device update requires a CUDA/NPU runtime"
            )
        bound, error = self._bind_workspace_parameters(params_with_groups)
        status = torch.ones(1, dtype=torch.int32, device=self.device_runtime.device)
        self._acquire_workspace(bound, error=error)
        # Allocation and stream creation must finish before counters or values change.
        error = None
        try:
            self._advance_steps(params_with_groups)
            if self.workspace is not None:
                self._step_on_device_workspace(bound)
                self._drop_workspace()
        except Exception as update_error:  # noqa: BLE001 - Propagate errors to every rank.
            error = update_error.with_traceback(None)
            status.zero_()
        self._reduce_workspace_value(status, dist.ReduceOp.MIN)
        if not status.item():
            self._workspace_update_failed = True
            raise RuntimeError(
                "AdamW update failed after it started on a training rank; "
                "reload the model checkpoint and recreate the optimizer before continuing"
            ) from error

    def _parameter_name(self, param: torch.Tensor) -> str:
        return self.param_to_name_map.get(param, "<unnamed parameter>")

    def _wrap_checkpoint_tensor(
        self, tensor: torch.Tensor, param: torch.Tensor
    ) -> torch.Tensor:
        return wrap_cpu_state(tensor, param, self._checkpoint_meshes)

    def _step_on_device_workspace(self, bound: list[BoundParameter]) -> None:
        """Update fresh parameter views with the selected chunk and stream plan."""
        assert self.workspace is not None
        if not self._workspace_adamw_logged:
            logger.info_rank0(
                "FSDP2 workspace: AdamW slots=%d, slot=%d MiB, capacity=%d MiB, "
                "parameters=%d",
                self._workspace_plan.num_slots,
                self._workspace_plan.slot_bytes // (1024 * 1024),
                self._workspace_plan.capacity_bytes // (1024 * 1024),
                len(bound),
            )
            self._workspace_adamw_logged = True
        run_workspace(
            bound,
            self._workspace_plan,
            self.workspace,
            self.param_to_step_map,
            self._run_adamw,
            pipeline=self._get_pipeline(self._workspace_plan),
        )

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
                torch.empty_like(param, device="cpu", pin_memory=True)
                for param in local_params
            ]
            cpu_grads = [
                torch.empty_like(grad, device="cpu", pin_memory=True)
                for grad in local_grads
            ]
            for cpu_param, local_param in zip(cpu_params, local_params):
                cpu_param.copy_(local_param.detach())
            for cpu_grad, local_grad in zip(cpu_grads, local_grads):
                cpu_grad.copy_(local_grad)
            self._advance_steps(batch)
            self._run_adamw(
                cpu_params,
                cpu_grads,
                [self.param_to_cpu_states_map[param] for param, _ in batch],
                [self.param_to_step_map[param] for param, _ in batch],
                group,
            )
            for local_param, cpu_param in zip(local_params, cpu_params):
                local_param.copy_(cpu_param)


class AdamWSwap(torch.optim.AdamW, AdamWSwapMixin):
    """Fused AdamW that keeps optimizer state on CPU between steps."""

    def __init__(
        self,
        params,
        lr: float | Tensor = 1e-3,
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
                checkpoint_entry[key] = self._wrap_checkpoint_tensor(entry[key], param)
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
        loss = None
        try:
            self._check_update_state()
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            params_with_groups = self._active_parameters()
            if self.optimizer_memory_fraction == 0:
                self._step_on_host(params_with_groups)
            else:
                self._step_on_device(params_with_groups)
        finally:
            self.release_workspace()
        return loss

    @torch.no_grad()
    def zero_grad(self, set_to_none: bool = True):
        """Release a stale workspace when AMP skips the optimizer update."""
        self.release_workspace()
        return super().zero_grad(set_to_none=set_to_none)
