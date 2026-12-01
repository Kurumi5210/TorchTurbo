"""Chunked AdamW updates and workspace allocation on CPU-backed storage."""

import copy
import os
import sys
import types

os.environ.setdefault("TORCH_TURBO_DISABLE", "1")
if "grouped_gemm" not in sys.modules:  # pragma: no cover - env shim
    _gg = types.ModuleType("grouped_gemm")
    _gg.ops = types.SimpleNamespace()
    sys.modules["grouped_gemm"] = _gg

import pytest
import torch
import torch.distributed as dist

from torchturbo.engine.backends.fsdp2.optimizers.adamw import (
    AdamWSwap,
    DeviceWorkspace,
    WorkspacePlan,
)
from torchturbo.engine.backends.fsdp2.optimizers.adamw_workspace import (
    choose_workspace_plan,
)
from torchturbo.runtime import TurboDevice
from torchturbo.runtime.cpu import CpuRuntime


@pytest.mark.parametrize(
    "shard,full,budget,overlap,expected",
    [
        (0, 0, 0, True, (1, 0)),
        (4, 32, 32, True, (1, 32)),
        (1 << 20, 38 << 20, 72 << 20, True, (1, 38 << 20)),
        (4 << 20, 80 << 20, 128 << 20, True, (2, 64 << 20)),
        (317_849_600, 13 << 30, 8 << 30, True, (2, 317_849_600)),
        (64 << 20, 512 << 20, 256 << 20, True, (2, 64 << 20)),
        (64 << 20, 512 << 20, 80 << 20, True, (1, 64 << 20)),
        (64 << 20, 512 << 20, 256 << 20, False, (1, 64 << 20)),
        (64 << 20, 512 << 20, 95, True, (1, 64)),
    ],
)
def test_formula_slot_sizing(shard, full, budget, overlap, expected):
    assert choose_workspace_plan(shard, full, budget, overlap) == WorkspacePlan(*expected)


class WorkspaceRuntime(CpuRuntime):
    """Expose accelerator memory statistics while allocating CPU tensors."""

    turbo_device = TurboDevice.NPU
    device = torch.device("cpu")

    def __init__(self, free=4096, reserved=0, allocated=0):
        self.free = free
        self.reserved = reserved
        self.allocated = allocated
        self.cache_clears = 0

    def memory_info(self):
        return self.free, self.free + self.reserved

    def memory_reserved(self):
        return self.reserved

    def memory_allocated(self):
        return self.allocated

    def empty_cache(self):
        self.cache_clears += 1


def _optimizer(sizes=(4, 4, 4, 4), runtime=None, **kwargs):
    params = [torch.nn.Parameter(torch.linspace(0.1, 1.0, size)) for size in sizes]
    optimizer = AdamWSwap(
        params, device_runtime=CpuRuntime(), optimizer_memory_fraction=0, **kwargs
    )
    optimizer.optimizer_memory_fraction = None
    optimizer._AUTO_WORKSPACE_FRACTION = 0.5
    optimizer.device_runtime = runtime or WorkspaceRuntime()
    for index, param in enumerate(params):
        param.grad = torch.full_like(param, 0.2 + index)
    return optimizer, params


def _distributed(monkeypatch, all_reduce):
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)


def _run_cpu_adamw(self, params, grads, states, steps, group):
    """Consume pre-incremented counters without changing them, as fused AdamW does."""
    views = [param.detach() for param in params]
    native = torch.optim.AdamW(
        views,
        **{
            key: group[key]
            for key in ("lr", "betas", "eps", "weight_decay", "maximize")
        },
        fused=False,
        foreach=False,
    )
    for param, grad, state, step in zip(views, grads, states, steps):
        param.grad = grad
        # Native AdamW advances only this independent scalar to the current step.
        native.state[param] = {"step": step.detach().clone() - 1, **state}
    native.step()


@pytest.fixture
def cpu_adamw(monkeypatch):
    """Simulate fused math and pinned memory; accelerator kernels are not tested."""
    empty, empty_like = torch.empty, torch.empty_like

    def unpinned_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)

    def unpinned_empty_like(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty_like(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", unpinned_empty)
    monkeypatch.setattr(torch, "empty_like", unpinned_empty_like)
    monkeypatch.setattr(AdamWSwap, "_run_adamw", _run_cpu_adamw)


def _snapshot(optimizer, params):
    return (
        [param.detach().clone() for param in params],
        [None if param.grad is None else param.grad.clone() for param in params],
        copy.deepcopy(optimizer.state_dict()),
    )


def _assert_unchanged(optimizer, params, saved):
    values, grads, state = saved
    for param, value, grad in zip(params, values, grads):
        torch.testing.assert_close(param, value, rtol=0, atol=0)
        torch.testing.assert_close(param.grad, grad, rtol=0, atol=0)
    actual = optimizer.state_dict()
    assert actual["param_groups"] == state["param_groups"]
    for param_id, entry in state["state"].items():
        for key, value in entry.items():
            torch.testing.assert_close(
                actual["state"][param_id][key], value, rtol=0, atol=0
            )


def _reference_adamw(optimizer, params):
    """Native AdamW over copies of the current values, gradients and state."""
    reference_params = [torch.nn.Parameter(param.detach().clone()) for param in params]
    reference = torch.optim.AdamW(reference_params, fused=False, foreach=False)
    for param, reference_param in zip(params, reference_params):
        reference_param.grad = None if param.grad is None else param.grad.clone()
        reference.state[reference_param] = {
            key: tensor.detach().clone() for key, tensor in optimizer.state[param].items()
        }
    return reference, reference_params


def _assert_matches_reference(optimizer, params, reference, reference_params):
    for param, reference_param in zip(params, reference_params):
        torch.testing.assert_close(param, reference_param, rtol=0, atol=0)
        for key, value in reference.state[reference_param].items():
            torch.testing.assert_close(optimizer.state[param][key], value, rtol=0, atol=0)


@pytest.mark.parametrize("fraction", [0.5, 0.95, 1.0])
def test_explicit_fraction_uses_free_memory(cpu_adamw, fraction):
    optimizer, _ = _optimizer((512,), WorkspaceRuntime(free=1024, reserved=4096))
    optimizer.optimizer_memory_fraction = fraction
    for free in (1024, 768, 64):
        optimizer.device_runtime.free = free
        capacity = int(free * fraction) // 32 * 32
        assert optimizer.autotune_workspace() == capacity
        optimizer.step()
        assert optimizer._workspace_plan == WorkspacePlan(1, capacity)


def test_budget_failure_is_reported_before_counters_or_values_change():
    optimizer, params = _optimizer((33,), WorkspaceRuntime(free=32))
    optimizer.param_to_name_map[params[0]] = "model.proj.weight"
    saved = _snapshot(optimizer, params)
    with pytest.raises(RuntimeError, match="before any update") as failure:
        optimizer.step()
    detail = str(failure.value.__cause__)
    assert "budget is 0 bytes" in detail
    assert "at least 32 bytes" in detail
    assert "model.proj.weight" not in detail
    _assert_unchanged(optimizer, params, saved)
    assert optimizer.workspace is None


def test_minimum_workspace_oom_keeps_optimizer_state(monkeypatch):
    optimizer, params = _optimizer((33,), WorkspaceRuntime(free=256))
    saved = _snapshot(optimizer, params)
    attempts = []

    def fail(workspace, runtime, capacity):
        attempts.append(capacity)
        raise torch.OutOfMemoryError("injected allocation failure")

    monkeypatch.setattr(DeviceWorkspace, "__init__", fail)
    with pytest.raises(torch.OutOfMemoryError, match="before any update"):
        optimizer.step()
    assert attempts == [128, 64, 32]
    _assert_unchanged(optimizer, params, saved)


def test_collective_oom_during_reservation_does_not_retry(monkeypatch):
    optimizer, params = _optimizer((33,))
    saved = _snapshot(optimizer, params)
    calls = []

    def reduce(value, op, group):
        calls.append(value.numel())
        if value.numel() == 1:
            raise torch.OutOfMemoryError("uncoordinated collective OOM")

    _distributed(monkeypatch, reduce)
    with pytest.raises(torch.OutOfMemoryError, match="uncoordinated collective OOM"):
        optimizer.step()
    assert calls == [4, 1]
    _assert_unchanged(optimizer, params, saved)


@pytest.mark.parametrize(
    "sizes,dtypes",
    [((33, 17, 4), (torch.float32,) * 3), ((7, 1, 30), (torch.bfloat16, torch.float32, torch.float16))],
)
def test_single_chunk_slot_is_the_smallest_one_chunk_slot(sizes, dtypes):
    from torchturbo.engine.backends.fsdp2.optimizers.adamw_workspace import (
        BoundParameter,
        iter_chunks,
        single_chunk_slot_bytes,
    )

    bound = []
    for size, dtype in zip(sizes, dtypes):
        tensor = torch.zeros(size, dtype=dtype)
        bound.append(
            BoundParameter(tensor, tensor, tensor, {}, tensor.clone(), tensor.clone())
        )
    full = single_chunk_slot_bytes(bound)
    assert full % 32 == 0
    assert len(list(iter_chunks(bound, full))) == 1
    assert len(list(iter_chunks(bound, full - 32))) == 2


@pytest.mark.parametrize("peer_failure", [False, True])
def test_workspace_oom_aborts_all_ranks_without_retry(monkeypatch, peer_failure):
    optimizer, params = _optimizer()
    saved, allocations = _snapshot(optimizer, params), []
    reductions = 0
    initialize = DeviceWorkspace.__init__

    def allocate(workspace, runtime, capacity):
        allocations.append(capacity)
        if not peer_failure and capacity > 64:
            raise torch.OutOfMemoryError("injected workspace failure")
        initialize(workspace, runtime, capacity)

    def all_reduce(value, op, group):
        nonlocal reductions
        reductions += 1
        if peer_failure:
            value.zero_()

    monkeypatch.setattr(DeviceWorkspace, "__init__", allocate)
    _distributed(monkeypatch, all_reduce)
    with pytest.raises(RuntimeError, match="before any update"):
        optimizer._reserve_workspace(256, status=torch.ones(1))
    assert reductions == 1
    assert allocations == [256]
    assert optimizer.workspace is None
    assert optimizer.device_runtime.cache_clears == 0
    _assert_unchanged(optimizer, params, saved)
    optimizer.release_workspace()


@pytest.mark.parametrize("oom", [False, True])
def test_allocation_failure_terminates_before_any_update(monkeypatch, oom):
    optimizer, params = _optimizer()
    saved, attempts = _snapshot(optimizer, params), []

    def allocate(workspace, runtime, capacity):
        attempts.append(capacity)
        if oom:
            raise torch.OutOfMemoryError("injected workspace failure")
        raise RuntimeError("injected invalid device")

    monkeypatch.setattr(DeviceWorkspace, "__init__", allocate)
    with pytest.raises(RuntimeError, match="before any update"):
        optimizer._reserve_workspace(128, status=torch.ones(1))
    assert attempts == [128]
    _assert_unchanged(optimizer, params, saved)


@pytest.mark.parametrize(
    "local_oom,peer_code,expected_oom",
    [(True, 0, False), (True, 2, True), (False, 1, True)],
    ids=["peer-error", "local-oom", "peer-oom"],
)
def test_allocation_raises_oom_only_when_every_failure_is_oom(
    monkeypatch, local_oom, peer_code, expected_oom
):
    optimizer, _ = _optimizer()
    initialize = DeviceWorkspace.__init__

    def allocate(workspace, runtime, capacity):
        if local_oom:
            raise torch.OutOfMemoryError("injected workspace failure")
        initialize(workspace, runtime, capacity)

    def all_reduce(value, op, group):
        value.fill_(min(int(value.item()), peer_code))

    monkeypatch.setattr(DeviceWorkspace, "__init__", allocate)
    _distributed(monkeypatch, all_reduce)
    with pytest.raises(RuntimeError, match="before any update") as info:
        optimizer._reserve_workspace(64, status=torch.ones(1))
    assert isinstance(info.value, torch.OutOfMemoryError) == expected_oom
    assert optimizer.workspace is None


def test_each_step_binds_once_and_observes_replaced_gradients(monkeypatch, cpu_adamw):
    from torchturbo.engine.backends.fsdp2.optimizers import adamw as adamw_module

    optimizer, params = _optimizer((33,))
    bind = adamw_module.bind_parameters
    calls = []

    def record_binding(active, state):
        calls.append([param.grad for param, _ in active])
        return bind(active, state)

    monkeypatch.setattr(adamw_module, "bind_parameters", record_binding)
    for iteration in range(2):
        grad = torch.full_like(params[0], 0.125 * (iteration + 1))
        params[0].grad = grad
        optimizer.step()
        assert len(calls) == iteration + 1
        assert calls[-1][0] is grad


@pytest.mark.parametrize("fail_update", [False, True])
def test_completed_step_skips_release_sync_but_failed_step_keeps_it(
    monkeypatch, cpu_adamw, fail_update
):
    optimizer, _ = _optimizer((33,))
    synchronizations = []
    monkeypatch.setattr(
        optimizer.device_runtime,
        "synchronize",
        lambda: synchronizations.append(optimizer.workspace is not None),
    )
    if fail_update:

        def fail(*args):
            raise RuntimeError("injected update failure")

        monkeypatch.setattr(optimizer, "_run_adamw", fail)
        with pytest.raises(RuntimeError, match="after it started"):
            optimizer.step()
    else:
        optimizer.step()
    assert synchronizations == ([True] if fail_update else [])
    assert optimizer.workspace is None


def test_public_release_still_synchronizes_before_dropping_storage(monkeypatch):
    optimizer, _ = _optimizer((33,))
    optimizer._acquire_workspace()
    synchronizations = []
    monkeypatch.setattr(
        optimizer.device_runtime,
        "synchronize",
        lambda: synchronizations.append(optimizer.workspace is not None),
    )
    optimizer.release_workspace()
    assert synchronizations == [True]
    assert optimizer.workspace is None


def test_actual_partial_update_failure_is_sticky(monkeypatch, cpu_adamw):
    optimizer, params = _optimizer((33,))

    def fail_after_write(params, grads, states, steps, group):
        params[0].add_(10)
        raise RuntimeError("injected actual update failure")

    monkeypatch.setattr(optimizer, "_run_adamw", fail_after_write)
    with pytest.raises(RuntimeError, match="after it started"):
        optimizer.step()
    assert optimizer._workspace_update_failed
    saved = _snapshot(optimizer, params)
    with pytest.raises(RuntimeError, match="after it started"):
        optimizer.step()
    _assert_unchanged(optimizer, params, saved)


@pytest.mark.parametrize("slot_bytes", [32, 96])
def test_chunks_match_adamw_for_tail_mixed_groups_dtypes_zero_and_replaced_gradients(
    cpu_adamw, slot_bytes
):
    params = [
        torch.nn.Parameter(torch.linspace(0.1, 1, 33)),
        torch.nn.Parameter(torch.linspace(0.1, 1, 17, dtype=torch.float64)),
        torch.nn.Parameter(torch.linspace(0.1, 1, 9, dtype=torch.bfloat16)),
        torch.nn.Parameter(torch.empty(0)),
    ]
    references = [torch.nn.Parameter(param.detach().clone()) for param in params]

    def groups(values):
        return [
            {"params": values[:2], "lr": 0.003, "weight_decay": 0.1},
            {"params": values[2:], "lr": 0.001, "betas": (0.8, 0.95)},
        ]

    optimizer = AdamWSwap(
        groups(params), device_runtime=CpuRuntime(), optimizer_memory_fraction=0
    )
    optimizer.device_runtime = WorkspaceRuntime()
    optimizer.optimizer_memory_fraction = None
    optimizer.optimizer_memory_fraction = 1.0
    optimizer.device_runtime.free = slot_bytes
    reference = torch.optim.AdamW(groups(references), fused=False, foreach=False)
    for iteration in range(1, 4):
        gradients = []
        for index, (param, expected) in enumerate(zip(params, references)):
            grad = (
                None
                if iteration == 1 and index == 1
                else torch.full_like(param, 0.1 * iteration + index)
            )
            param.grad, expected.grad = grad, None if grad is None else grad.clone()
            gradients.append(grad)
        optimizer.step()
        reference.step()
        for index, (param, expected) in enumerate(zip(params, references)):
            assert param.grad is gradients[index]
            # CPU scalar/vector kernels can round differently at chunk tails.
            tolerance = 2 * torch.finfo(param.dtype).eps
            torch.testing.assert_close(param, expected, rtol=tolerance, atol=0)
            expected_step = iteration - (index == 1)
            assert optimizer.param_to_step_map[param].item() == expected_step
            if expected_step:
                for key, value in reference.state[expected].items():
                    torch.testing.assert_close(
                        optimizer.state[param][key], value, rtol=tolerance, atol=0
                    )


@pytest.mark.parametrize("operation", ["step", "autotune_workspace"])
def test_transposed_parameter_fails_before_mutating_optimizer(operation):
    param = torch.nn.Parameter(torch.ones(5, 4).t())
    optimizer = AdamWSwap(
        [param], device_runtime=CpuRuntime(), optimizer_memory_fraction=0
    )
    optimizer.optimizer_memory_fraction = 0.5
    optimizer.device_runtime = WorkspaceRuntime()
    param.grad = torch.ones_like(param)
    saved = _snapshot(optimizer, [param])
    with pytest.raises(RuntimeError, match="requires contiguous parameter;"):
        if operation == "step":
            optimizer.step()
        else:
            optimizer.autotune_workspace()
    _assert_unchanged(optimizer, [param], saved)
    assert optimizer.workspace is None


def test_empty_tensor_with_gradient_advances_once_without_workspace():
    optimizer, params = _optimizer((0,))
    optimizer.step()
    assert optimizer.param_to_step_map[params[0]].item() == 1
    assert optimizer.workspace is None
    assert optimizer._workspace_plan == WorkspacePlan(1, 0)


def test_amp_skip_does_not_allocate_or_advance_counters(monkeypatch):
    optimizer, params = _optimizer((17,))
    optimizer.zero_grad()
    scaler = torch.amp.GradScaler("cpu", init_scale=8)
    scaler.scale(params[0].sum()).backward()
    params[0].grad.fill_(float("inf"))
    value = params[0].detach().clone()
    monkeypatch.setattr(
        optimizer, "_acquire_workspace", lambda *args, **kwargs: pytest.fail("AMP skip allocated")
    )
    scaler.step(optimizer)
    scaler.update()
    torch.testing.assert_close(params[0], value, rtol=0, atol=0)
    assert optimizer.param_to_step_map[params[0]].item() == 0
    assert optimizer.workspace is None


def test_checkpoint_resume_updates_once(cpu_adamw):
    optimizer, params = _optimizer((33, 17, 1))
    references = [torch.nn.Parameter(param.detach().clone()) for param in params]
    reference = torch.optim.AdamW(references, fused=False, foreach=False)
    for _ in range(2):
        for param, expected in zip(params, references):
            expected.grad = param.grad.clone()
        optimizer.step()
        reference.step()
    saved = copy.deepcopy(optimizer.state_dict())
    resumed, resumed_params = _optimizer((33, 17, 1))
    with torch.no_grad():
        for param, previous in zip(resumed_params, params):
            param.copy_(previous)
    resumed.load_state_dict(saved)
    saved_versions = [param._version for param in resumed_params]
    assert resumed.autotune_workspace() > 0
    assert [param._version for param in resumed_params] == saved_versions
    resumed.step()
    reference.step()
    for param, expected in zip(resumed_params, references):
        torch.testing.assert_close(param, expected, rtol=0, atol=0)
        for key, value in reference.state[expected].items():
            torch.testing.assert_close(resumed.state[param][key], value, rtol=0, atol=0)
        assert resumed.param_to_step_map[param].item() == 3
