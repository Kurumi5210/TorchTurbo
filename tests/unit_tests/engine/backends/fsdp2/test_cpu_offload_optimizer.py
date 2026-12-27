"""Tests for AdamW optimizer-state CPU offload with a per-step device workspace."""

import os
import sys
import types
from unittest.mock import Mock, patch

os.environ.setdefault("TORCH_TURBO_DISABLE", "1")

if "grouped_gemm" not in sys.modules:  # pragma: no cover - env shim
    _gg = types.ModuleType("grouped_gemm")
    _gg.ops = types.SimpleNamespace()
    sys.modules["grouped_gemm"] = _gg

import pytest
import torch

from torchturbo.engine.backends.fsdp2.config import (
    CPUOffloadConfig,
    FSDPConfig,
)
from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.backends.fsdp2.optimizers import AdamWSwap, adamw
from torchturbo.engine.optimizers import OptimizerClassPlan
from torchturbo.runtime import TurboDevice
from torchturbo.runtime.cpu import CpuRuntime


class SyncRuntime(CpuRuntime):
    """Exercise device workspaces synchronously on CPU tensors."""

    turbo_device = TurboDevice.CUDA
    device = torch.device("cpu")
    free = 100

    def memory_info(self):
        return self.free, 1024

    def memory_reserved(self):
        return 0

    def memory_allocated(self):
        return 0


# torch mis-dispatches CPU work to the MPS backend on MPS builds without
# CUDA (Apple silicon laptops): any op on a pin_memory=True CPU tensor and
# CPU fused AdamW both hit "missing kernel for mps" or crash the process.
# CUDA/NPU hosts are unaffected.
CPU_FUSED_ADAMW_BROKEN = (
    torch.backends.mps.is_built() and not torch.cuda.is_available()
)
requires_cpu_fused_adamw = pytest.mark.skipif(
    CPU_FUSED_ADAMW_BROKEN,
    reason="pin_memory/fused CPU ops mis-dispatch to the MPS backend on this torch build",
)


def _offload_adamw(param_groups, optimizer_memory_fraction=0.8, **kwargs):
    return AdamWSwap(
        param_groups,
        device_runtime=SyncRuntime(),
        optimizer_memory_fraction=optimizer_memory_fraction,
        **kwargs,
    )


def _clone_groups(params):
    return [
        {"params": [params[0], params[1]], "lr": 2e-3, "weight_decay": 0.1},
        {"params": params[2:], "lr": 5e-4, "weight_decay": 0.0},
    ]


@requires_cpu_fused_adamw
@pytest.mark.parametrize("fraction", [0, 0.8, None], ids=["host", "fixed", "auto"])
def test_cpu_offload_adamw_matches_adamw(fraction):
    torch.manual_seed(7)
    reference_params = [
        torch.nn.Parameter(torch.randn(3, 4)),
        torch.nn.Parameter(torch.randn(5)),
        torch.nn.Parameter(torch.randn(2, 3)),
        torch.nn.Parameter(torch.empty(0)),
    ]
    offloaded_params = [
        torch.nn.Parameter(param.detach().clone()) for param in reference_params
    ]
    reference = torch.optim.AdamW(_clone_groups(reference_params), fused=True)
    offload = _offload_adamw(_clone_groups(offloaded_params), fraction)
    if fraction is None:
        # Exercise both chunked and full updates during the first autotune.
        offload.device_runtime.free = 180
    offload.load_state_dict(offload.state_dict())
    reference_scheduler = torch.optim.lr_scheduler.StepLR(reference, step_size=1, gamma=0.8)
    offload_scheduler = torch.optim.lr_scheduler.StepLR(offload, step_size=1, gamma=0.8)

    for step in range(4):
        for index, (reference_param, offload_param) in enumerate(
            zip(reference_params, offloaded_params)
        ):
            if step == 0 and index == 1:
                continue
            grad = torch.randn_like(reference_param)
            reference_param.grad = grad
            offload_param.grad = grad.clone()

        reference.step()
        offload.step()
        assert offload.workspace is None
        assert (offload._tuned_workspace_plan is not None) == (fraction is None)
        reference_scheduler.step()
        offload_scheduler.step()

        for reference_param, offload_param in zip(reference_params, offloaded_params):
            torch.testing.assert_close(offload_param, reference_param, rtol=0, atol=0)
        reference.zero_grad()
        offload.zero_grad()

    for reference_param, offload_param in zip(reference_params, offloaded_params):
        for key in offload.state_keys:
            cpu_state = offload.param_to_cpu_states_map[offload_param][key]
            torch.testing.assert_close(
                cpu_state, reference.state[reference_param][key], rtol=0, atol=0
            )
            assert cpu_state.device.type == "cpu"
        torch.testing.assert_close(
            offload.param_to_step_map[offload_param],
            reference.state[reference_param]["step"],
        )
    assert set(offload.state) == set(offloaded_params)
    for offload_param in offloaded_params:
        assert offload.state[offload_param]["step"] is offload.param_to_step_map[offload_param]
        assert (
            offload.state[offload_param]["exp_avg"]
            is offload.param_to_cpu_states_map[offload_param]["exp_avg"]
        )
    assert [group["lr"] for group in offload.param_groups] == [
        group["lr"] for group in reference.param_groups
    ]


@requires_cpu_fused_adamw
def test_host_update_adamw_matches_adamw():
    torch.manual_seed(11)
    reference_params = [
        torch.nn.Parameter(torch.randn(3, 4)),
        torch.nn.Parameter(torch.randn(5)),
        torch.nn.Parameter(torch.randn(2, 3)),
    ]
    cpu_params = [
        torch.nn.Parameter(param.detach().clone()) for param in reference_params
    ]
    reference = torch.optim.AdamW(_clone_groups(reference_params), fused=True)
    cpu_update = _offload_adamw(
        _clone_groups(cpu_params), optimizer_memory_fraction=0
    )
    assert not hasattr(cpu_update, "param_to_cpu_param_map")

    for _ in range(4):
        for reference_param, cpu_param in zip(reference_params, cpu_params):
            grad = torch.randn_like(reference_param)
            reference_param.grad = grad
            cpu_param.grad = grad.clone()
        reference.step()
        cpu_update.step()
        reference.zero_grad()
        cpu_update.zero_grad()

    for reference_param, cpu_param in zip(reference_params, cpu_params):
        torch.testing.assert_close(cpu_param, reference_param, rtol=0, atol=0)
        for key in cpu_update.state_keys:
            torch.testing.assert_close(
                cpu_update.param_to_cpu_states_map[cpu_param][key],
                reference.state[reference_param][key],
                rtol=0,
                atol=0,
            )
    assert set(cpu_update.state) == set(cpu_params)


def test_step_on_device_requires_workspace():
    params = [torch.nn.Parameter(torch.ones(4))]
    optimizer = AdamWSwap(params, device_runtime=CpuRuntime())
    params[0].grad = torch.ones_like(params[0])

    with pytest.raises(RuntimeError, match="workspace is unavailable"):
        optimizer.step()

    assert optimizer.state[params[0]]["step"].item() == 0


def test_device_workspace_views_share_temporary_storage():
    workspace = adamw.DeviceWorkspace(SyncRuntime(), capacity_bytes=256)
    tensor = torch.zeros(4)

    view = workspace.view_like(0, tensor)

    assert view.untyped_storage().data_ptr() == workspace._storage.data_ptr()


def test_device_workspace_skips_cpu_runtime():
    assert not adamw.DeviceWorkspace(CpuRuntime(), capacity_bytes=32).is_available


def test_device_workspace_raises_when_capacity_insufficient():
    runtime = types.SimpleNamespace(
        turbo_device=TurboDevice.NPU,
        device=torch.device("meta"),
    )
    with pytest.raises(RuntimeError, match="too small"):
        adamw.DeviceWorkspace(runtime, capacity_bytes=10)


def test_empty_grad_counts_as_a_step_without_tuning():
    runtime = SyncRuntime()
    runtime.free = 0
    param = torch.nn.Parameter(torch.empty(0))
    optimizer = AdamWSwap([param], device_runtime=runtime)

    optimizer.step()
    assert optimizer.state[param]["step"].item() == 0
    param.grad = torch.empty_like(param)
    optimizer.step()
    assert optimizer.state[param]["step"].item() == 1
    assert optimizer._tuned_workspace_plan is None


def test_host_failure_blocks_retries_only_after_mutation(monkeypatch):
    param = torch.nn.Parameter(torch.ones(4))
    param.grad = torch.ones_like(param)
    optimizer = AdamWSwap(
        [param], device_runtime=CpuRuntime(), optimizer_memory_fraction=0
    )
    with patch("torch.empty_like", side_effect=torch.OutOfMemoryError):
        with pytest.raises(torch.OutOfMemoryError):
            optimizer.step()
    assert optimizer.state[param]["step"].item() == 0

    update = Mock(side_effect=RuntimeError("host update failed"))
    monkeypatch.setattr(optimizer, "_run_adamw", update)

    with pytest.raises(RuntimeError, match="host update failed"):
        optimizer.step()
    with pytest.raises(RuntimeError, match="cannot retry"):
        optimizer.step()
    assert optimizer.state[param]["step"].item() == 1
    update.assert_called_once()


def test_auto_workspace_budget_includes_cached_memory(monkeypatch):
    runtime = SyncRuntime()
    monkeypatch.setattr(runtime, "memory_reserved", lambda: 240)
    monkeypatch.setattr(runtime, "memory_allocated", lambda: 40)
    optimizer = AdamWSwap([torch.nn.Parameter(torch.ones(5))], device_runtime=runtime)

    # 90% of 100 free + 200 cached bytes, rounded down to a multiple of 32.
    assert optimizer._workspace_budget() == 256


def test_explicit_fraction_skips_tuning_and_raises_on_first_oom(monkeypatch):
    runtime = SyncRuntime()
    runtime.free = 320
    param = torch.nn.Parameter(torch.ones(24))
    param.grad = torch.ones_like(param)
    optimizer = AdamWSwap(
        [param], device_runtime=runtime, optimizer_memory_fraction=0.5
    )
    monkeypatch.setattr(optimizer, "_autotune_workspace", pytest.fail)
    allocate = Mock(wraps=adamw.DeviceWorkspace, side_effect=torch.OutOfMemoryError)
    monkeypatch.setattr(adamw, "DeviceWorkspace", allocate)

    with pytest.raises(torch.OutOfMemoryError):
        optimizer.step()
    allocate.assert_called_once_with(runtime, 160)
    assert optimizer._tuned_workspace_plan is None
    assert optimizer.state[param]["step"].item() == 0


def test_insufficient_workspace_budget_leaves_state_unchanged():
    runtime = SyncRuntime()
    runtime.free = 35
    param = torch.nn.Parameter(torch.ones(16))
    param.grad = torch.ones_like(param)
    optimizer = AdamWSwap([param], device_runtime=runtime)

    with pytest.raises(RuntimeError, match="too small"):
        optimizer.step()
    assert optimizer.state[param]["step"].item() == 0
    assert optimizer._tuned_workspace_plan is None
    torch.testing.assert_close(param, torch.ones_like(param))


@requires_cpu_fused_adamw
def test_workspace_adamw_matches_adamw(monkeypatch):
    torch.manual_seed(13)
    # Whole SIMD vectors avoid rounding differences in fused AdamW's scalar tail.
    reference_param = torch.nn.Parameter(torch.randn(16, 3))
    workspace_param = torch.nn.Parameter(reference_param.detach().clone())
    reference = torch.optim.AdamW([reference_param], fused=True)
    workspace_update = _offload_adamw([workspace_param])
    allocate = Mock(wraps=adamw.DeviceWorkspace)
    monkeypatch.setattr(adamw, "DeviceWorkspace", allocate)

    assert workspace_update.workspace is None

    for free, expected in [(320, 256), (160, 128), (512, 384)]:
        workspace_update.device_runtime.free = free
        grad = torch.randn_like(reference_param)
        reference_param.grad = grad
        workspace_param.grad = grad.clone()
        reference.step()
        workspace_update.step()
        allocate.assert_called_with(workspace_update.device_runtime, expected)
        assert workspace_update.workspace is None
        reference.zero_grad()
        workspace_update.zero_grad()

    torch.testing.assert_close(workspace_param, reference_param, rtol=0, atol=0)
    for key in workspace_update.state_keys:
        torch.testing.assert_close(
            workspace_update.param_to_cpu_states_map[workspace_param][key],
            reference.state[reference_param][key],
            rtol=0,
            atol=0,
        )


def test_prepare_optimizer_rejects_unsupported_optimizer():
    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend.fsdp_config = FSDPConfig(
        cpu_offload=CPUOffloadConfig(
            enabled=True,
            mode="optimizer",
        )
    )
    backend._device_runtime = CpuRuntime()
    backend._mesh = {"edp": object()}
    plan = OptimizerClassPlan(
        torch.nn.Linear(1, 1),
        torch.optim.SGD,
        {"lr": 1e-3, "weight_decay": 0.0},
    )

    with pytest.raises(ValueError, match="only supports AdamW"):
        backend.prepare_optimizer(plan)


@pytest.mark.parametrize("fraction", [None, 0.8])
def test_prepare_optimizer_builds_adamw_swap(fraction):
    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend.fsdp_config = FSDPConfig(
        cpu_offload=CPUOffloadConfig(
            enabled=True,
            mode="optimizer",
            optimizer_memory_fraction=fraction,
        )
    )
    backend._device_runtime = SyncRuntime()
    backend._mesh = {"edp": object()}
    model = torch.nn.Linear(1, 1)
    plan = OptimizerClassPlan(
        model,
        torch.optim.AdamW,
        {"lr": 1e-3, "weight_decay": 0.0, "fused": True},
    )

    optimizer = backend.prepare_optimizer(plan)

    assert isinstance(optimizer, AdamWSwap)
    assert optimizer.optimizer_memory_fraction == fraction
    assert optimizer.defaults["fused"] is True
    assert optimizer.param_to_name_map[model.weight] == "weight"
    assert optimizer.param_to_name_map[model.bias] == "bias"


def test_prepare_optimizer_builds_host_update_adamw():
    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend.fsdp_config = FSDPConfig(
        cpu_offload=CPUOffloadConfig(
            enabled=True,
            mode="optimizer",
            optimizer_memory_fraction=0,
        )
    )
    backend._device_runtime = SyncRuntime()
    backend._mesh = {"edp": object()}
    plan = OptimizerClassPlan(
        torch.nn.Linear(1, 1),
        torch.optim.AdamW,
        {"lr": 1e-3, "weight_decay": 0.0, "fused": True},
    )

    optimizer = backend.prepare_optimizer(plan)

    assert isinstance(optimizer, AdamWSwap)
    assert optimizer.optimizer_memory_fraction == 0
    assert optimizer.defaults["fused"] is True


def test_prepare_optimizer_keeps_original_class_without_optimizer_offload():
    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend.fsdp_config = FSDPConfig(
        cpu_offload=CPUOffloadConfig(enabled=True, mode="full")
    )
    backend._device_runtime = SyncRuntime()
    backend._mesh = {"edp": object()}
    plan = OptimizerClassPlan(
        torch.nn.Linear(1, 1),
        torch.optim.AdamW,
        {"lr": 1e-3, "weight_decay": 0.0, "fused": True},
    )

    optimizer = backend.prepare_optimizer(plan)

    assert type(optimizer) is torch.optim.AdamW
