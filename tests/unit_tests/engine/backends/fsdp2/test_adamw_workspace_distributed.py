"""Two-rank Gloo coverage of AdamWSwap planning and failure handling."""

import os
import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from torchturbo.engine.backends.fsdp2.optimizers import adamw
from torchturbo.runtime import TurboDevice
from torchturbo.runtime.cpu import CpuRuntime


class _Runtime(CpuRuntime):
    """Use CPU storage and Gloo for the device workspace path."""

    turbo_device = TurboDevice.CUDA
    device = torch.device("cpu")
    free = 320

    def memory_info(self):
        return self.free, 1024

    def memory_reserved(self):
        return 0

    def memory_allocated(self):
        return 0


def _check_blocked_retry(optimizer, param, expected_step):
    assert optimizer.state[param]["step"].item() == expected_step
    assert optimizer._workspace_update_failed
    with pytest.raises(RuntimeError, match="cannot retry"):
        optimizer.step()


def _check_empty_shard(rank):
    mesh = init_device_mesh("cpu", (2,))
    param = torch.nn.Parameter(distribute_tensor(torch.ones(1, 16), mesh, [Shard(0)]))
    param.grad = torch.ones_like(param)
    runtime = _Runtime()
    if rank == 1:
        runtime.free = 0
    optimizer = adamw.AdamWSwap([param], device_runtime=runtime)
    step = optimizer.state[param]["step"]
    # The empty rank still participates in the vote on each trial.
    error = RuntimeError("trial failed")
    with (
        patch.object(optimizer, "_run_adamw", side_effect=error) as run,
        pytest.raises(RuntimeError, match="another rank" if rank else "trial failed"),
    ):
        optimizer.step()
    assert run.called == (rank == 0)
    assert step.item() == 0

    # Only the empty rank supports overlap. Both ranks need the same serial ladder.
    with (
        patch.object(_Runtime, "supports_async_streams", rank == 1),
        patch.object(
            optimizer, "_autotune_workspace", wraps=optimizer._autotune_workspace
        ) as tune,
        patch.object(step, "clone", side_effect=torch.OutOfMemoryError()) as clone,
    ):
        optimizer.step()
    assert tune.call_args.args[1] == [(1, 64), (1, 128)]
    assert clone.called == (rank == 0)
    assert optimizer._tuned_workspace_plan is None
    assert step.item() == 1
    assert param.to_local().numel() == (16 if rank == 0 else 0)
    assert (param.to_local() < 1).all()

    # With trials stubbed out, only rank 0 synchronizes during restoration.
    for trial_error in (None, RuntimeError("trial failed")):
        optimizer = adamw.AdamWSwap([param], device_runtime=runtime)
        restore_error = RuntimeError("restore failed")
        stage = "autotuning" if trial_error else "autotune cleanup"
        message = f"{stage} failed on another rank" if rank else "restore failed"
        with (
            patch.object(optimizer, "_run_workspace", side_effect=trial_error),
            patch.object(runtime, "synchronize_stream", side_effect=restore_error),
            pytest.raises(RuntimeError, match=message) as failure,
        ):
            optimizer.step()
        if rank == 0:
            assert failure.value is restore_error
            assert failure.value.__cause__ is trial_error
        _check_blocked_retry(optimizer, param, 0)


def _check_tuning(rank):
    # Rank 0 needs the largest full slot (576), rank 1 has the largest
    # shard (64). Both ranks must try the same ladder: 64, 128, 256, 576.
    sizes = [8] * 9 if rank == 0 else [16]
    params = [torch.nn.Parameter(torch.ones(size)) for size in sizes]
    for param in params:
        param.grad = torch.ones_like(param)
    runtime = _Runtime()
    runtime.free = 1024
    optimizer = adamw.AdamWSwap(params, device_runtime=runtime)
    update = optimizer._run_workspace
    trials = []
    clock = 0
    # After warmup, worst-rank times average 4 even though each rank averages 2.5.
    durations = iter((1, 4, 1) if rank == 0 else (1, 1, 4))

    def measure(entries, workspace, num_slots, slot_bytes, *, cpu_sink=None):
        nonlocal clock
        if cpu_sink is None:
            return update(entries, workspace, num_slots, slot_bytes)
        trials.append(slot_bytes)
        entries[0][0].zero_()
        if rank == 1 and slot_bytes == 256:
            raise torch.OutOfMemoryError()
        clock += next(durations, 3)

    with (
        patch.object(adamw, "time", SimpleNamespace(perf_counter=lambda: clock)),
        patch.object(optimizer, "_run_workspace", measure),
    ):
        optimizer.step()
    assert trials == [64] * 3 + [128] * 3 + [256] * (3 if rank == 0 else 1)
    assert optimizer._tuned_workspace_plan == (1, 128)
    assert optimizer._tuned_workspace_shape == (64, 576)
    for param in params:
        assert optimizer.state[param]["step"].item() == 1
        assert (param > 0).all() and (param < 1).all()


def _check_step_failures(rank):
    param = torch.nn.Parameter(torch.ones(4, 8))
    runtime = _Runtime()
    if rank == 1:
        runtime.free = 160
    optimizer = adamw.AdamWSwap([param], device_runtime=runtime)
    fixed = adamw.AdamWSwap(
        [param], device_runtime=runtime, optimizer_memory_fraction=1.0
    )
    param.grad = torch.ones(8, 4).t() if rank else torch.ones_like(param)
    with pytest.raises(RuntimeError):
        optimizer.step()
    param.grad = torch.ones_like(param)

    attempts = []
    workspaces = []
    allocate_workspace = adamw.DeviceWorkspace.__init__

    def allocate(self, device_runtime, capacity_bytes):
        attempts.append(capacity_bytes)
        if rank == 1 and capacity_bytes > limit:
            raise error()
        allocate_workspace(self, device_runtime, capacity_bytes)
        workspaces.append(ref(self._require_storage()))

    with patch.object(adamw.DeviceWorkspace, "__init__", allocate):
        limit = 0
        error = RuntimeError
        with pytest.raises(RuntimeError) as failure:
            optimizer.step()
        assert attempts == [128]
        if rank == 0:
            assert "allocation" in str(failure.value)
            assert workspaces[0]() is None

        attempts.clear()
        error = torch.OutOfMemoryError
        with pytest.raises(torch.OutOfMemoryError):
            fixed.step()
        assert attempts == [160]
        assert fixed._tuned_workspace_plan is None
        assert fixed.state[param]["step"].item() == 0

        attempts.clear()
        with pytest.raises(torch.OutOfMemoryError):
            optimizer.step()
        assert attempts == [128, 64, 32]
        assert optimizer.state[param]["step"].item() == 0
        assert (param == 1).all()

        attempts.clear()
        # Only rank 0 runs the first trial. Both must halve its capacity.
        runtime.free = 320
        limit = 64
        optimizer.step()
        assert optimizer._tuned_workspace_plan is None
        runtime.free = 160
        limit = 128
        optimizer.step()
        assert attempts == [128, 64, 128]
        assert optimizer.state[param]["step"].item() == 2
        assert all(workspace() is None for workspace in workspaces)


def _check_update_failures(rank):
    param = torch.nn.Parameter(torch.ones(16))
    param.grad = torch.ones_like(param)
    runtime = _Runtime()
    optimizer = adamw.AdamWSwap([param], device_runtime=runtime)
    if rank == 1:
        optimizer._run_adamw = Mock(side_effect=torch.OutOfMemoryError("trial OOM"))
        # The drain fails, then the parameter restore succeeds.
        runtime.synchronize_stream = Mock(
            side_effect=[torch.OutOfMemoryError("drain failed"), None]
        )
    message = "drain failed" if rank else "autotuning failed on another rank"
    with pytest.raises(RuntimeError, match=message):
        optimizer.step()
    _check_blocked_retry(optimizer, param, 0)

    optimizer = adamw.AdamWSwap(
        [param], device_runtime=_Runtime(), optimizer_memory_fraction=1.0
    )
    if rank == 1:
        optimizer._run_adamw = Mock(side_effect=torch.OutOfMemoryError("update OOM"))
    message = "update OOM" if rank else "update failed on another rank"
    with pytest.raises(RuntimeError, match=message):
        optimizer.step()
    _check_blocked_retry(optimizer, param, 1)


def _run(rank, init_file):
    os.environ.setdefault(
        "GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo"
    )
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        _check_empty_shard(rank)
        _check_tuning(rank)
        _check_step_failures(rank)
        _check_update_failures(rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo"
)
@pytest.mark.skipif(
    torch.backends.mps.is_built() and not torch.cuda.is_available(),
    reason="CPU fused AdamW can mis-dispatch to MPS on this torch build",
)
def test_adamw_workspace_coordination(tmp_path):
    mp.spawn(_run, args=(str(tmp_path / "init"),), nprocs=2)
