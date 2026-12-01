"""Coordinate formula sizing and pre-update allocation failures across two Gloo ranks."""

import os
import sys
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .test_adamw_workspace import (
    AdamWSwap,
    DeviceWorkspace,
    WorkspaceRuntime,
    _assert_matches_reference,
    _optimizer,
    _reference_adamw,
    _run_cpu_adamw,
)


def _worker(rank, init_file):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        runtime = WorkspaceRuntime(free=2048 if rank == 0 else 256)
        optimizer, params = _optimizer((33, 17), runtime)
        reference, copies = _reference_adamw(optimizer, params)
        attempts = []
        allocate = DeviceWorkspace.__init__

        def fail_on_rank_one(workspace, runtime, capacity):
            attempts.append(capacity)
            if rank == 1 and capacity > 64:
                raise torch.OutOfMemoryError("injected allocation OOM on rank one")
            allocate(workspace, runtime, capacity)

        with patch.object(AdamWSwap, "_run_adamw", _run_cpu_adamw):
            for p in params:
                p.grad = None
            optimizer.step()
            assert optimizer.workspace is None and optimizer._workspace_plan.capacity_bytes == 0
            for p, other in zip(params, copies):
                p.grad = None if rank == 1 else torch.ones_like(p)
                other.grad = p.grad
            optimizer.step()
            reference.step()
            assert optimizer._workspace_plan.capacity_bytes == (448 if rank == 0 else 0)
            _assert_matches_reference(optimizer, params, reference, copies)

            # Activate the formerly empty rank and fail its allocation once.
            for p, other in zip(params, copies):
                p.grad = torch.ones_like(p)
                other.grad = p.grad
            with patch.object(DeviceWorkspace, "__init__", fail_on_rank_one):
                optimizer.step()
                reference.step()
                assert attempts == [128, 64]
                _assert_matches_reference(optimizer, params, reference, copies)
                runtime.free = 4096
                optimizer.step()
                reference.step()
                assert attempts == [128, 64, 64]
                _assert_matches_reference(optimizer, params, reference, copies)

                # Explicit sizing must surface the OOM on both ranks.
                optimizer.optimizer_memory_fraction = 0.5
                before = [int(optimizer.state[p]["step"].item()) for p in params]
                with pytest.raises(torch.OutOfMemoryError, match="before any update"):
                    optimizer.step()
                assert attempts[-1] == 2048
                assert before == [int(optimizer.state[p]["step"].item()) for p in params]

        # The original group still works after the failed allocation.
        token = torch.tensor(rank + 1)
        dist.all_reduce(token)
        assert token.item() == 3
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not (dist.is_available() and dist.is_gloo_available()), reason="requires Gloo")
def test_formula_plan_and_oom_retry_across_ranks(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)
