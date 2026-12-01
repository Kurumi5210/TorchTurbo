"""Time AdamWSwap slot sizes on one accelerator using disposable local shards."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from torchturbo.engine.backends.fsdp2.optimizers.adamw import AdamWSwap
from torchturbo.engine.backends.fsdp2.optimizers.adamw_workspace import (
    DeviceWorkspace,
    PipelineStreams,
    WorkspacePlan,
    bind_parameters,
    choose_workspace_plan,
    run_workspace,
    single_chunk_slot_bytes,
)
from torchturbo.runtime import get_device_runtime


def candidate_plans(shard_bytes: int, full_bytes: int, budget: int, overlap: bool) -> list[WorkspacePlan]:
    """Sweep from the largest shard to each useful endpoint, including the default."""
    default = choose_workspace_plan(shard_bytes, full_bytes, budget, overlap)
    plans = {default}
    for slots in ((1, 2) if overlap else (1,)):
        limit = min(full_bytes if slots == 1 else full_bytes - 32, budget // slots)
        limit = limit // 32 * 32
        if limit < 32:
            continue
        size = min((shard_bytes + 31) // 32 * 32, limit)
        while size < limit:
            plans.add(WorkspacePlan(slots, size))
            size *= 2
        plans.add(WorkspacePlan(slots, limit))
    return sorted(plans, key=lambda plan: (plan.slot_bytes, plan.num_slots))


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-numels", nargs="+", type=int, required=True,
                        help="Element counts of the local parameter shards")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--budget-mib", type=float, help="Cap the total device workspace")
    parser.add_argument("--samples", type=int, default=3, help="Timed updates per plan, after one warmup")
    args = parser.parse_args()
    if min(args.shard_numels) <= 0 or args.samples <= 0:
        parser.error("shard sizes and sample count must be positive")
    runtime = get_device_runtime()
    if runtime.device.type == "cpu":
        parser.error("a CUDA or NPU device is required")
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    params = [torch.nn.Parameter(torch.empty(n, dtype=dtype, device=runtime.device)) for n in args.shard_numels]
    for param in params:
        param.grad = torch.full_like(param, 0.125)
    optimizer = AdamWSwap(params, lr=1e-3, device_runtime=runtime)
    group = optimizer.param_groups[0]
    active = [(param, group) for param in params]
    bound = bind_parameters(active, optimizer.param_to_cpu_states_map)
    shard_bytes = max(param.nbytes for param in params)
    full_bytes = single_chunk_slot_bytes(bound)
    free, _ = runtime.memory_info()
    budget = int(0.9 * free)
    if args.budget_mib is not None:
        budget = min(budget, int(args.budget_mib * (1 << 20)))
    if budget < 32:
        parser.error("the workspace budget must accommodate at least 32 bytes")
    overlap = runtime.supports_async_streams
    default = choose_workspace_plan(shard_bytes, full_bytes, budget, overlap)
    for plan in candidate_plans(shard_bytes, full_bytes, budget, overlap):
        result = {"slots": plan.num_slots, "slot_bytes": plan.slot_bytes, "formula": plan == default}
        try:
            workspace = DeviceWorkspace(runtime, plan.capacity_bytes)
        except torch.OutOfMemoryError:
            print(json.dumps({**result, "allocation_oom": True}), flush=True)
            continue
        pipeline = PipelineStreams(runtime) if plan.num_slots == 2 else None
        for item in bound:
            item.local_param.fill_(0.5)
            item.exp_avg.fill_(0.05)
            item.exp_avg_sq.fill_(0.01)
            optimizer.param_to_step_map[item.original].fill_(1)
        times = []
        for trial in range(args.samples + 1):
            optimizer._advance_steps(active)
            runtime.synchronize()
            start = perf_counter()
            run_workspace(bound, plan, workspace, optimizer.param_to_step_map, optimizer._run_adamw,
                          pipeline=pipeline)
            elapsed_ms = (perf_counter() - start) * 1000
            if trial:
                times.append(elapsed_ms)
        print(json.dumps({**result, "samples_ms": times, "median_ms": median(times)}), flush=True)
        del workspace


if __name__ == "__main__":
    main()
