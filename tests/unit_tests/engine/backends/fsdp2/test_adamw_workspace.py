"""Chunk layout, stream ordering, and in-place AdamWSwap tuning."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from weakref import ref

import pytest
import torch

from torchturbo.engine.backends.fsdp2.optimizers import adamw
from torchturbo.runtime import TurboDevice
from torchturbo.runtime.cpu import CpuRuntime


@pytest.fixture
def runtime():
    runtime = Mock(spec=CpuRuntime)
    runtime.turbo_device = TurboDevice.CUDA
    runtime.device = torch.device("cpu")
    runtime.memory_info.return_value = (4096, 8192)
    runtime.memory_reserved.return_value = runtime.memory_allocated.return_value = 0
    runtime.supports_async_streams = False
    runtime.new_stream.side_effect = Mock
    runtime.new_event.side_effect = Mock
    runtime.stream.return_value = nullcontext()
    return runtime


@pytest.fixture
def optimizer(runtime):
    param = torch.nn.Parameter(torch.arange(32.0))
    param.grad = torch.ones_like(param)
    return adamw.AdamWSwap([param], device_runtime=runtime)


def _entry(numel, group=None, dtype=torch.float32):
    param = torch.arange(numel, dtype=dtype)
    return (
        param,
        torch.ones_like(param),
        torch.zeros_like(param),
        torch.zeros_like(param),
        torch.tensor(1.0),
        {} if group is None else group,
    )


@pytest.mark.parametrize("name", ["local_param", "local_grad"])
def test_plan_rejects_noncontiguous_views(runtime, name):
    param = torch.zeros(2, 2)
    param.grad = torch.ones_like(param)
    view = param if name == "local_param" else param.grad
    view.t_()
    optimizer = adamw.AdamWSwap([param], device_runtime=runtime)
    with pytest.raises(RuntimeError, match="contiguous"):
        optimizer.step()
    assert optimizer.state[param]["step"].item() == 0


def test_chunks_split_at_remaining_space_and_alias_original_tensors():
    entries = [_entry(size) for size in (1, 0, 10, 2)]
    chunks = list(adamw.AdamWSwap._iter_chunks(entries, 64))
    assert all(isinstance(chunk, list) for chunk in chunks)
    assert [
        [(offset, p.numel()) for p, *_, offset in chunk] for chunk in chunks
    ] == [[(0, 1), (16, 4)], [(0, 6)], [(0, 2)]]
    tail = chunks[1][0]
    for view, source in zip(tail[:4], entries[2][:4], strict=True):
        assert view.data_ptr() == source[4:].data_ptr()
    assert tail[4] is entries[2][4] and tail[5] is entries[2][5]
    for size in (0, 16, 48):
        with pytest.raises(ValueError, match="slot_bytes"):
            list(adamw.AdamWSwap._iter_chunks(entries, size))


def test_serial_batches_by_group_and_dtype_and_reuses_one_moment_sink(optimizer, runtime):
    group = {}
    wide = _entry(2, group, torch.float64)
    entries = [_entry(4, group), wide, _entry(4, group), _entry(4)]
    batches = []

    def update(params, grads, exp_avgs, exp_avg_sqs, steps, group):
        batches.append((id(group), params[0].dtype, len(params)))
        for avg, sq in zip(exp_avgs, exp_avg_sqs, strict=True):
            avg.fill_(1)
            sq.fill_(2)

    sink = torch.zeros(16, dtype=torch.uint8)
    workspace = adamw.DeviceWorkspace(runtime, 256)
    optimizer._run_adamw = update
    optimizer._run_workspace(entries, workspace, 1, 256, cpu_sink=sink)
    assert batches == [
        (id(group), torch.float32, 2),
        (id(group), torch.float64, 1),
        (id(entries[-1][5]), torch.float32, 1),
    ]
    assert (sink.view(torch.float32) == 2).all()
    for _, _, avg, sq, _, _ in entries:
        assert not avg.any() and not sq.any()
    runtime.synchronize_stream.assert_called_once_with(runtime.current_stream())
    runtime.new_stream.assert_not_called()


@pytest.mark.parametrize("trial", [False, True])
def test_two_slots_wait_for_finished_only_on_reuse(optimizer, runtime, trial):
    workspace = adamw.DeviceWorkspace(runtime, 64)
    storage = workspace._require_storage()
    offsets = []

    def update(params, grads, exp_avgs, exp_avg_sqs, steps, group):
        offsets.append(exp_avgs[0].data_ptr() - storage.data_ptr())
        exp_avgs[0].copy_(params[0])
        exp_avg_sqs[0].copy_(params[0])

    entry = _entry(16)
    param, _, avg, sq, _, _ = entry
    sink = torch.empty(16, dtype=torch.uint8) if trial else None
    optimizer._run_adamw = update
    optimizer._run_workspace([entry], workspace, 2, 32, cpu_sink=sink)
    assert offsets == [0, 32, 0, 32]
    if trial:
        assert torch.equal(sink.view(torch.float32), param[-4:])
        assert not avg.any() and not sq.any()
    else:
        torch.testing.assert_close(avg, param)
        torch.testing.assert_close(sq, param)

    caller = runtime.current_stream()
    h2d, d2h, caller_ready, slots = optimizer._pipeline
    assert runtime.record_stream.call_args_list == [
        call(storage, stream) for stream in (caller, h2d, d2h)
    ]
    caller_ready.record.assert_called_once_with(caller)
    assert h2d.wait_event.call_args_list == [call(caller_ready)] + [
        call(done) for _, _, done in slots
    ]
    assert caller.wait_event.call_args_list == [call(ready) for ready, _, _ in slots] * 2
    assert d2h.wait_event.call_args_list == [call(computed) for _, computed, _ in slots] * 2
    for ready, computed, done in slots:
        assert ready.record.call_args_list == [call(h2d)] * 2
        assert computed.record.call_args_list == [call(caller)] * 2
        assert done.record.call_args_list == [call(d2h)] * 2
    runtime.synchronize_stream.assert_called_once_with(d2h)


@pytest.mark.parametrize("num_slots", [1, 2])
@pytest.mark.parametrize("drain_fails", [False, True])
def test_failure_drains_all_streams(optimizer, runtime, num_slots, drain_fails):
    if drain_fails:
        runtime.synchronize_stream.side_effect = [torch.OutOfMemoryError(), None, None]
    optimizer._run_adamw = Mock(side_effect=ValueError("update failed"))
    workspace = adamw.DeviceWorkspace(runtime, num_slots * 32)
    with pytest.raises(torch.OutOfMemoryError if drain_fails else ValueError):
        optimizer._run_workspace([_entry(4)], workspace, num_slots, 32)
    streams = [runtime.current_stream()]
    if num_slots == 2:
        h2d, d2h, _, _ = optimizer._pipeline
        streams = [h2d, *streams, d2h]
    assert runtime.synchronize_stream.call_args_list == [call(s) for s in streams]
    assert optimizer._workspace_update_failed is drain_fails


def test_candidate_ladder_uses_shard_size_and_budget():
    candidates = adamw.AdamWSwap._workspace_candidates
    assert candidates(95, 128, 256, False) == [(1, 96), (1, 128)]
    assert candidates(33, 2048, 1536, True) == [
        (1, 64),
        (2, 64),
        (1, 160),
        (2, 128),
        (1, 512),
        (2, 320),
        (1, 1536),
        (2, 768),
    ]
    assert candidates(128, 256, 96, True) == [(2, 32), (1, 96)]
    assert candidates(32, 32, 256, True) == [(1, 32)]


@pytest.mark.parametrize(
    "oom,expected_plan,expected_trials",
    [
        (False, (1, 128), [64] * 3 + [128] * 3 + [384] * 3),
        (True, (1, 64), [64] * 3 + [128]),
    ],
)
def test_tuning_restores_parameters_and_selects_measured_plan(
    runtime, monkeypatch, oom, expected_plan, expected_trials
):
    params = [torch.nn.Parameter(torch.randn(size)) for size in (13, 13, 13, 0)]
    optimizer = adamw.AdamWSwap(params, device_runtime=runtime)
    originals = [p.detach().clone() for p in params]
    for param in params:
        param.grad = torch.ones_like(param)
        optimizer.state[param]["step"].fill_(7)
    # Ignore the warmup. The 128-byte plan averages 102, within 3% of 100.
    durations = {64: (1, 80, 140), 128: (999, 99, 105), 384: (1, 99, 101)}
    trials = []
    temporary = []
    cause = RuntimeError("allocation failed")
    clock = 0

    def trial(entries, workspace, num_slots, slot_bytes, *, cpu_sink=None):
        nonlocal clock
        if cpu_sink is None:
            assert all(item() is None for item in temporary)
            assert (num_slots, slot_bytes) == expected_plan
            return
        assert cpu_sink.numel() == 64 and not cpu_sink.is_pinned()
        for (p, g, _, _, step, _), param in zip(entries, params, strict=True):
            assert p is param and g is param.grad
            assert step.item() == 8 and step is not optimizer.state[param]["step"]
            p.zero_()
        clock += durations[slot_bytes][trials.count(slot_bytes)]
        trials.append(slot_bytes)
        temporary.extend(map(ref, (workspace._require_storage(), cpu_sink, entries[0][4])))
        if oom and slot_bytes == 128:
            # Keep the cause alive so its traceback would retain the trial tensors.
            try:
                raise cause
            except RuntimeError:
                raise torch.OutOfMemoryError() from cause

    monkeypatch.setattr(adamw, "time", SimpleNamespace(perf_counter=lambda: clock))
    optimizer._run_workspace = trial
    optimizer.step()
    assert trials == expected_trials
    assert optimizer._tuned_workspace_plan == expected_plan
    for param, original in zip(params, originals):
        assert torch.equal(param.view(torch.uint8), original.view(torch.uint8))
        assert (param.grad == 1).all()
        assert optimizer.state[param]["step"].item() == 8


def test_lazy_tuning_runs_overlap_and_downgrades_for_one_step(optimizer, runtime, monkeypatch):
    clock = Mock(return_value=0)
    monkeypatch.setattr(adamw, "time", SimpleNamespace(perf_counter=clock))
    updates = []
    run = optimizer._run_workspace
    # Both 256-byte plans are within 3%. Break the capacity tie by time.
    durations = {(1, 128): 110, (1, 256): 102, (2, 128): 100}

    def measure(entries, workspace, num_slots, slot_bytes, *, cpu_sink=None):
        run(entries, workspace, num_slots, slot_bytes, cpu_sink=cpu_sink)
        if cpu_sink is None:
            updates.append((num_slots, slot_bytes))
        else:
            clock.return_value += durations[num_slots, slot_bytes]

    def update(params, grads, exp_avgs, exp_avg_sqs, steps, group):
        exp_avgs[0].add_(1)

    optimizer._run_workspace = measure
    optimizer._run_adamw = update
    runtime.supports_async_streams = True
    for free in (320, 160, 100, 320):
        runtime.memory_info.return_value = (free, 1024)
        optimizer.step()
    assert updates == [(2, 128), (1, 128), (1, 64), (2, 128)]
    assert runtime.new_stream.call_count == 2
    param = optimizer.param_groups[0]["params"][0]
    assert (optimizer.state[param]["exp_avg"] == 4).all()


def test_unmeasured_plans_allow_later_tuning(runtime, monkeypatch):
    tiny = torch.nn.Parameter(torch.ones(1))
    large = torch.nn.Parameter(torch.ones(32))
    optimizer = adamw.AdamWSwap([tiny, large], device_runtime=runtime)
    monkeypatch.setattr(adamw, "time", SimpleNamespace(perf_counter=lambda: 0))
    optimizer._run_workspace = Mock()

    tiny.grad = torch.ones_like(tiny)
    optimizer.step()
    assert optimizer._tuned_workspace_plan is None

    large.grad = torch.ones_like(large)
    step = optimizer.state[large]["step"]
    with patch.object(step, "clone", side_effect=torch.OutOfMemoryError):
        optimizer.step()
    assert optimizer._tuned_workspace_plan is None
    assert optimizer._run_workspace.call_count == 2

    optimizer.step()
    assert optimizer._tuned_workspace_plan == (1, 128)
    assert step.item() == 2


def test_snapshot_cpu_oom_uses_smallest_plan_without_caching(optimizer):
    optimizer._run_workspace = Mock()
    error = RuntimeError("DefaultCPUAllocator: can't allocate memory")
    with patch.object(torch.Tensor, "to", side_effect=error) as snapshot:
        optimizer.step()
    snapshot.assert_called_once_with("cpu", copy=True)
    optimizer._run_workspace.assert_called_once()
    assert optimizer._run_workspace.call_args.args[2:] == (1, 128)
    assert optimizer._tuned_workspace_plan is None
    assert optimizer._tuned_workspace_shape is None


@pytest.mark.parametrize("sizes,shape", [([24], (96, 192)), ([8] * 5, (32, 320))])
def test_retune_when_max_shard_or_full_slot_more_than_doubles(
    runtime, monkeypatch, sizes, shape
):
    small = [torch.nn.Parameter(torch.ones(8)) for _ in range(2)]
    double = [torch.nn.Parameter(torch.ones(16)) for _ in range(2)]
    large = [torch.nn.Parameter(torch.ones(size)) for size in sizes]
    optimizer = adamw.AdamWSwap(small + double + large, device_runtime=runtime)
    monkeypatch.setattr(adamw, "time", SimpleNamespace(perf_counter=lambda: 0))
    optimizer._run_workspace = Mock()
    optimizer._autotune_workspace = Mock(wraps=optimizer._autotune_workspace)

    def step_with(params):
        optimizer.zero_grad()
        for param in params:
            param.grad = torch.ones_like(param)
        optimizer.step()

    step_with(small)
    step_with(double)
    optimizer._autotune_workspace.assert_called_once()
    assert optimizer._tuned_workspace_plan == (1, 32)
    assert optimizer._tuned_workspace_shape == (32, 128)
    step_with(large)
    assert optimizer._autotune_workspace.call_count == 2
    assert optimizer._tuned_workspace_plan == (1, shape[0])
    assert optimizer._tuned_workspace_shape == shape
    step_with(large)
    step_with(small)
    assert optimizer._autotune_workspace.call_count == 2
    assert optimizer._tuned_workspace_shape == shape


@pytest.mark.parametrize("drain_fails", [False, True])
def test_first_trial_oom_halves_workspace_only_after_drain(optimizer, runtime, drain_fails):
    sizes = []

    def update(params, *args):
        sizes.append(params[0].numel())
        if len(sizes) == 1:
            params[0].zero_()
            if drain_fails:
                runtime.synchronize_stream.side_effect = [torch.OutOfMemoryError("drain"), None]
            raise RuntimeError("Out of memory during trial")

    optimizer._run_adamw = update
    if drain_fails:
        with pytest.raises(torch.OutOfMemoryError, match="drain"):
            optimizer.step()
        with pytest.raises(RuntimeError, match="cannot retry"):
            optimizer.step()
        assert sizes == [16]
    else:
        optimizer.step()
        assert sizes == [16, 8, 8, 8, 8]
        assert optimizer._tuned_workspace_plan is None
    param = optimizer.param_groups[0]["params"][0]
    assert torch.equal(param, torch.arange(32.0))
    assert optimizer.state[param]["step"].item() == (0 if drain_fails else 1)


def test_first_trial_oom_at_minimum_does_not_start_update(runtime):
    param = torch.nn.Parameter(torch.ones(8))
    param.grad = torch.ones_like(param)
    optimizer = adamw.AdamWSwap([param], device_runtime=runtime)
    optimizer._run_adamw = Mock(side_effect=torch.OutOfMemoryError)
    with pytest.raises(torch.OutOfMemoryError, match="32"):
        optimizer.step()
    assert optimizer.state[param]["step"].item() == 0
    assert not optimizer._workspace_update_failed


def test_failed_restore_blocks_retry(optimizer, runtime):
    optimizer._run_workspace = Mock(side_effect=torch.OutOfMemoryError)
    runtime.synchronize_stream.side_effect = RuntimeError("restore sync failed")
    with pytest.raises(RuntimeError, match="restore sync failed"):
        optimizer.step()
    with pytest.raises(RuntimeError, match="cannot retry"):
        optimizer.step()


def test_allocation_oom_halves_capacity_without_changing_cache(optimizer, runtime, monkeypatch):
    runtime.supports_async_streams = True
    optimizer._tuned_workspace_plan = (2, 128)
    optimizer._run_adamw = Mock()
    attempts = []
    allocate = adamw.DeviceWorkspace.__init__

    def allocate_once_with_oom(self, runtime, capacity_bytes):
        attempts.append(capacity_bytes)
        if len(attempts) == 1:
            raise MemoryError()
        allocate(self, runtime, capacity_bytes)

    monkeypatch.setattr(adamw.DeviceWorkspace, "__init__", allocate_once_with_oom)
    optimizer.step()
    assert optimizer._pipeline is None
    optimizer.step()
    assert optimizer._pipeline is not None
    assert attempts == [256, 128, 256]
    assert optimizer._tuned_workspace_plan == (2, 128)


@pytest.mark.parametrize("factory", ["new_stream", "new_event"])
@pytest.mark.parametrize("oom", [False, True])
def test_pipeline_failure_precedes_step_increment(optimizer, runtime, factory, oom):
    runtime.supports_async_streams = True
    optimizer._tuned_workspace_plan = (2, 128)
    optimizer._run_workspace = Mock(wraps=optimizer._run_workspace)
    optimizer._run_adamw = Mock()
    param = optimizer.param_groups[0]["params"][0]
    step = optimizer.state[param]["step"]

    def fail():
        assert step.item() == 0
        raise torch.OutOfMemoryError() if oom else RuntimeError("pipeline failed")

    with patch.object(runtime, factory, side_effect=fail):
        if oom:
            optimizer.step()
        else:
            with pytest.raises(RuntimeError, match="pipeline failed"):
                optimizer.step()
            assert step.item() == 0
    assert optimizer._pipeline is None
    if not oom:
        optimizer.step()
    optimizer._run_workspace.assert_called_once()
    assert optimizer._run_workspace.call_args.args[2:] == (1 if oom else 2, 128)
    assert step.item() == 1


def test_update_oom_blocks_retry_after_incrementing_step(optimizer):
    optimizer._tuned_workspace_plan = (1, 128)
    optimizer._run_adamw = Mock(side_effect=torch.OutOfMemoryError("update failed"))
    with pytest.raises(torch.OutOfMemoryError, match="update failed"):
        optimizer.step()
    with pytest.raises(RuntimeError, match="cannot retry"):
        optimizer.step()
    param = optimizer.param_groups[0]["params"][0]
    assert optimizer.state[param]["step"].item() == 1
    optimizer._run_adamw.assert_called_once()
