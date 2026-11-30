# Review：a09e1a9 `feat(optimizer): tune chunked AdamW swap workspaces`

- 被评审 commit：`a09e1a9ba68139a1d31568a9b8a68e156f5ace88`（父 commit `cccd6de`）
- 评审日期：2026-11-26
- 涉及范围：`optimizers/adamw.py`（重写）、新增 `optimizers/adamw_workspace.py`、`config.py`、`muon.py`、README 及 3 个新测试文件
- 第二轮：复核 Codex 根据本评审改的版本 `54eeedb`（分支 `dev-chunk-optimizer`），见文末
  [第二轮复核](#第二轮复核)；修复方案见 [建议修复方案](#建议修复方案)，
  补丁文件 [`a09e1a9-adamw-workspace-fixes.patch`](a09e1a9-adamw-workspace-fixes.patch)
- 第三轮：按讨论结果增加"OOM 时缩小范围重试"，并说明重试时状态为什么正确，见
  [修复 F](#修复-f校准或分配-oom-时缩小范围重试)；预算系数从 0.95 改为 0.9，见
  [修复 G](#修复-g预算系数从-095-改为-09)
- 第四轮：修复 A–G 已由 `77eeeb4` 合入 `dev-chunk-optimizer`。复核其后的 `c6fd417`，并报告合入后
  发现的问题，见文末 [第四轮复核](#第四轮复核)
- 第五轮：分支压成单个提交 `a003f3f`。确认第 5、6、7、9 条已修，并就"自动校准是否值这些代码"
  提出简化方案，见文末 [第五轮复核](#第五轮复核)

下文的行号都以 a09e1a9 为准（第四轮以 c6fd417 为准，第五轮以 a003f3f 为准）；没有写目录的文件都在
`src/torchturbo/engine/backends/fsdp2/optimizers/` 下。

## 结论

主体实现可靠，但在 checkpoint resume 场景下有一个会撑爆 host 内存的问题（第 1 条），
建议合入前修掉。第 2 条和第 1 条可以用同一处改动修复。第 3 条是设计层面的取舍，
需要和作者讨论。

| # | 严重程度 | 问题 | 位置 | `54eeedb` 状态 | 修复方案 |
|---|---|---|---|---|---|
| 1 | 高 | resume 时 pinned sink 的大小约等于 95% 空闲显存，和模型状态大小无关，校准后也不释放 | `adamw.py:389-392` | 部分修复：sink 大小已修，pinned 缓存仍不释放 | A、B |
| 2 | 中 | 扫描范围不按 moment 总量截断，产生大量冗余候选 | `adamw.py:265-285` | 未修 | A |
| 3 | 中 | 默认行为改变，方案不再适用时没有自动回退 | `adamw.py:245-253`、`config.py:71` | 未修 | C、D，默认值需作者决定 |
| 4 | 低 | 计时噪声、起始 slot 大小、README 粒度 | 见下文 | 未修 | E，其余需作者决定 |

## 已核实没有问题的部分

- **数学等价**：AdamW 是逐元素更新，把一个参数切成多个 chunk 后，结果和整块计算一致。
  `torch._fused_adamw_` 这个底层 op 本身不给 step 加一（旧代码是在 `_run_adamw` 里手动
  `step.add_(1)`），新代码把加一统一挪到 `_advance_steps`（`adamw.py:559-562`），所以一个参数
  跨多个 chunk 时 step 也只加一次。fused kernel 在不传 `grad_scale` 时不会改写 grad，
  所以"校准不改变梯度"的说法成立。
- **分布式协调**：`_autotune_workspace`、`_benchmark_workspace`、`_acquire_workspace`、
  `_step_on_device` 的所有失败路径都先 all_reduce 再一起抛错。各 rank 调用 collective 的
  次数一致：候选列表由全局归约后的 `shard`、`budget`、`overlap` 算出，各 rank 完全相同；
  空 rank 用同样数量的 `(1, 0)` 方案占位。我没找到会死锁的分支。
- **双槽流水线**（`adamw_workspace.py:376-413`）：h2d 等 `finished`，compute 等 `input_ready`，
  d2h 等 `compute_done`，同一个 slot 复用前一定会等上一轮 D2H 完成。最后对 d2h 做 host 同步
  就隐含了全部 compute 和 h2d 都已完成，所以 `_step_on_device` 里不同步就直接
  `_drop_workspace()` 是安全的（另有 `record_stream` 兜底）。异常时会 drain 三条流，
  不会去等一个还没 record 的事件。
- **零态恢复**：`reset_workspace_moments` 用的 `iter_chunks` 覆盖了所有 bound 参数的全部元素，
  每次 trial 写回的真实 CPU moment 都会被清回零。

## 测试情况

在本机 CPU 版 torch 2.10 的 venv 上跑了：

```
tests/engine/backends/fsdp2/test_adamw_pipeline.py
tests/engine/backends/fsdp2/test_adamw_workspace.py
tests/engine/backends/fsdp2/test_adamw_workspace_distributed.py
tests/engine/backends/fsdp2/test_cpu_offload_optimizer.py
tests/engine/test_config.py
```

结果是 162 个通过，5 个失败。5 个失败都在 `test_cpu_offload_optimizer.py`，报错为
`pin_memory=True requires a CUDA or other accelerator backend`，属于环境问题：父 commit
`cccd6de` 在同一文件失败 8 个，原因相同，所以不是回归。

**GPU/NPU 上的真实路径本机跑不了，没有验证。** 下面关于 pinned 内存和显存的数字是按代码
逻辑推算的，没有在真机上测过。

---

## 1.【高】resume 时 pinned sink 按最大候选分配，且校准后一直占着

### 现象

`adamw.py:386-393`：

```python
if zero_moments:
    stats["output_mode"] = "real_zero_moments"
else:
    sink_bytes = max(plan.capacity_bytes for plan in candidates)
    cpu_sink = torch.empty(
        sink_bytes, dtype=torch.uint8, pin_memory=True
    )
```

moments 非零时（从 checkpoint 恢复就是这种情况），sink 的大小是所有候选里最大的
`capacity_bytes`，也就是单槽的上限 ≈ `0.95 × 各 rank 最小空闲显存`。这个值只和显存有关，
和模型状态大小无关。

用 `_workspace_candidates` 推算两个典型配置（复现脚本见附录）：

| 场景 | 候选数 / trial 数 | 最大 capacity（= sink 大小） |
|---|---|---|
| LoRA（最大分片 16 KiB，moments 共约 64 MiB，60 GiB 空闲） | 45 / 180 | 57 GiB |
| 7B 全参 8 卡（最大分片约 155 MiB，40 GiB 空闲） | 17 / 68 | 38 GiB |

### 为什么实际情况更糟

1. **按 2 的幂取整**：PyTorch 的 `CachingHostAllocator` 会把 pinned 分配向上取整到 2 的幂
   （torch 2.10 的 `ATen/core/CachingHostAllocator.h:251`，
   `roundSize = c10::llvm::PowerOf2Ceil(size)`）。所以上面两种情况实际都是
   **64 GiB/rank**，一台 8 卡机器就是 512 GiB pinned 内存。
2. **释放后不还给系统**：`cpu_sink = None` 之后，这块内存回到 host 缓存的空闲链表里，
   只有 `torch._C._host_emptyCache()` 才会真正释放。`runtime.empty_cache()` 只调用
   `torch.cuda.empty_cache()` / `npu.empty_cache()`，只清显存；`src/` 里也没有任何地方
   清 host 缓存。空闲链表按大小档位复用，之后不会再有 64 GiB 这一档的 pinned 请求，
   所以这块内存实际上会一直占到训练结束。
3. **每次 resume 都会触发**：调好的方案不会存进 checkpoint，新建的优化器在第一步就会重新校准
   （测试 `test_first_step_calibrates_once_and_checkpoint_resume_updates_once`，
   `tests/engine/backends/fsdp2/test_adamw_workspace.py:982` 覆盖了这个流程）。
   而 resume 之后 moments 一定非零，必然走 sink 分支。

### 影响

host 内存紧张的机器上，resume 会在校准的 snapshot 阶段直接失败（这个失败会经 all_reduce
传到所有 rank，整个作业一起退出）。即使分配成功，也会长期多占几十 GB 的 pinned 内存，
挤占 CPU moments 和数据加载所需的内存。

### 建议

- 首选：按第 2 条截断扫描上限，sink 自然被限制在约 2 倍 moments 大小以内。
- 补充：校准结束后显式释放 host 缓存。但这会把其他已缓存的 pinned 块一起释放，
  需要评估对 CPU moments 分配之外其他 pinned 用户的影响。

## 2.【中】扫描范围不按 moment 总量截断

### 现象

`adamw.py:265-285` 的 `_workspace_candidates` 从 M 开始，每次翻倍，一直加到
`budget // slots`。README 第 189 行也明确写了 "moment size does not cap the sweep"。

一旦单个 slot 能装下这个 rank 的全部 moments，`iter_chunks` 就只会产生一个 chunk，
再大的 slot 在传输量、kernel 数和计算量上都完全相同，只是多占显存。按第 1 条的两个场景：

- LoRA：45 个候选中 21 个属于这种情况
- 7B 全参：17 个候选中 7 个属于这种情况

这些 trial 每次仍要跑一遍完整的 step，再加上参数恢复（从 pageable 快照做 H2D）和
moment 清零，还会把显存一路分配到 95%。

### 建议

在 `_autotune_workspace` 里多做一次 MAX 归约，求出"装下本 rank 全部 moments 所需的 slot 大小"，
用它截断每种槽数的 endpoint。示意（未在真机上测试）：

```python
# 和 iter_chunks 的对齐规则保持一致：每段 16 字节对齐，两半各放一份 moment
def _single_chunk_slot_bytes(bound):
    half = 0
    for p in bound:
        if p.numel:
            elem = max(p.exp_avg.element_size(), p.exp_avg_sq.element_size())
            half = DeviceWorkspace.align(half) + p.numel * elem
    half = DeviceWorkspace.align(half)
    return 2 * half  # 一定是 32 的倍数

# _autotune_workspace 中，与 shard 一起归约
full_slot = torch.tensor(_single_chunk_slot_bytes(bound), dtype=torch.int64, device=runtime.device)
self._reduce_workspace_value(full_slot, dist.ReduceOp.MAX)

# _workspace_candidates 中
endpoint = min(budget // slots, full_slot) // alignment * alignment
```

`full_slot ≥ 2M ≥ start`，所以截断后不会出现 `endpoint < start` 的问题。修完之后，sink 上限变成
`2 × full_slot`（双槽），和模型状态大小挂钩，第 1 条随之解决。

另外，当 `slot ≥ full_slot` 时只有一个 chunk，双槽不会产生任何 overlap，这时的双槽候选也可以跳过。

## 3.【中】默认行为改变，方案不再适用时没有自动回退

### 默认值变化

`config.py:71` 把 `optimizer_memory_fraction` 的默认值从 `0.8` 改成 `None`，
`scripts/runs/config_example.yaml` 里的 `0.8` 也被注释掉了。所有没显式写这个字段的现有配置
都会切换到自动校准，每次启动和每次 resume 的第一步都要额外跑几十到上百次 trial。
这一点应该写进 changelog 或者 PR 描述，让用户知道首步耗时会明显变长。

### 不再适用时直接报错

`adamw.py:249-253`：真实 step 时如果调好的方案超过当前预算，会报
`selected AdamW workspace ... no longer fits ...; recalibrate on all ranks`。
但 `src/` 里**没有任何地方调用 `autotune_workspace()`**，引擎不会自动重新校准，
实际效果就是训练直接退出。旧逻辑每一步都按 fraction 重新计算 workspace 大小，是自适应的。

触发概率不高：真实 step 的预算是 `0.95 × (free + cached)`，只要 step 时已分配的显存没有超过
校准时已占用（reserved）的显存，它就不小于校准时的预算 `0.95 × free`；而且选中的方案通常是
"3% 以内最省显存"的那个，不会顶到上限。但非 PyTorch 显存增长（例如后续新建通信组、
RL 场景里推理引擎残留的显存）仍可能触发，而且一旦触发就没有任何恢复手段。

这个错误已经在 `_reserve_workspace` 里经过 all_reduce 统一了，各 rank 可以一起走同一条
回退路径，建议二选一：

- 从已经测过的 `measurements` 里挑"当前能放下的最快一个"（需要把测量结果保存下来）；
- 或者在所有 rank 上自动重新校准一次。

### 校准时为空的 rank

`adamw.py:245-248`、`360-361`：校准时某个 rank 没有非空的本地分片，它的候选全部被替换成
`(1, 0)`，保存下来的方案也是 `(1, 0)`。以后这个 rank 一旦有了非空参数，就会报
`active rank has no calibrated AdamW workspace`。测试
`test_previously_empty_rank_requires_explicit_calibration` 说明这是有意为之。

不过候选列表各 rank 完全相同，只有空 rank 被替换成了 0，因此可以在空 rank 上另外保存全局选中的
那个方案，这样就不需要这个限制。在 FSDP2 下这种情况很少见（需要该 rank 的所有本地分片都为空），
优先级低。

## 4.【低】其他

- **计时噪声**：每个候选只有 1 次预热加 3 次测量，取中位数，容差 3%。对 LoRA 这种很快的 step，
  噪声可能远超 3%，选择结果接近随机。不过平局时会选显存更小的方案，影响有限。
  可以考虑在 step 很短时增加采样次数。
- **起始 slot 大小**：起点 M 是"最大参数分片的字节数"，但一个 slot 要分成两半，分别放 exp_avg 和
  exp_avg_sq（moments 和参数同 dtype），所以最小的候选一定会把最大参数切成两块。
  请确认是有意这样，还是本意是从 2M 起步（正好能完整装下最大参数）。
- **README 粒度**：新增的英文和中文段落写了很多内部实现细节，比如 zero-restore 的具体机制、
  64 MiB 余量、各项日志字段、version counter；英文段落的换行也不规整（有的行三百多字符，
  有的只有几十）。建议用户文档只保留：默认行为、显式 fraction 的含义、`autotune_workspace()`
  的用法、失败后怎么处理、额外需要多少 host 内存。其余内容移到 docstring。

---

## 附录：候选数估算脚本

```python
# PYTHONPATH=<repo>/src python estimate_candidates.py
from torchturbo.engine.backends.fsdp2.optimizers.adamw import AdamWSwapMixin as M

GiB = 1 << 30
cases = [
    ("LoRA", 16 << 10, int(0.95 * 60 * GiB), 64 << 20),
    ("7B full, 8 ranks", 155 << 20, int(0.95 * 40 * GiB), int(3.5 * GiB)),
]
for name, shard, budget, total_moments in cases:
    plans = M._workspace_candidates(shard, budget // 32 * 32, True)
    redundant = sum(1 for p in plans if p.slot_bytes // 2 >= total_moments // 2)
    print(
        name,
        "candidates=", len(plans),
        "trials=", 4 * len(plans),
        "max_capacity=%.1f GiB" % (max(p.capacity_bytes for p in plans) / GiB),
        "redundant=", redundant,
    )
```

输出：

```
LoRA candidates= 45 trials= 180 max_capacity=57.0 GiB redundant= 21
7B full, 8 ranks candidates= 17 trials= 68 max_capacity=38.0 GiB redundant= 7
```

---

## 第二轮复核

- 被评审：`origin/dev-chunk-optimizer` 的 `54eeedb`（Codex 根据本评审修改，同样基于 `cccd6de`）
- 相对 a09e1a9 改了 6 个文件，+30 / -13
- 复核日期：2026-11-26

### 改了什么

只处理了第 1 条中"sink 太大"这一半：

- **sink 大小**：从"最大候选的 capacity"（≈ 95% 空闲显存）改成 `min(最大 capacity, 2H)`，
  其中 `H = Σ align16(每个活跃参数的 moment 字节数)`（`adamw_workspace.py` 新增的
  `calibration_sink_bytes`）。
- **sink 布局**：不再照搬设备 slot 的布局，改为前半放所有槽的 exp_avg，后半放所有槽的
  exp_avg_sq（`_stage_views` 中的 `sink_offset = base // 2 + span.moment_offset`）。
- `run_workspace` 的 sink 大小校验、README 中英文的 host 内存描述，以及两个测试也相应更新。

### 正确性：没问题

- **为什么不越界**：sink 取 2H 时，最可能越界的是双槽方案中槽 1 的写入。`iter_chunks`
  按顺序填满 chunk，第 k 个 chunk 的起点在不分块的连续布局里正好是 `k × half_slot`，
  所以槽 1 的写入终点 ≤ H，不会越界；两个槽同时在途的写入区间也不重叠。
- **随机测试**：2948 组随机配置（参数大小、dtype 混合、单/双槽、sink 取 capacity 或取 2H）
  全部通过：不越界，exp_avg 不越过中线，相邻两个在途 chunk 的写入区间不重叠。
- **单测**：164 个通过（新增参数化后比 a09e1a9 多 2 个）；仍有 5 个失败，还是本机不能
  pin memory 的老问题。新测试用的 slot 大小 64 / 256 / 1024 正好覆盖三种情况：
  sink 取 capacity、sink 取 2H 且双槽多 chunk、单 chunk。

### 效果

| 场景 | a09e1a9 的 sink | 54eeedb 的 sink |
|---|---|---|
| LoRA | 57 GiB，实际占 64 GiB pinned | 约 64 MiB |
| 7B 全参 8 卡 | 38 GiB，实际占 64 GiB pinned | 约 3.5 GiB，实际占 4 GiB |

### 仍存在的问题

1. **第 1 条的另一半**：pinned 块释放后仍留在 host 缓存，会一直占到训练结束。现在体量和
   moments 本身同一量级（7B 8 卡是每卡 4 GiB，整机 32 GiB），问题小了很多，但仍值得释放。
2. **第 2 条完全没动**：扫描仍然一路到 95% 空闲显存。LoRA 的 45 个候选里仍有 21 个是冗余的，
   trial 仍会把显存分配到 57 GiB。README 里也还写着 "moment size does not cap the sweep"。
3. **第 3、4 条没动**：默认值改为自动校准、方案放不下时没有回退、空 rank 的限制、计时噪声、
   README 粒度。

### 代码细节

- **校验条件冗余**：`run_workspace` 里的
  `numel < plan.capacity_bytes and numel < calibration_sink_bytes(bound, plan.capacity_bytes)`
  中，后者不大于前者，整个条件等价于只判断后半句。
- **缺少说明**：docstring 里的 "Its two halves omit unused device capacity." 没说清新布局；
  `base // 2` 以及"槽 1 不会越过 H"这个不显然的性质都应该加注释，否则以后改分块逻辑时
  很容易被破坏。
- **风格**：`adamw.py:390` 一行有 111 列，`calibration_sink_bytes` 的续行缩进也不规整。
  仓库没配 formatter，只是风格问题。
- **README 措辞**：英文 "no larger than the smaller of …" 不准确，实际取的就是两者的较小值。

---

## 建议修复方案

我在 `54eeedb` 上实现了一版原型，补丁见同目录的
[`a09e1a9-adamw-workspace-fixes.patch`](a09e1a9-adamw-workspace-fixes.patch)
（包含修复 A–G，10 个文件，+659 / -74），在 `dev-chunk-optimizer` 上可以直接 `git apply`：

```bash
git fetch origin
git checkout dev-chunk-optimizer
git show origin/dev-workspace-opus:docs/reviews/a09e1a9-adamw-workspace-fixes.patch | git apply
```

| 修复 | 对应问题 | 涉及文件 |
|---|---|---|
| A. 扫描在"单 chunk 槽容量"处截断 | 第 1、2 条 | `adamw_workspace.py`、`adamw.py` |
| B. 校准用过 sink 后释放 pinned host 缓存 | 第 1 条剩余部分 | `runtime/base.py`、`runtime/cuda.py`、`adamw.py` |
| C. 方案放不下时，所有 rank 一起回退到已测候选 | 第 3 条 | `adamw.py` |
| D. 校准时为空的 rank 也保存全局方案 | 第 3 条 | `adamw.py` |
| E. 54eeedb 的代码细节和 README | 第二轮"代码细节" | `adamw_workspace.py`、README |
| F. 校准或分配 OOM 时缩小范围重试 | 第三轮讨论 | `adamw.py`、README |
| G. 预算系数从 0.95 改为 0.9 | 第三轮讨论 | `adamw.py`、`config.py`、`config_example.yaml`、README、测试 |

**验证范围**：本机 CPU 版 torch 2.10 的 venv。`test_adamw_pipeline.py`、
`test_adamw_workspace.py`、`test_adamw_workspace_distributed.py`（真实 Gloo 双进程）、
`test_cpu_offload_optimizer.py`、`tests/engine/test_config.py`、`tests/runtime` 共 192 个通过
（A–E 后为 180 个，F 新增 12 个，G 不增减用例）；
5 个失败仍是 `test_cpu_offload_optimizer.py` 里 pin memory 的环境问题，和 a09e1a9、54eeedb 相同。
上面的 sink 随机测试在补丁后同样通过。**GPU/NPU 上的真实路径、NPU 的 host 缓存接口和真实计时
都没有验证。**

### 修复 A：扫描在单 chunk 槽容量处截断（第 1、2 条）

**思路**：设 `S` 为"能把本 rank 全部活跃 moments 一次装下的最小 slot"。slot ≥ S 时只产生一个
chunk，传输量、kernel 数和计算量都和 slot = S 时相同，只是多占显存。所以：

- 单槽候选的上限取 `min(budget, S_max)`，`S_max` 是各 rank 的 S 取 MAX；
- 双槽候选的上限取 `S_max - 32`：slot ≥ S_max 时最大的 rank 只有一个 chunk，双槽没有任何
  overlap；
- sink 仍用 Codex 的 `min(最大 capacity, 2H)`。截断后最大候选不超过 2·S_max，sink 自然
  受 moment 总量约束，第 1 条的体量问题从根上解决。

**S 的计算**和 `iter_chunks` 的对齐规则完全一致，正好就是 Codex 的 `2H`，所以抽成一个函数，
`calibration_sink_bytes` 也改用它：

```python
def single_chunk_slot_bytes(bound: Sequence[BoundParameter]) -> int:
    """Return the smallest slot that holds every active moment pair in one chunk."""
    half = 0
    for param in bound:
        element_bytes = max(param.exp_avg.element_size(), param.exp_avg_sq.element_size())
        half += DeviceWorkspace.align(param.numel * element_bytes)
    return 2 * half


def calibration_sink_bytes(bound: Sequence[BoundParameter], capacity: int) -> int:
    return min(capacity, single_chunk_slot_bytes(bound))
```

**不增加 collective**：S 和原来的 `shard` 放进同一个 2 元素张量，一次 MAX 归约：

```python
shard = torch.zeros(2, dtype=torch.int64, device=runtime.device)
...
shard[0] = max((param.local_param.nbytes for param in bound), default=0)
shard[1] = single_chunk_slot_bytes(bound)
...
self._reduce_workspace_value(shard, dist.ReduceOp.MAX)
max_shard, full_slot = shard.tolist()
...
shared_candidates = self._workspace_candidates(max_shard, budget, bool(overlap), full_slot)
```

`_workspace_candidates` 增加一个可选参数 `full_slot`（默认 `None`，保持旧行为）：

```python
for slots in (1, 2) if overlap else (1,):
    endpoint = budget // slots // alignment * alignment
    if full_slot is not None:
        limit = max(full_slot, start) if slots == 1 else full_slot - alignment
        endpoint = min(endpoint, limit)
    if endpoint < start:
        continue
```

`full_slot ≥ 2·align16(M) ≥ align32(M) = start`，所以单槽一定至少有一个候选，
`max(full_slot, start)` 只是防御。

**效果**（附录脚本加上 `full_slot` 参数后的结果）：

| 场景 | 修复前候选 / trial | 修复前最大显存 | 修复后候选 / trial | 修复后最大显存 | 修复后 sink |
|---|---|---|---|---|---|
| LoRA（moments 共约 64 MiB） | 45 / 180 | 57 GiB | 26 / 104 | 128 MiB | ≤ 64 MiB |
| 7B 全参 8 卡（moments 每卡约 3.5 GiB） | 17 / 68 | 38 GiB | 12 / 48 | 7 GiB | ≤ 3.5 GiB |

**测试改动**：

- 新增 `test_candidates_stop_at_one_chunk_and_need_two_chunks_for_overlap`：单槽停在 S，
  双槽停在 S 之下；单个参数时双槽候选全部跳过。
- 新增 `test_single_chunk_slot_is_the_smallest_one_chunk_slot`：混合 dtype 下，slot = S 时
  `iter_chunks` 恰好产生 1 个 chunk，slot = S - 32 时产生 2 个。
- `test_calibration_uses_slowest_rank_time` 的期望候选从 32…2048 变为 32 / 64 / 128。
- 分布式用例 `test_workspace_calibration_with_different_rank_demands[empty-peer]` 中，
  rank 0 的最大候选从 640（预算上限）变为 512（rank 0 的 S），并断言两个 rank 保存同一方案。

### 修复 B：校准后释放 pinned host 缓存（第 1 条剩余部分）

`runtime.empty_cache()` 只清显存。`DeviceRuntime` 新增一个默认什么都不做的钩子，
CUDA 实现调用 PyTorch 的 host 缓存释放接口：

```python
# runtime/base.py
def empty_host_cache(self) -> None:
    """Release cached pinned host blocks that are no longer in use."""

# runtime/cuda.py
def empty_host_cache(self) -> None:
    # torch.cuda.empty_cache() leaves the pinned host allocator untouched.
    accelerator = getattr(torch, "accelerator", None)
    release = getattr(accelerator, "empty_host_cache", None) or getattr(
        torch._C, "_host_emptyCache", None
    )
    if self.available() and release is not None:
        release()
```

`_autotune_workspace` 的 `finally` 中，只在确实分配过 sink 时调用：

```python
saved_params.clear()
if cpu_sink is not None:
    # The caching host allocator would otherwise keep the pinned
    # sink until exit. Every trial has synchronized its copies.
    cpu_sink = None
    runtime.empty_host_cache()
```

- **安全性**：host 缓存只释放空闲链表里、且记录的 stream 事件都已完成的块。正在使用的 CPU
  moments 不受影响；每次 trial 结束都做过 `runtime.synchronize()`。
- **代价**：其他已缓存的空闲 pinned 块也会被一并释放，下次分配需要重新 pin。
  校准只发生一次，可以接受。
- **接口**：`torch._C._host_emptyCache()` 是私有接口（2.5+，仅 CUDA）；
  `torch.accelerator.empty_host_cache()` 是跨设备的公开接口（2.12+）。
- **NPU 待确认**：NPU 走基类的空实现。需要确认 torch_npu 是否提供等价接口，或者 2.12+ 的
  `torch.accelerator.empty_host_cache()` 是否覆盖 NPU。确认后在 `runtime/npu.py` 里实现即可。
- 新增测试 `test_nonzero_calibration_releases_pinned_host_cache_once`：零态校准不释放，
  非零态校准只释放一次，之后的正常 step 不释放。

### 修复 C：方案放不下时，所有 rank 一起回退到已测候选（第 3 条）

**思路**：校准时把测量结果 `(全局方案, 最慢 rank 的中位耗时, 全部 rank 的显存总量)` 保存下来，
这份数据在各 rank 上完全相同。真实 step 中如果某个 rank 放不下调好的方案，所有 rank 用同一组
全局约束从测量结果里重新选，规则和校准时相同（最快 3% 以内选显存最小的）。

**正常路径不增加 collective**：利用 `_reserve_workspace` 已有的状态归约，把原来的"成功 / 失败"
扩成多态状态码，MIN 归约后取最坏的情况（修复 F 又加了"分配 OOM"，最终是四态）：

```python
# 0 其他错误，1 分配 OOM（修复 F），2 需要回退，3 分配成功
if error is None:
    status.fill_(2 if refit else 3)
else:
    status.fill_(1 if out_of_memory else 0)   # out_of_memory 只针对本次分配自己的异常
self._reduce_workspace_value(status, dist.ReduceOp.MIN)
code = status.item()
if code == 2:
    return None            # 有 rank 需要回退；本 rank 已分配的 workspace 直接丢弃
if code < 2:
    raise ...              # 和原来一样，任一 rank 出错则全部报错；全是 OOM 时抛 OutOfMemoryError
```

`_acquire_workspace` 中，放不下不再直接报错，而是标记 `refit`；归约结果为 2 时，所有 rank
一起进入回退。修复 C 和修复 F 共用下面这个循环：

```python
refit = target.slot_bytes < minimum or target.capacity_bytes > maximum
...
shared, cause = self._tuned_workspace_plan, None
while True:
    try:
        workspace = self._reserve_workspace(plan.capacity_bytes, status=status, error=error, refit=refit)
    except torch.OutOfMemoryError as out_of_memory:          # 修复 F
        if shared is None or not self._workspace_measurements:
            raise
        maximum = min(maximum, shared.capacity_bytes - 1) if maximum else 0
        cause = out_of_memory
    else:
        if status.item() != 2:
            break                                            # 所有 rank 都分配成功（或本 rank 无参数）
    # Rare path: every rank reaches it and selects the same shared plan.
    shared = self._refit_workspace_plan(minimum, maximum, cause)
    plan = shared if maximum else WorkspacePlan(1, 0)
    refit, error = False, None
    try:
        self._get_pipeline(plan)
    except Exception as pipeline_error:
        error = pipeline_error.with_traceback(None)
```

`_refit_workspace_plan` 用一次 2 元素 MIN 归约同时得到"各 rank 最小 slot 的最大值"和
"各 rank 显存上限的最小值"，然后在测量结果里选：

```python
bounds = torch.tensor([-minimum, maximum or inactive], dtype=torch.int64, device=...)
self._reduce_workspace_value(bounds, dist.ReduceOp.MIN)
shared_minimum, shared_maximum = -bounds[0].item(), bounds[1].item()
fitting = [
    entry for entry in self._workspace_measurements
    if entry[0].slot_bytes >= shared_minimum and entry[0].capacity_bytes <= shared_maximum
]
if not fitting:
    raise RuntimeError("... no longer fits ... and no measured candidate fits; recalibrate on all ranks")
selected = self._select_measurement(fitting)      # 和校准共用同一个选择规则
self._tuned_workspace_plan = selected[0]          # 粘性降级，后续 step 回到正常路径
return selected[0]                                # 调用方再决定本 rank 是否分配
```

- **一致性**：所有输入都是全局归约值或各 rank 相同的测量结果，所以各 rank 一定选中同一方案，
  或者一起报错。回退发生在 `_advance_steps` 之前，失败时 step 计数和参数都不变。
- **代价**：只有回退那一步多 2 次小 collective 和一次重新分配。
- **取舍：回退是粘性的**：降级后不会自动升回原方案。这样做的好处是之后每一步都走正常路径；
  如果希望显存恢复后升回去，需要保留原方案并每步多判断一次。**请作者决定。**
- **测试**：
  - 新增 `test_tuned_plan_exceeding_live_budget_falls_back_to_measured_plan`：本地放不下时
    选中能放下且最快的测量方案，step 正常完成，下一步直接使用降级后的方案。
  - 新增 `test_fallback_uses_peer_bounds_so_every_rank_selects_one_plan`：模拟另一个 rank 放不下，
    验证本 rank 按对方的上限选方案，collective 顺序为
    "分配状态 → 共享边界 → 回退分配状态 → 更新状态"。
  - 保留 `test_tuned_plan_exceeding_live_budget_is_rejected`：没有任何测量结果时，仍报
    "no longer fits"。

### 修复 D：校准时为空的 rank 也保存全局方案（第 3 条）

空 rank 仍按 `(1, 0)` 参与每次 trial、不分配显存，但测量结果记录全局方案，保存下来的也是
全局选中的方案。返回值和 `_tuned_workspace_bytes` 仍是本 rank 的实际容量（空 rank 为 0）：

```python
candidates = shared_candidates if minimum else (WorkspacePlan(1, 0),) * len(shared_candidates)
for plan, shared_plan in zip(candidates, shared_candidates):
    ...
    measurements.append((shared_plan, elapsed, control.item()))
...
self._tuned_workspace_plan = selected[0]
selected_capacity = selected[0].capacity_bytes if minimum else 0
```

这个 rank 以后有了非空参数时，直接使用全局方案；放不下就走修复 C 的回退，不再要求手动
重新校准。`"active rank has no calibrated AdamW workspace"` 的检查保留，只作为防御。
测试 `test_previously_empty_rank_requires_explicit_calibration` 是手动设置 `(1, 0)` 的，
仍然通过。

### 修复 E：54eeedb 的代码细节和 README

- `run_workspace` 的 sink 校验简化为
  `cpu_sink.numel() % 32 or cpu_sink.numel() < calibration_sink_bytes(bound, plan.capacity_bytes)`。
- `_stage_views` 的 sink 分支加注释，说明布局和"槽 k 从 `k × half_slot` 开始、不越过 S/2"的性质。
- README 中英文：删除 "moment size does not cap the sweep"，改为说明扫描在单 chunk 槽容量处
  停止、双槽停在它之下；补充"空 rank 保存全局方案"；把"不再适用时须显式重新校准"改为
  修复 C 的回退行为。

### 修复 F：校准或分配 OOM 时缩小范围重试

a09e1a9 的设计是"分配或试跑失败时所有 rank 报错，不缩容重试，也不换候选"：任何一个候选 OOM，
整次校准作废，作业退出。重启后显存状态差不多，很可能在同一个候选上再次 OOM。修复 F 改成：

- **校准中**：某个候选在任一 rank 上 OOM（分配 workspace 时，或 trial 执行时），所有 rank 先恢复
  状态，再跳过这个容量**及以上**的所有候选，继续测更小的；最后从测成功的候选里按原规则选。
  - 按容量跳过，不按顺序截断：候选按 slot 大小排序，容量并不单调，例如 `(2, 96)` = 192 字节
    排在 `(1, 128)` = 128 字节前面，前者 OOM 后者仍然要测。
  - 最小的候选也 OOM 时报错：说明最大的参数分片都放不下，无法再缩小。
- **真实 step 中**：分配 workspace 时 OOM，所有 rank 在任何值改变之前退到容量更小的已测方案，
  可能连退多次。没有更小的已测方案时报错（`... ran out of memory ... no measured candidate fits`，
  异常的 cause 是原始 OOM）。
- **不变**：非 OOM 错误、任何恢复失败、真实更新做到一半的失败，仍然在所有 rank 上报错；
  后两种仍会打上永久失败标记，必须重新加载 checkpoint。

#### 怎么保证状态是对的

**① 只在两个时刻接受 OOM 重试：状态要么没动过，要么已经全部恢复。**

| OOM 发生在 | 此时的状态 |
|---|---|
| 给候选分配 workspace | 该候选还没跑任何 trial；上一个候选的每次 trial 都已全局确认恢复完成 |
| trial 的 prepare 阶段 | 只创建了 step 计数的副本（`torch.stack(...).add_(1)`），没改任何状态 |
| trial 的 execute 阶段 | 异常不会马上冒出来：`_benchmark_workspace` 的 `finally` 先恢复，再做一次全局恢复检查；任一 rank 恢复失败就改抛 `_WorkspaceRestoreError` |

所以校准循环里**只要捕获到的是 `torch.OutOfMemoryError`，就说明所有 rank 都已恢复成功**。循环只捕获
这一种异常；`_WorkspaceRestoreError` 和其他错误照旧向上抛。

**② 恢复覆盖了 trial 能改动的全部状态。**

| 状态 | trial 会不会改 | 怎么恢复 |
|---|---|---|
| 设备上的参数 | 会：fused kernel 原地更新，失败时可能只更新了一部分 chunk | 校准开始时拍一份 CPU 快照；每次 trial 后（不论成败）把所有活跃参数整体拷回 |
| CPU moments，全零（首次训练） | 会：trial 直接写真实地址，失败时可能只写了一部分 | 本 rank 的 trial 跑完了（包括"自己成功、别的 rank 失败"）：用设备上的零 slot 经 D2H 清零。本 rank 自己失败：先同步整个设备，等所有在途 D2H 落地，再在 CPU 上清零；同步失败就不清零，按恢复失败处理 |
| CPU moments，非零（resume） | 不会：trial 写到独立的 pinned 输出区 | 不需要 |
| step 计数 | 不会：trial 用的是副本 | 不需要 |
| 梯度 | 不会：不传 `grad_scale` 时 fused kernel 不改写梯度 | 不需要 |
| workspace、stream、event | 内容作废 | 下一个候选前释放 workspace；stream 已排空，event 每次使用前都会重新 record |

**③ 所有 rank 做同一个决定。**

- "是不是 OOM"和成败放在同一次 MIN 归约里：只有所有失败的 rank 都是 OOM 才进入重试，只要有一个
  rank 是别的错误就全部报错。分配阶段用上面的四态状态码；trial 阶段沿用原有的
  `[成功, 是否 OOM, 是否已恢复]` 三元组。分配阶段的"OOM"只认本次分配自己抛出的异常，
  调用方传进来的预算错误等不算。
- 跳过的门槛用全局方案的容量，各 rank 相同。所以各 rank 剩下的候选、之后 collective 的次数和顺序
  完全一致。
- 异常在所有 rank 的同一个 collective 之后同时抛出，之后的计时归约所有 rank 一起跳过，不会出现
  某个 rank 卡在 collective 上的情况。

**④ 设备真出问题时不会静默继续。** 恢复阶段最后有一次整设备同步。如果 OOM 让设备进入不可用的
状态，这次同步会失败，按恢复失败处理：打上永久失败标记，必须重新加载 checkpoint。

**真实 step 为什么只重试分配 OOM**：分配发生在 step 计数加一之前，什么都还没改。更新做到一半的
OOM 已经改了部分参数和 moments，而真实 step 没有快照（每步拍快照要多拷一整份参数），所以仍然
不能重试。

**仍然不保证的**：

- 参数的 version counter 会增加（a09e1a9 就是这样），校准后不能复用保留的 autograd 图。
- "该容量及以上都放不下"是保守推断：碎片或其他进程的显存波动可能让更大的候选其实放得下，
  被跳过的候选不会再测。
- OOM 的判断靠异常类型，或消息里含 "out of memory"。NPU 上如果有不含这个字样的显存错误，会按
  普通错误报错退出，不会误重试，这是安全的方向。
- 只在本机 CPU + Gloo 上验证过。真实 GPU/NPU 上 OOM 之后设备能否继续使用（尤其是 NPU）没有验证；
  如果不能，由第 ④ 点兜底。

#### 实现

校准循环只捕获 `torch.OutOfMemoryError`：

```python
ceiling, out_of_memory = None, None
for plan, shared_plan in zip(candidates, shared_candidates):
    # Candidates are ordered by slot size, not capacity.
    if ceiling is not None and shared_plan.capacity_bytes >= ceiling:
        continue
    self.release_workspace()
    try:
        self._reserve_workspace(plan.capacity_bytes, status=allocation_status)
        ...  # 4 trials, unchanged
    except torch.OutOfMemoryError as error:
        # Every rank raises at the same collective, and only when every
        # failing rank ran out of memory. Allocation precedes the trial;
        # a trial raises it only after every rank restored its state.
        ceiling, out_of_memory = shared_plan.capacity_bytes, error
        continue
    ...  # record the measurement, unchanged
if not measurements:
    raise torch.OutOfMemoryError(
        f"AdamW workspace calibration ran out of memory at the smallest candidate ({ceiling} bytes): {out_of_memory}"
    ) from out_of_memory
```

真实 step 的重试和修复 C 共用 `_acquire_workspace` 里的循环（代码见修复 C）。OOM 时所有 rank 把
显存上限压到 `失败的容量 - 1`，再走同一套"从已测结果中选"的逻辑。每次 OOM 都会严格降低上限，
已测方案又是有限的，所以循环一定会结束。

#### 测试

新增 12 个用例：

| 用例 | 验证什么 |
|---|---|
| `test_calibration_oom_skips_that_capacity_and_larger_but_keeps_smaller` | `(2, 96)` 分配 OOM 后跳过 ≥192 字节的候选，但排在它后面的 `(1, 128)` 仍然测并被选中 |
| `test_trial_oom_after_partial_update_restores_state_for_the_next_step[zero/nonzero-moments]` | 第一个 chunk 已更新参数、写过 moments 后第二个 chunk OOM：状态与校准前完全一致；之后真实 step 的结果与原生 AdamW **逐位相同** |
| `test_allocation_raises_oom_only_when_every_failure_is_oom[peer-error/local-oom/peer-oom]` | 本 rank OOM、peer 其他错误：不是 OOM，不重试；本 rank 或 peer 单独 OOM：所有 rank 都抛 OOM |
| `test_trial_oom_with_peer_non_oom_failure_aborts_calibration` | trial 中本 rank OOM，但 peer 同时有别的错误：整体报错，不重试，状态不变 |
| `test_trial_oom_with_failed_restore_is_sticky` | OOM 之后恢复失败：打上永久失败标记，之后 step 和校准都拒绝执行 |
| `test_step_allocation_oom_retries_smaller_measured_plans_before_any_update` | 真实 step 连续 OOM 两次（256 → 128 → 64）后成功，结果与原生 AdamW 逐位相同 |
| `test_step_allocation_oom_without_smaller_measured_plan_fails_before_any_update` | 没有更小的已测方案：报错，cause 是 OOM，step 计数和参数不变，不打永久失败标记 |
| `test_trial_oom_on_one_rank_shrinks_calibration_on_every_rank[...]`（Gloo 双进程，2 个用例） | 只有 rank 1 在 trial 中途 OOM，rank 0 跑完了整个 trial 并写入真实 moments：两个 rank 都恢复、选同一方案，之后 step 与原生 AdamW 逐位相同。两个参数化分别覆盖"失败的 rank 是零态（CPU 清零）"和"失败的 rank 是非零态（输出区）" |

已有的三个 OOM 用例不用改，仍然通过：`test_trial_oom_restores_values_and_aborts_calibration`
（最小候选就 OOM，仍报错）、`test_workspace_oom_aborts_all_ranks_without_retry`
（`_reserve_workspace` 本身不重试，重试在调用方）、`test_pipeline_allocation_oom_does_not_switch_to_serial`
（没有测量结果时仍抛原始 OOM）。

为了确认这些测试真的能抓到状态错误，我做了三个变异实验，每次故意弄坏一处，跑 OOM 相关用例：

| 变异 | 结果 |
|---|---|
| 失败的 trial 之后不把 CPU moments 清零 | 2 个用例失败（两个零态用例） |
| 失败的 trial 之后不从快照恢复参数 | 7 个用例失败 |
| 把 peer 的非 OOM 分配错误也当成 OOM | 1 个用例失败（`peer-error`） |

### 修复 G：预算系数从 0.95 改为 0.9

`AdamWSwapMixin._AUTO_WORKSPACE_FRACTION` 从 `0.95` 改为 `0.9`。它同时用于两处：

- 校准预算：各活跃 rank 的 `0.9 × 驱动报告的空闲显存` 取最小值，不算 allocator 缓存；
- 真实 step 检查方案是否放得下：`0.9 × (空闲显存 + allocator 缓存)`。

两处用同一个系数，所以校准选出的方案在真实 step 中的判断口径不变。

**影响范围**：只有每卡 moments 超过预算（单 chunk 槽容量 S 大于预算）时，最大候选才会变小。
修复 A 的两个例子上限由 S 决定，候选完全不变：

| 场景（空闲显存） | 0.95 时的预算 | 0.9 时的预算 | 候选数 | 最大候选 |
|---|---|---|---|---|
| LoRA（60 GiB） | 57 GiB | 54 GiB | 26，不变 | 128 MiB，不变 |
| 7B 全参 8 卡（40 GiB） | 38 GiB | 36 GiB | 12，不变 | 7 GiB，不变 |
| 每卡 moments 70 GiB（40 GiB） | 38 GiB | 36 GiB | 13 | 38 GiB → 36 GiB |

多留出的 5% 显存给 NCCL/HCCL 首次通信时才分配的缓冲区、新建 stream 的开销、kernel 的临时显存
和同卡上的其他进程，降低最大那个候选 OOM 的概率；即使 OOM，也会按修复 F 缩小范围重试。
代价是 moments 超过预算时，最大的 slot 小 5%，chunk 数会略多一些。

**改动**：常量本身；`config.py` 的 docstring 和 `config_example.yaml` 的注释从 "up to 95%" 改为
"up to 90%"；README 中英文的预算公式；`test_omitted_fraction_probes_to_95_percent` 改名为
`..._90_percent`，期望值从 960 改为 896（`int(1024 × 0.9) = 921`，向下对齐到 32 字节）。
显式 `optimizer_memory_fraction` 的行为不受影响。54eeedb 的 commit message 里写的是
"up to 95% of free memory"，合入时 PR 描述也要同步改。

### 需要作者决定、补丁里没有改的事项

1. **默认值**：`optimizer_memory_fraction` 默认从 `0.8` 改为 `None`（自动校准）。
   修复 A 之后，trial 数和显存峰值都明显下降。我的建议是保留自动校准作为默认，但在 PR 描述或
   changelog 里写明：首步（以及每次 resume 后的首步）会多跑一轮校准；不希望校准时可显式设置
   `optimizer_memory_fraction: 0.8` 恢复旧行为。
2. **计时噪声**：每个候选 1 次预热加 3 次测量，容差 3%。LoRA 这类很快的 step，噪声可能超过 3%。
   建议改为按时长采样：至少 3 次，且累计时长达到某个下限（例如 50 ms）为止。这会改变各 rank 的
   trial 次数，需要先归约一个各 rank 相同的采样次数，所以没有放进补丁。
3. **起始 slot**：起点 M 是最大参数分片的字节数，但一个 slot 要分两半放 exp_avg 和 exp_avg_sq，
   所以最小候选一定会把最大参数切成两块。请确认是有意这样（多测一档更细的切分），还是本意是从
   2M 起步。
4. **README 粒度**：仍建议用户文档只保留默认行为、显式 fraction 的含义、`autotune_workspace()`
   的用法、失败后怎么处理和额外的 host 内存，实现细节移到 docstring。补丁只改了与修复相关的句子。
5. **回退是否粘性**：见修复 C。
6. **OOM 重试推翻了原设计**：a09e1a9 和 README 明确写了"不缩容重试，也不换候选"。修复 F 按讨论结果
   改成缩小范围重试，状态正确性的论证和测试见修复 F，合入前需要作者同意。

---

## 第四轮复核

- 被评审：`origin/dev-chunk-optimizer` 的 `c6fd417`，范围是 `cccd6de..c6fd417` 的三个提交
- 复核日期：2026-11-27
- 本节行号以 `c6fd417` 为准

### 分支现状

| 提交 | 内容 |
|---|---|
| `54eeedb` | 第二轮复核的版本 |
| `77eeeb4` | 修复 A–G 原样合入：在 `54eeedb` 上应用本目录补丁得到的 tree 与它相同（`1264b2e`） |
| `c6fd417` | 补丁之外的新改动，3 个文件，+148 / -11 |

补丁已经合入，不需要也无法再应用到 `c6fd417`。上文"需要作者决定"的事项里，第 6 项（OOM 重试）
随 `77eeeb4` 合入；第 1、2、3、5 项对应的代码与补丁一致；第 4 项（README 粒度）这一轮没有复查。

### 结论

`c6fd417` 本身没有发现问题。整条分支有两处建议在合入主干前修掉：第 5 条和第 6 条。
第 6 条是本评审的补丁引入的。

| # | 严重程度 | 问题 | 位置 | 确认方式 |
|---|---|---|---|---|
| 5 | 中 | LlamaFactory 路径拿到的是 `0.8`，不会自动校准 | `fsdp2/config.py:85` | 用真实配置代码复现 |
| 6 | 中 | 试跑 OOM 之后，pinned sink 在释放 host 缓存时仍被引用 | `adamw.py:539-541`、`587-591` | CPU 模拟 runtime 上用弱引用确认 |
| 7 | 中 | NPU 没有实现 `empty_host_cache` | `runtime/npu.py` | 读代码；torch_npu 的行为未验证 |
| 8 | 低 | 显式 fraction 没有 slot 下限，对应的报错有误导 | `adamw.py:137`、`148-156`、`226-242` | 读代码，对比 `cccd6de` |
| 9 | 低 | 代码清理 6 处 | 见下文 | 读代码 |

### `c6fd417`：没有发现问题

这个提交做了两件事。

- **只重试经过全体确认的 OOM。** 新增 `_CoordinatedWorkspaceOOM`（`torch.OutOfMemoryError` 的子类），
  只在状态归约之后、所有失败的 rank 都是 OOM 时抛出（`_reserve_workspace`、
  `_check_benchmark_phase`）。校准循环和 `_acquire_workspace` 改为只捕获它。归约或同步过程中
  冒出来的 OOM 没有经过协调，其他 rank 并不知道，现在直接向上抛。修复 F 捕获的是
  `torch.OutOfMemoryError`，范围过宽，这个改动是对的。
- **计时的写入和读取也先对齐。** 新增 `_record_trial_time`：本地写入 `timing` 并同步，归约一次状态；
  对耗时做 MAX 归约；非预热的试跑读回耗时后再归约一次状态。计时发生在试跑的状态恢复之后，
  所以这里按 OOM 重试时状态也是对的。

每次试跑的 collective 从 4 次变成预热 5 次、其余 6 次。`warmup` 只取决于试跑序号，各 rank 次数相同。
每次试跑另外多两次整设备同步，都不计入被测耗时。

### 5.【中】LlamaFactory 路径不会自动校准

`CPUOffloadConfig.__post_init__` 在 `enabled` 为假时仍写入旧默认值（`fsdp2/config.py:83-86`）：

```python
if not self.enabled:
    self.mode = CPUOffloadMode.FULL
    self.optimizer_memory_fraction = 0.8
    return
```

LlamaFactory 适配器的 `resolve_cpu_offload`（`adapters/llamafactory_v0/utils.py:300-302`）在
`--fsdp` 没有 `offload` 时构造 `CPUOffloadConfig(enabled=False)`。`build_from_args` 把它转成 dict，
作为最底下一层配置（`engine/config.py:1061-1062`）。配置文件只写 `enabled` 和 `mode` 时，
覆盖不掉这个 `0.8`。

同一份配置文件（`enabled: true`、`mode: optimizer`，不写 fraction）在两条路径上的结果：

| 路径 | `optimizer_memory_fraction` | 行为 |
|---|---|---|
| 直接 `build_from_args` | `None` | 首步自动校准 |
| LlamaFactory，`--fsdp` 无 `offload` | `0.8` | 固定单槽，不校准 |

- **影响**：行为和这条分支之前相同，不会出错。但 README 和 `CPUOffloadConfig` 的 docstring 都写
  "省略时自动校准"，LlamaFactory 用户按文档配置得不到这个行为，也没有任何提示。
- **测试**：没有用例覆盖适配器这条路径。
- **修法方向**：禁用时把 fraction 留成 `None`，不写 `0.8`。`backend.py:142` 和 `muon.py:1222` 只做
  `== 0` 的比较，`None` 不影响它们；其他读这个字段的地方和断言 `0.8` 的测试需要一并检查。
  这个方向没有实现，也没有测试。

复现脚本见 [附录](#附录第四轮的复现脚本)。

### 6.【中】试跑 OOM 之后 pinned sink 没有被释放

这是修复 B 和修复 F 叠加出来的问题，出在本评审的补丁里。

校准循环把捕获的异常留在局部变量里（`adamw.py:539-541`）：

```python
except _CoordinatedWorkspaceOOM as error:
    # Only a completed status reduction can authorize a shared retry.
    ceiling, out_of_memory = shared_plan.capacity_bytes, error
```

异常的 traceback 引用着 `_benchmark_workspace` 的栈帧，栈帧的参数里有 `cpu_sink`。所以 `finally` 里
`cpu_sink = None` 之后 sink 仍然存活，紧接着的 `runtime.empty_host_cache()`（`adamw.py:587-591`）
释放不到它。`_autotune_workspace` 的栈帧和这个异常互相引用，要等循环垃圾回收才断开。那时 sink
回到 host 缓存的空闲链表，之后没有人再清，会一直占到训练结束。也就是第 1 条的"校准后不释放"
在这个场景下又出现了。

- **触发条件**：moments 非零（resume），并且某个候选在试跑中 OOM。实测的是 execute 阶段；
  prepare 阶段的异常同样经过 `_benchmark_workspace` 的栈帧，按同样的道理也会触发，没有实测。
  分配阶段和计时阶段的 OOM 不经过这个栈帧，不受影响。没有 OOM 时行为正常。
- **体量**：sink 不超过单 chunk 槽容量 S。按修复 A 的例子，7B 全参 8 卡是每卡约 3.5 GiB，
  实际占 4 GiB。
- **修法**：只保留不带 traceback 的异常，和这个文件里其他地方的做法一致：

  ```python
  ceiling, out_of_memory = shared_plan.capacity_bytes, error.with_traceback(None)
  ```

  在 `c6fd417` 的副本上改这一行后，下面第二行输出变为 `sink alive at release=False`，
  `test_adamw_workspace.py`、`test_adamw_workspace_distributed.py`、`test_adamw_pipeline.py`
  共 103 个用例通过。建议同时加一个用例：非零态校准中途 OOM 时，调用 `empty_host_cache` 的那一刻
  sink 已经不存在。

脚本（见附录）在 `c6fd417` 上的输出：

```
trial_oom=False: plan=WorkspacePlan(num_slots=1, slot_bytes=448), sink alive at release=False, after return=False, after gc.collect()=False
trial_oom=True: plan=WorkspacePlan(num_slots=1, slot_bytes=160), sink alive at release=True, after return=True, after gc.collect()=False
```

**验证的局限**：脚本用的是测试里的 CPU 模拟 runtime，观察的是 sink 张量对象是否存活。
真实 pinned 分配器上的占用没有测。

### 7.【中】NPU 没有实现 `empty_host_cache`

`DeviceRuntime.empty_host_cache`（`runtime/base.py:84-85`）是非抽象的空实现，`NpuRuntime` 没有覆盖。
NPU 上校准结束后不会释放 pinned sink，`release_host_seconds` 和日志照常输出，看不出没有释放。

这是修复 B 里写的"NPU 待确认"，合入时没有处理。需要先确认两件事：torch_npu 的 pinned 分配
有没有缓存，有没有对应的释放接口。本机没有 NPU，这两点都没有验证。

### 8.【低】显式 fraction 没有 slot 下限，对应的报错有误导

显式设置 `optimizer_memory_fraction` 时，`_fixed_workspace_plan`（`adamw.py:226-242`）直接用各 rank
预算的最小值作为单槽容量。唯一的检查是 `_workspace_bounds` 里的 `minimum > budget`，而 `minimum`
来自 `BoundParameter.minimum_slot_bytes`，对非空参数恒为 32 字节（`adamw_workspace.py:104-105`）。

- `cccd6de` 要求 workspace 装得下最大参数的一对 moments，否则报错，并给出参数名和所需字节数。
- 自动路径仍然要求预算不小于最大分片（`_workspace_candidates` 的 `cannot probe M=...`）。
- 显式路径允许把参数切开是有意的设计，测试 `test_bounds_count_cache_active_demand_and_allow_parameter_splitting`
  和 `test_local_bounds_require_only_one_aligned_moment_pair` 都在断言这一点。副作用是预算再小也会执行：
  空闲显存接近耗尽时，一个 step 会切成极多的小 chunk，表现为极慢而不是报错。
- 预算不足 32 字节时的报错（`adamw.py:148-156`）点名的是第一个活跃参数，写的是"需要 32 字节"，
  容易让人去排查一个无关的参数。

请作者确认显式路径是否需要一个下限，例如和自动路径一样用最大分片。报错信息建议改成描述预算本身，
不点名参数。

### 9.【低】代码清理

- **`adamw.py:535-538`**：`except _WorkspaceRestoreError` 里靠 `_check_workspace_restore()` 恰好抛错来中断，
  下一行的 `_record_trial_time(timing, elapsed, ...)` 写得像是会继续执行。现在不会出错，
  建议改成显式 `raise`，免得以后改动那个方法时 `elapsed` 未赋值或沿用上一个候选的值。
- **`adamw.py:278`**：`target.slot_bytes < minimum` 永远为假。`minimum` 恒为 32，而候选的起点
  不小于 32。同一个常量还在 `_refit_workspace_plan` 里取负后参与跨 rank 的 MIN 归约
  （`adamw.py:317-323`），过滤条件 `slot_bytes >= shared_minimum` 也不会筛掉任何候选。
- **`adamw.py:107`、`570`**：`_tuned_workspace_bytes` 可以由 `_tuned_workspace_plan` 算出，
  `_refit_workspace_plan` 回退时只更新了后者。目前它只用于 `autotune_workspace()` 的返回值和一行日志。
- **`adamw_workspace.py:28-29`、`38-40`**：`DeviceWorkspace.is_available` 和构造函数里的 CPU 提前返回
  在 `src/` 中没有调用方，只剩 `test_cpu_offload_optimizer.py:208` 一个用例在用。
- **`muon.py:1337-1339`**：`fraction is None` 时就地写 `0.8`。默认值现在分散在 docstring 和这一处，
  下一个读这个字段的地方容易漏掉 `None`。
- **`runtime/cuda.py:106-113`**：用两层 `getattr` 探测接口，不符合仓库 `CLAUDE.md` 代码风格第 7 条；
  两个接口都不存在时静默跳过。这段出自本评审的补丁。v2.10.0 的 CUDA 版已经有
  `torch._C._host_emptyCache`（见下一节），可以直接调用，或者按版本号显式选择接口。

评审中还有几条没有列为问题：`_autotune_workspace` 约 200 行、五层嵌套；`_workspace_calibration_stats`
有二十多个键，汇总日志只用到其中 8 个；`empty_host_cache` 清的是进程级缓存（修复 B 已写明这个代价）。
另有一个值得实测的方向：校准的参数快照放在 pageable 内存里，每次试跑后的恢复都是一次同步的 H2D。
换成 pinned 是否明显缩短校准时间，需要在 GPU 上测，这里没有结论。

### 核对后排除的两种说法

记在这里，避免之后重复提出。

- **"零态检查的 `count_nonzero` 换成 `any()` 可以提前返回"**（`adamw.py:494-498`）。
  torch 2.10 CPU 版、单线程、1 GiB 的 float32 张量上实测：`count_nonzero` 约 95 ms，`any()` 为
  264–319 ms，首元素非零时也一样。`any()` 不提前返回，不要换。
- **"torch 2.10 没有 host 缓存释放接口"**。CPU 版确实没有 `torch._C._host_emptyCache`，但 v2.10.0 的
  `torch/csrc/cuda/Module.cpp:2082` 注册了它，CUDA 版可用。`torch.accelerator` 在 2.10 里没有
  `empty_host_cache`，上游主干上有。

### 测试情况

本机 CPU 版 torch 2.10 的 venv，`c6fd417`：

| 文件 | 通过 | 失败 | 跳过 |
|---|---|---|---|
| `tests/engine/backends/fsdp2/test_adamw_pipeline.py` | 17 | 0 | 0 |
| `tests/engine/backends/fsdp2/test_adamw_workspace.py` | 73 | 0 | 0 |
| `tests/engine/backends/fsdp2/test_adamw_workspace_distributed.py` | 13 | 0 | 0 |
| `tests/engine/backends/fsdp2/test_cpu_offload_optimizer.py` | 10 | 5 | 0 |
| `tests/engine/backends/fsdp2/test_adamw_swap_checkpoint.py` | 10 | 3 | 0 |
| `tests/engine/backends/fsdp2/test_cpu_offload_grad_scaling.py` | 0 | 0 | 5 |
| `tests/engine/test_config.py` | 74 | 0 | 0 |
| `tests/runtime` | 10 | 0 | 0 |
| 合计 | 207 | 8 | 5 |

- 8 个失败报的都是 `pin_memory=True requires a CUDA or other accelerator backend`，属于环境问题。
- 5 个跳过的用例要求 CUDA 或 NPU。
- `test_adamw_swap_checkpoint.py` 和 `test_cpu_offload_grad_scaling.py` 是这一轮新加进范围的。
  按前三轮的范围算是 197 个通过、5 个失败，比补丁验证时多 5 个通过，对应 `c6fd417` 新增的 5 个用例
  （`test_timing_collective_oom_aborts_after_smaller_candidate_succeeded` 2 个、
  `test_rank_local_timing_failure_is_coordinated` 3 个）。

**GPU/NPU 上的真实路径仍然没有验证**：异步拷贝、真实计时、真实 pinned 分配器下的第 6 条，
以及第 7 条的 NPU 行为。

### 附录：第四轮的复现脚本

第 5 条：

```python
# PYTHONPATH=<repo>/src python lf_fraction.py
import tempfile

from torchturbo.adapters.llamafactory_v0.utils import resolve_cpu_offload
from torchturbo.engine.args import TorchTurboArgs
from torchturbo.engine.config import build_from_args

YAML = """\
engine_config:
  backend_config:
    cpu_offload:
      enabled: true
      mode: optimizer
"""

with tempfile.NamedTemporaryFile("w", suffix=".yaml") as config:
    config.write(YAML)
    config.flush()

    plain = build_from_args(TorchTurboArgs(config_path=config.name))
    print("plain:", plain.backend_config.cpu_offload.optimizer_memory_fraction)

    # Same order as _build_config_from_args: resolve first (utils.py:114),
    # then build from the same args (utils.py:130).
    args = TorchTurboArgs(config_path=config.name)
    args.cpu_offload = resolve_cpu_offload([], args, strict=True)
    adapter = build_from_args(args)
    print("LlamaFactory:", adapter.backend_config.cpu_offload.optimizer_memory_fraction)
```

输出：

```
plain: None
LlamaFactory: 0.8
```

第 6 条（输出见上文）：

```python
# PYTHONPATH=<repo>/src:<repo> python sink_lifetime.py
import gc
import weakref

import torch

import tests.engine.backends.fsdp2.test_adamw_workspace as helpers
from torchturbo.engine.backends.fsdp2.optimizers.adamw import AdamWSwap

# The cpu_adamw fixture's substitutions, plus a weak reference to the sink.
empty, empty_like = torch.empty, torch.empty_like
sinks = []


def unpinned_empty(*args, **kwargs):
    pinned = kwargs.pop("pin_memory", None)
    tensor = empty(*args, **kwargs)
    if pinned and tensor.dtype == torch.uint8:
        sinks.append(weakref.ref(tensor))
    return tensor


def unpinned_empty_like(*args, **kwargs):
    kwargs.pop("pin_memory", None)
    return empty_like(*args, **kwargs)


torch.empty, torch.empty_like = unpinned_empty, unpinned_empty_like
AdamWSwap._run_adamw = helpers._run_cpu_adamw


class Runtime(helpers.WorkspaceRuntime):
    def empty_host_cache(self):
        super().empty_host_cache()
        self.sink_alive_at_release = sinks[-1]() is not None


def calibrate(trial_oom):
    gc.collect()
    gc.disable()
    optimizer, _ = helpers._optimizer((33, 17), runtime=Runtime())
    for state in optimizer.param_to_cpu_states_map.values():
        state["exp_avg"].fill_(0.25)
        state["exp_avg_sq"].fill_(0.5)
    run, large_calls = optimizer._run_adamw, 0

    def fail_second_large_chunk(*args):
        nonlocal large_calls
        run(*args)
        if optimizer.workspace.capacity_bytes >= 320:
            large_calls += 1
            if large_calls == 2:
                raise torch.OutOfMemoryError("injected kernel workspace failure")

    if trial_oom:
        optimizer._run_adamw = fail_second_large_chunk
    optimizer.autotune_workspace()
    at_release = optimizer.device_runtime.sink_alive_at_release
    after_return = sinks[-1]() is not None
    gc.enable()
    gc.collect()
    print(
        f"trial_oom={trial_oom}: plan={optimizer._tuned_workspace_plan}, "
        f"sink alive at release={at_release}, after return={after_return}, "
        f"after gc.collect()={sinks[-1]() is not None}"
    )


calibrate(trial_oom=False)
calibrate(trial_oom=True)
```

---

## 第五轮复核

- 被评审：`origin/dev-chunk-optimizer` 的 `a003f3f`（父 commit `cccd6de`，即当前 `origin/main`）
- 复核日期：2026-11-30
- 本节行号以 `a003f3f` 为准

### 分支现状

`dev-chunk-optimizer` 被重写过，`54eeedb` / `77eeeb4` / `c6fd417` 三个提交压成了一个 `a003f3f`，
并在 `c6fd417` 的基础上又改了 16 个文件（+203 / −96）。合并后的提交共 20 个文件、+4077 / −351。

| 对比 | 内容 |
|---|---|
| `cccd6de → a003f3f` | 本次评审的完整范围 |
| `c6fd417 → a003f3f` | 新增改动：第四轮第 5、6、7、9 条的修复 |

### 结论

**第四轮的第 5、6、7 条和第 9 条的 6 项清理中的 5 项都修掉了，修法正确**；第 6 条用第四轮附录里的
脚本实测确认。本轮**没有发现新的功能性 bug**，三条新问题都是低严重度。

本轮的主要意见不是 bug，而是**成本**：这个提交约 65% 的代码（~550 行实现 + ~2000 行测试）
只服务于"自动校准"，而在真实模型配置下这套校准的输出可以用一个公式直接算出来，见第 10 条。

| # | 严重程度 | 问题 | 位置 | 确认方式 |
|---|---|---|---|---|
| 10 | 设计 | 自动校准的成本与收益不成比例：48–104 次全量试跑换来的结果在稠密模型上恒等于它自己的起始候选 | `adamw.py:409-610` 等 | 用仓库的 `_workspace_candidates` 算候选表 + 带宽推算 |
| 11 | 低 | Muon 预算报错把兜底的 0.8 当成用户的配置打印出来 | `muon.py:1348` | 读代码，新测试固化了这个行为 |
| 12 | 低 | `empty_host_cache()` 在 `finally` 里裸调用，抛异常会盖掉校准的真实错误 | `adamw.py:577-581` | 读代码；NPU 的 API 版本未验证 |

### 第四轮问题的处置

| 上轮编号 | 状态 | 说明 |
|---|---|---|
| 5 LlamaFactory 路径不会自动校准 | **已修** | `enabled=False` 时 `optimizer_memory_fraction` 留 `None`，不再写 `0.8`；Muon 改用新的 `CPUOffloadConfig.muon_workspace_fraction` 属性兜底。`tests/adapters/llamafactory_v0/test_config.py` 新增 4 个参数化用例（omitted / null / 0.8 / 0），通过 |
| 6 试跑 OOM 后 pinned sink 没被释放 | **已修** | 不再把异常存进 `out_of_memory` 局部变量：最小候选失败时立刻重抛一个剥掉 traceback 的新异常，其余情况只留 `ceiling`。第四轮附录的 `sink_lifetime.py` 在 `c6fd417` 上输出 `sink alive at release=True`，在 `a003f3f` 上是 `False` |
| 7 NPU 没有实现 `empty_host_cache` | **已实现** | `NpuRuntime.empty_host_cache` 先 `synchronize()` 再调 `torch.npu.memory.host_empty_cache()`。该 API 在 Ascend 的 `torch_npu/npu/memory.py` 中确实存在（转调 `torch_npu._C._npu_hostEmptyCache`），但**仓库钉的 `torch_npu==2.10.0.post7` 里是否已有，没有验证**；新测试用的是 `Mock`，Mock 上任何属性都存在，测不出这一点 |
| 8 显式 fraction 没有 slot 下限 | **部分** | 报错信息改好了，不再点名无关参数，改为描述预算本身；下限没有加，改为在 README 写明"32 字节也能跑，只是会把参数切成大量 chunk 而显著变慢"。可以接受，但请确认是有意 |
| 9 代码清理 6 处 | **5 项已修** | 死分支 `target.slot_bytes < minimum`、`_tuned_workspace_bytes`、`_WorkspaceRestoreError` 的 raise 路径（现在由 `_check_benchmark_phase` 直接置位并抛出）、`muon.py` 就地写 `0.8`、`cuda.py` 的双层 `getattr`（改为按 `torch_version()` 显式选接口）。**剩 1 项**：`DeviceWorkspace.is_available` 和构造函数里的 CPU 提前返回，`src/` 中仍无调用方 |
| 4.2 计时噪声 / 4.3 起始 slot / 4.4 README 粒度 | **未处理** | README 这一轮反而又加了 54 行英文，其中绝大部分在讲校准的内部机制 |

第 6 条的修复也补了测试：`test_trial_oom_after_partial_update_restores_state_for_the_next_step`
新增 `disable_cyclic_gc` fixture，并在 `empty_host_cache` 被调用的那一刻断言 `sinks[0]() is None`，
正是第四轮建议的那个用例。

### 10.【设计】自动校准的成本与收益不成比例

#### 这个提交里什么是什么

| 部分 | 行数 | 评价 |
|---|---|---|
| 分块 staging 与双槽流水线（`adamw_workspace.py` 的 `DeviceWorkspace`、`iter_chunks`、`PipelineStreams`、`run_workspace`） | ~380 | **必要**。真正的功能：把"每步 0.8×空闲显存的单块 slab"换成按 chunk 搬运 + H2D/D2H overlap |
| 显式 fraction 路径与跨 rank 分配协调（`_reserve_workspace`、`_fixed_workspace_plan`） | ~100 | **必要** |
| 自动校准（`_autotune_workspace` 202、`_benchmark_workspace` 101、`_check_benchmark_phase` 31、`_record_trial_time` 28、`_workspace_candidates` 29、`_refit_workspace_plan` 28、`autotune_workspace` 28、`_acquire_workspace` 的重试循环 ~45、stats 埋点 ~20） | **~550** | 见下 |
| 校准专属设施（锁页 sink、`calibration_sink_bytes`、`_sink_view`、`_stage_views` 的 sink 分支、`reset_workspace_moments`、三个 runtime 的 `empty_host_cache`） | ~80 | 只服务于校准 |
| `test_adamw_workspace.py` 1410 + `test_adamw_workspace_distributed.py` 640 | **~2050** | 绝大部分是校准的失败路径与跨 rank 协调语义 |
| `test_adamw_pipeline.py` | 576 | 测底座，应保留 |
| README 中英文 | 86 | 其中 54 行英文全在讲校准内部机制 |

#### 校准实际算出了什么

用仓库里真实的 `_workspace_candidates` 跑几个典型配置（脚本见
[附录](#附录第五轮的复现脚本)）：

| 配置 | 候选数 / 试跑数 | 候选 slot 范围 |
|---|---|---|
| 7B 全参 8 卡（fp32 master，M=311 MiB，moments 7 GiB，空闲 40 GiB） | 12 / **48** | 311 MiB → 7 GiB |
| 7B 全参 8 卡（bf16 state，M=156 MiB，moments 3.4 GiB） | 12 / **48** | 156 MiB → 3.4 GiB |
| LoRA r=16 8 卡（M=16 KiB，moments 64 MiB） | 26 / **104** | **20 KiB** → 64 MiB |
| MoE 100B 32 卡（M=48 MiB，moments 24 GiB） | 20 / **80** | 48 MiB → 24 GiB |

关键在于：**扫描的起点是 M（全局最大权重分片），而 H2D/D2H 的吞吐在远小于 M 的 chunk 尺寸上
就已经饱和。**

以 7B（fp32 master）为例，最小候选 slot=311 MiB 时整个 step 被切成约 46 个 chunk，
每 chunk 的 launch 与事件开销合计约 2 ms；而传输本身是 14 GiB ÷ ~20 GB/s ≈ 700 ms。
开销占 **0.3%**，远在 `_select_measurement` 的 3% 容差之内。于是 12 个候选全部"并列第一"，
而该函数的 tie-break 是"跨 rank 总显存最小者胜"，结果必然落在 `1×311 MiB` 或 `2×311 MiB`
——**也就是候选列表的第一项**。MoE 同理。

代价是：48 次全量试跑（每次 2×7 GiB 的 H2D+D2H，合计约 672 GiB/rank 的传输、数十秒）、
一份全参 CPU 快照、一块最大等于 moments 的锁页 sink，而且**每次启动和每次 resume 都要重来一遍**
（调好的方案不进 checkpoint）。

唯一能测出真实差异的是 LoRA 这种 M 极小的场景（20 KiB 的 slot 会把 64 MiB moments 切成约 6400 个
chunk，确实慢）——但那里的正确答案同样是显然的："不要用 20 KiB，用能饱和带宽的尺寸"。而且 LoRA 的
optimizer step 只有毫秒级，3 个采样 + 3% 容差下噪声大概率超过信号（第四轮 4.2 已提，未改），
所以在它唯一有用的场景里，测量结果反而最不可信。

还要说清楚一点：**这个提交真正的收益来自分块本身，而不是来自校准。** 旧默认 `0.8` 是每步分配
0.8×空闲显存的单块 slab，新设计换成了按需的小 slot——这个收益用公式同样拿得到。

#### 建议：用尺寸公式替代时间扫描

```python
_SATURATION_BYTES = 32 << 20          # 传输饱和点，远小于任何大模型的 M

slot = min(single_chunk_global, max(max_shard_global, _SATURATION_BYTES))
slot = min(slot, budget // 2 if overlap else budget) // 32 * 32
num_slots = 2 if overlap and slot < single_chunk_global else 1
```

- **保留**：`DeviceWorkspace`、`WorkspacePlan`、`BoundParameter`、`bind_parameters`、`iter_chunks`、
  `PipelineStreams`、`run_workspace`、`_reserve_workspace` 的跨 rank 协调，以及分配 OOM 时缩小重试
  （不再需要 measurement 列表，减半重试即可）。
- **可删**：`_autotune_workspace`、`_benchmark_workspace`、`_record_trial_time`、
  `_check_benchmark_phase`、`_workspace_candidates`、`_select_measurement`、`_refit_workspace_plan`、
  `autotune_workspace()` 公开 API、`_workspace_calibration_stats`、锁页 sink 全套、
  `reset_workspace_moments`、参数快照、`_workspace_restore_failed` 粘性标志、
  三个 runtime 的 `empty_host_cache`、README 那 54 行，以及约 2000 行测试。

顺带消失的还有一整类风险：首步与 resume 时额外几 GB 的锁页内存、"校准失败导致作业在第一步挂掉"、
以及"试跑改写参数后恢复失败→必须重载 checkpoint"这条不可恢复路径。前四轮 9 条问题里的大部分
都来自校准，而不是来自分块。

#### 如果决定保留校准

按性价比排序的最小改动：

1. **起点抬到 `max(M, 8–32 MiB)`**：直接消掉 LoRA 场景里一半以上的垃圾候选。
2. **早停**：候选按 slot 递增、耗时曲线单调，一旦某个候选没有比上一个快出 3% 就停止扫描。
   7B 场景下 48 次试跑降到约 8 次。
3. **`single_chunk` 在预算内且只有 1 个 chunk 时跳过校准**：此时无可调之处。
4. 试跑从 1 预热 + 3 采样降到 1 + 2；`_workspace_calibration_stats` 二十多个键只有 8 个进日志，
   其余删掉。
5. README 只保留默认行为、显式 fraction 的含义、失败后怎么处理、额外的 host 内存；
   机制细节移进 docstring。

### 11.【低】Muon 预算报错把兜底值当成用户配置

`muon.py:1337` 现在取 `fraction = self._offload.muon_workspace_fraction`，用户没设时这是兜底的
`0.8`；而 `muon.py:1348` 的报错原样打印 `optimizer_memory_fraction={fraction}`。用户按这个提示去
配置文件里找 `0.8` 会找不到。新用例
`test_muon_offloaded_workspace_budget_counts_allocator_cache[None-0.8]` 正好断言了这个字符串。

建议报错区分"默认 0.8"与"显式 0.8"，例如未设置时写 `optimizer_memory_fraction=<未设置，默认 0.8>`。

### 12.【低】`empty_host_cache()` 在 `finally` 里没有保护

`adamw.py:577-581`：

```python
if cpu_sink is not None:
    # The caching host allocator would otherwise keep the pinned
    # sink until exit. Every trial has synchronized its copies.
    cpu_sink = None
    runtime.empty_host_cache()
```

这在 `_autotune_workspace` 的 `finally` 里。如果它抛异常，会替换掉正在传播的真实错误
（例如"校准 execute 在某个 rank 失败"），排查时看到的会是一个无关的 `AttributeError`。
两个可能的来源：

- **NPU**：`torch.npu.memory.host_empty_cache` 依赖 torch_npu 版本，仓库钉的 `2.10.0.post7`
  是否已有没有验证。
- **CUDA 的 2.12 分支**：`torch_version() >= (2, 12, 0)` 时调 `torch.accelerator.empty_host_cache()`。
  方向是对的（这确实是上游的统一接口），但 2.12 尚未发布，本地测试是用 `monkeypatch` 打的 Mock，
  等于只验证了"分支选对了"。

建议用 `try/except Exception` 包住并降级为 warning：清缓存失败不值得改变作业的失败原因，
也不值得让某个 rank 在 `finally` 里单独抛错。

### 已核实没有问题的部分

记在这里，避免下一轮重复推。

- **`status` 张量复用**（`adamw.py:250`、`312-318`）：同一个 int64 标量先后承担状态码和字节预算。
  各 rank 调用 collective 的次数仍然一致；`_refit_workspace_plan` 里空 rank 填
  `iinfo.max` 不会约束 MIN 归约。
- **重试循环的终止性**（`adamw.py:285-308`）：每次 OOM 把 `maximum` 压到
  `shared.capacity_bytes - 1`，`_tuned_workspace_plan` 的容量严格递减，measurement 列表有限，
  耗尽时抛错而不是空转。
- **sink 的 offset 边界**（`adamw_workspace.py:275-285`）：按 1 槽 / 2 槽、chunk 数 ≥3、
  以及异构 rank（全局 M 大于本 rank 的 `single_chunk`）分别推过，**不会越界**。
  最紧的情况是两槽最大候选 `S = single_chunk − 32 > sink/2`，此时靠"分块只会增加对齐浪费、
  不会减少真实数据量"且 `tail_waste == 0`（元素宽度 1/2/4/8 都整除 16）刚好压在边界上。
  源码注释里那句"slot k starts at k × half_slot of the unchunked packing"比真实的不变量宽松
  （chunk 数 ≥3 时各 slot 的 sink 区域会互相覆盖，只是覆盖无害），建议补一句为什么安全。
- **零态判定是 rank 本地的**：rank A 可能走真实地址 + 回零，rank B 走 sink。不影响 collective
  对齐，也不影响正确性，只是让各 rank 的测量口径略有差异（耗时取 MAX 归约）。

### 测试情况

本机评审 venv（CPU 版 torch 2.10.0、transformers 5.9），`a003f3f`：

| 文件 | 通过 | 失败 | 跳过 |
|---|---|---|---|
| `tests/adapters/llamafactory_v0/test_config.py` | 36 | 0 | 0 |
| `tests/engine/backends/fsdp2/test_adamw_pipeline.py` | 17 | 0 | 0 |
| `tests/engine/backends/fsdp2/test_adamw_swap_checkpoint.py` | 10 | 3 | 0 |
| `tests/engine/backends/fsdp2/test_adamw_workspace.py` | 73 | 0 | 0 |
| `tests/engine/backends/fsdp2/test_adamw_workspace_distributed.py` | 13 | 0 | 0 |
| `tests/engine/backends/fsdp2/test_cpu_offload_grad_scaling.py` | 0 | 0 | 5 |
| `tests/engine/backends/fsdp2/test_cpu_offload_optimizer.py` | 10 | 5 | 0 |
| `tests/engine/backends/fsdp2/test_optimizer_memory.py` | 11 | 0 | 7 |
| `tests/engine/test_config.py` | 74 | 0 | 0 |
| `tests/engine/test_engine_config_loading.py` | 111 | 0 | 0 |
| `tests/engine/test_muon_optimizer.py` | 166 | 0 | 0 |
| `tests/runtime/test_runtime.py` | 14 | 0 | 0 |
| 合计 | 535 | 8 | 12 |

- 8 个失败报的都是 `pin_memory=True requires a CUDA or other accelerator backend`，与第四轮在
  同样两个文件上的失败完全一致（`test_cpu_offload_optimizer.py` 5 个、
  `test_adamw_swap_checkpoint.py` 3 个），属于环境问题，**不是回归**。
- 与第四轮相比，`tests/runtime` 从 10 增至 14（本轮新增的 CUDA/NPU host cache 用例），
  `test_adamw_workspace.py` 仍是 73（本轮是改写而非新增）。`llamafactory_v0/test_config.py`
  和 `test_optimizer_memory.py`、`test_engine_config_loading.py` 是本轮新纳入范围的。

**GPU/NPU 上的真实路径仍然没有验证**：异步流、真实计时、真实锁页分配器的行为，
以及第 12 条里 NPU 的 `host_empty_cache` 是否存在。第 10 条中关于传输饱和与校准耗时的数字
是按带宽推算的，没有实测。

### 附录：第五轮的复现脚本

第 10 条的候选表：

```python
# PYTHONPATH=<repo>/src python candidates.py
from torchturbo.engine.backends.fsdp2.optimizers.adamw import AdamWSwapMixin

MiB = 1024 ** 2
GiB = 1024 ** 3


def show(name, max_shard, moments_total, free):
    budget = int(free * 0.9) // 32 * 32
    full_slot = moments_total
    plans = AdamWSwapMixin._workspace_candidates(max_shard, budget, True, full_slot)
    print(
        f"\n{name}: M={max_shard / MiB:.1f} MiB, single_chunk={full_slot / MiB:.0f} MiB, "
        f"budget={budget / GiB:.1f} GiB -> {len(plans)} candidates, {4 * len(plans)} trials"
    )
    print(
        "  slots/slot(MiB)/capacity(MiB):",
        ", ".join(
            f"{p.num_slots}x{p.slot_bytes / MiB:.2f}={p.capacity_bytes / MiB:.1f}"
            for p in plans
        ),
    )


show("7B full-param, 8 ranks (fp32 master)", 311 * MiB, 7 * GiB, 40 * GiB)
show("7B full-param, 8 ranks (bf16 state)", 156 * MiB, 3500 * MiB, 40 * GiB)
show("LoRA r=16, 8 ranks", 16 * 1024, 64 * MiB, 60 * GiB)
show("MoE 100B, 32 ranks", 48 * MiB, 24 * GiB, 50 * GiB)
```

第 6 条的处置用的是第四轮附录里的 `sink_lifetime.py`，未作修改。在 `a003f3f` 上的输出：

```
trial_oom=False: plan=WorkspacePlan(num_slots=1, slot_bytes=448), sink alive at release=False, after return=False, after gc.collect()=False
trial_oom=True: plan=WorkspacePlan(num_slots=1, slot_bytes=160), sink alive at release=False, after return=False, after gc.collect()=False
```
