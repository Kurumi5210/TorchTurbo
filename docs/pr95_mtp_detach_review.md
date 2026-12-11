# PR #95 (`feat(mtp): isolate draft gradients from the main model`) Review 与修改意见

- **PR 链接**：<https://github.com/inclusionAI/TorchTurbo/pull/95>（[变更视图](https://github.com/inclusionAI/TorchTurbo/pull/95/changes)）
- **最新复审基线（Round 2 · 2026-12-11）**：
  - 当前 Head：`Kurumi5210:feat/mtp-detach-heads` · [`ece9711f850cda2d2a6d0efb40b673801b1ed114`](https://github.com/inclusionAI/TorchTurbo/commit/ece9711f850cda2d2a6d0efb40b673801b1ed114)
  - 上一轮基线：`fc9c947311e6f13da1a3ebec18f133f0f6d72a09`（两版差异：[`fc9c947..ece9711`](https://github.com/inclusionAI/TorchTurbo/compare/fc9c947311e6f13da1a3ebec18f133f0f6d72a09..ece9711f850cda2d2a6d0efb40b673801b1ed114)，9 files `+141 / -37`）
  - Base：`inclusionAI:main` · `f814de6c61b35c9911f96f00598dbcbfe73e2157`
  - Merge Base：`cccd6de1a1a06c9c4c2ebb398e04ea72f5d684ff`
  - 总变更规模：1 commit，45 files（`+1447 / -158`，含 18 个测试文件）
  - CI 与描述：当前 head 仍有 0 check runs / 0 check suites / 0 commit statuses（`pending`）；PR 正文尚未同步更新（仍宣称支持 DeepSeek-V4 DSpark 梯度隔离）；`casparcwang` 的两条旧评论已回应，更新后无新 review
- **最新评审结论**：**Request Changes**
  - 原 **P1-1（默认 BF16 + chunked CE + MTP dtype 崩溃）** 与 **Bailing Hybrid 正常训练入口的 SP 边界移位** 均已修复，现成训练脚本（如 `scripts/runs/bailing_v3/sft.yaml`）的核心阻塞已打通；
  - 本次 force-push 新引入了 **2 项 P2 回归 + 1 项 P3**（其中 `.contiguous()` 缺失在关闭 MTP 时也能触发 `chunk_loss` 报错，务必优先补齐）；
  - 此前清单中剩余 **2 项 P1（P1-2、P1-3）** 与 **9 项 P2 / 1 项 P3** 本次尚未修改，仍在 `ece9711` 上可复现。

---

## 一、本次更新（`fc9c947` → `ece9711`）新引入的问题

### New P2-1. 非连续 BF16 hidden state 导致 chunked CE 抛 `ValueError`（关闭 MTP 也能触发）

- **代码定位**：
  - [`src/torchturbo/engine/backends/fsdp2/backend.py:1983-1989`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/engine/backends/fsdp2/backend.py#L1983-L1989)
  - [`src/torchturbo/models/modules/loss/chunk_loss.py:216-226`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/models/modules/loss/chunk_loss.py#L216-L226)
- **根因分析**：
  - 旧版 `_forward_for_lm_loss` 会执行 `BF16 -> FP32` 跨 dtype 转换，顺带把非连续张量拷成了连续内存；
  - 新版移除提前转换、改为在 `lm_head` 聚合后执行 `hidden_states[index] = state.to(lm_head_weight.dtype)`。当 `state` 本身已是 BF16 且非连续时（例如切片视图或 `logits_to_keep` 切片），`.to()` 为 no-op 并保留非连续 stride，随后命中 `chunk_loss` 的 `is_contiguous()` 校验抛 `ValueError`。
- **复现证据**：
  - 2-rank Gloo 经 `TorchTurboEngine.compute_loss` 传合法 packed 行 `cu=[0,3,6]`，模型输出切片视图 `embed(ids)[:, :, :8]`（stride `(96, 16, 1)`）：旧 head regular/chunked 均为 `2.708866`，`ece9711` regular 仍为 `2.708866` 而 chunked 抛 `ValueError`；
  - 真实 Qwen3.5 两行输入 + `logits_to_keep=3`：从旧 head `3.437474` 退化为相同 `ValueError`。
- **修复建议**（已验证两例 loss 与 head 梯度范数均完全恢复参考值）：
  ```python
  for index, state in enumerate(hidden_states):
      hidden_states[index] = state.to(lm_head_weight.dtype).contiguous()
  ```

### New P2-2. Bailing 左填充时同时提供 2D `attention_mask` 与 `cu_seq_lens_q`，会污染有效位置的 draft 预测

- **代码定位**：
  - [`src/torchturbo/models/bailing_hybrid/modeling_bailing_moe_v3.py:132-139`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/models/bailing_hybrid/modeling_bailing_moe_v3.py#L132-L139)
  - [`src/torchturbo/ops/providers/native/attention.py:37-59`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/ops/providers/native/attention.py#L37-L59)
- **根因分析**：
  - 新增的 `_prepare_mtp_ids` 优先检查 `if cu_seq_lens is not None:`，用 `cu_seqlens_to_segment_ids` 构造右对齐的 segment mask；但左填充输入下有效 token 在右侧，且 attention 层本身优先使用显式 2D `attention_mask`。
- **复现证据**：
  - 直接调用模型，传入左填充 `[0,0,2,3,4,5,6,7]` + 2D `attention_mask` + 等价 `cu=[0,6]`：当前 head 将有效位置 5 的第一层 draft 输入从 token `6` 错置为 `0`，两层 draft logits 在有效位置最大差为 **`0.156130 / 0.149364`**，位置 5 第一层 CE 从 `4.117956` 变为 `4.134835`（旧 head 有无 `cu` 逐位一致；标准引擎的扁平 cu-only 输入不带 2D mask，不受影响）。
- **修复建议**：
  - 在 `_prepare_mtp_ids` 中让显式 2D `attention_mask` 优先于 `cu_seq_lens`（仅当无 2D `attention_mask` 时使用 `cu_seq_lens`），验证后两层误差归零。

### New P3-1. 裸 `BailingMoeV3Model` 会静默截断长度不匹配的 `mtp_shifted_input_ids`

- **代码定位**：[`src/torchturbo/models/bailing_hybrid/modeling_bailing_moe_v3.py:1368-1372, 1529-1535`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/models/bailing_hybrid/modeling_bailing_moe_v3.py#L1529-L1535)
- **现象与建议**：配置两层 predictor 时，若显式向 decoder 传入长度为 `0/1/2/3` 的 `mtp_shifted_input_ids`，`zip(mtp_layers, mtp_shifted_input_ids)` 会静默执行 `0/1/2/2` 层，被跳过的 predictor 层梯度为 `None`。建议改为 `zip(mtp_layers, mtp_shifted_input_ids, strict=True)` 或显式校验长度。

---

## 二、旧清单逐项复核总表（`ece9711`）

| 项目 | 状态 | `ece9711` 动态复测证据 |
|---|---|---|
| **P1-1 · 默认 BF16 + chunked CE** | **Fixed**（原 dtype 崩溃已解；需补 New P2-1 `.contiguous()`） | 测试 predictor 与真实 Bailing Hybrid 各跑 SP=1/2 × joint/detached × autocast 开/关 × eager/引擎 reentrant/non-reentrant 共 **48/48 通过**；24 组 detached 全参数梯度与 regular CE 逐元素一致，loss 分量最大差 `4.77e-7`（joint 组共享头最大相对 L2 差 `0.313%`，属多流 FP32 累加舍入顺序差异）。[`backend.py:1983-1989`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/engine/backends/fsdp2/backend.py#L1983-L1989) |
| **基线 · Bailing Hybrid SP 边界** | **Partially Fixed**（正常模型/引擎入口已修） | 真实 2-rank Ulysses 正常入口下 rank 0 两层正确拿到 `[2,3,4,5]` / `[3,4,5,6]`，普通/packed logits 对 SP=1 最大差 `4.47e-8 / 3.73e-9`；仅直接调用裸 `get_decoder()` 仍在切片后移位得到 `[2,3,4,0]` / `[3,4,0,0]`。[`bailing_hybrid/model.py:55-68`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/models/bailing_hybrid/model.py#L55-L68) |
| **P1-2 · Bailing 原生 reentrant** | **Not Fixed** | 两层 predictor 下 eager / 原生 non-reentrant 为 **54/54** 参数有梯度（数值逐元素一致），原生 reentrant 仍为 **0/54**（loss 均为 `5.024811745`）。补可导 scalar anchor 后全模型 90 个参数与 eager 最大差 `7.45e-9`。[`modeling_bailing_moe_v3.py:1529-1548`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/models/bailing_hybrid/modeling_bailing_moe_v3.py#L1529-L1548) |
| **P1-3 · PEFT / 自定义共享头** | **Not Fixed** | `TrainableTokensWrapper` draft-only backward 后共享 delta 梯度范数 **0.047127**（joint vs main 最大差 `0.040287`）；`ModulesToSaveWrapper(ensure_weight_tying=True)`、`nn.Linear` 子类、`weight_norm` 均报 `unexpected keyword argument 'detach_weight'`。[`lm_head.py:132-153`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/models/modules/lm_head.py#L132-L153) |
| **P2-1 · Qwen 直接 `.loss.backward()`** | **Not Fixed** | Dense / MoE VLM / MoE text 的 predictor 有梯度参数数仍为 **0/26、0/34、0/34**（Dense 直接/引擎 loss 为 `2.846153 / 3.902836`），与 README 承诺不符。[`README.md:393-396`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/README.md#L393-L396) |
| **P2-2 · `torch.compile(fullgraph=True)`** | **Not Fixed** | 零 MTP 层推理、两层训练 detach 关/开均报 `ContextVar.get`；未注册 MTP 的普通 PEFT 模型亦有两个用例在 `LMHead.__call__` 失败（merge base 均通过）。[`lm_head.py:32-41, 118-125`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/models/modules/lm_head.py#L118-L125) |
| **P2-3 · 只读 backward hook** | **Not Fixed** | 原生头挂空 `register_full_backward_hook`，相同 draft loss `0.004418278` 下 head 梯度从 `None` 变为范数 **0.064083**（先 `LMHead.prepare` 的对照通过）。[`lm_head.py:96-106`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/models/modules/lm_head.py#L96-L106) |
| **P2-4 · LoRA merged 导出** | **Not Fixed** | `fan_in_fan_out=True` 时 `[7,3]` 头导出报 `3 vs 7`；`[3,3]` 方阵可写出但重载 logits 最大差 **0.251383**。[`peft/__init__.py:195-200`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/engine/peft/__init__.py#L195-L200) |
| **P2-5 · 并发 `LMHeadLoRA`** | **Not Fixed** | 两线程按 A 进/B 进/A 出/B 出交错后，原 `lora_B.default.weight` 永久退化为无梯度普通 Tensor。[`peft/lora.py:60-67`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/engine/peft/lora.py#L60-L67) |
| **P2-6 · batch/config 冲突** | **Not Fixed** | 真实 Bailing（config=False, batch=True）两路径 loss 同为 `7.510237`，head grad norm 分别为 **1.773353 / 1.953220**（最大元素差 `0.408203`）；反向冲突时 config=True 覆盖 batch=False。[`backend.py:1762-1774, 2004-2013`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/engine/backends/fsdp2/backend.py#L2004-L2013) |
| **P2-7 · DeepSeek-V4 / `python -O`** | **Not Fixed** | `-O` 下 MTP-only 的 embedding/head 梯度范数 `0.026241 / 0.027288`，DSpark-only 为 `0.390727 / 0.124575` 且均更新 backbone；PR 描述仍列 DSpark。[`deepseek_v4/mtp.py:564`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/models/deepseek_v4/mtp.py#L564) |
| **P2-8 · 旧 backend 裁剪签名** | **Not Fixed** | 默认配置下 LF 与 Swift 实际裁剪 patch 均向三参数自定义 backend 传 `mtp_parameters`，均报 `TypeError`。[`patches.py:924-932`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/adapters/llamafactory_v0/patches.py#L924-L932) · [`trainer.py:38-46`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/adapters/msswift/trainer.py#L38-L46) |
| **P2-9 · `EngineConfig.from_dict`** | **Not Fixed** | `MTPConfig(enabled=True)` + flat alias `mtp_detach_heads=True` 仍得 `False`。[`config.py:933-953`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/engine/config.py#L933-L953) |
| **P3 · 每步重复遍历参数组** | **Not Fixed** | 3 步实测两个适配器各调分组 3 次，通用模型遍历 3 次、Bailing 6 次。[`bailing_hybrid/model.py:37-52`](https://github.com/inclusionAI/TorchTurbo/blob/ece9711f850cda2d2a6d0efb40b673801b1ed114/src/torchturbo/models/bailing_hybrid/model.py#L37-L52) |

---

## 三、现成训练脚本影响评估（更新）

- `scripts/runs/bailing_v3/{lf_sft,swift_sft}.sh`（共用 `scripts/runs/bailing_v3/sft.yaml`）此前命中的两项问题（**P1-1 BF16 chunked CE 崩溃** 与 **Bailing SP=2 边界移位**）均已在 `ece9711` 解决。
- 但 **New P2-1** 会影响任意启用 `loss_chunk.enabled: true`（如 `bailing_v3/sft.yaml`、`glm5_3/swift_sft_lora.yaml`）且传入非连续 BF16 hidden state（如 `logits_to_keep` 或切片视图）的场景，建议第一时间补上 `.contiguous()`。
- 其余未修项（P1-2、P1-3、P2-1~P2-9）在仓库现有 `scripts/runs/` 默认参数走法下不触发，但属于对外 API / 库级契约问题，影响直接模型调用、自定义 PEFT 配置、`torch.compile` 及自定义 backend。

---

## 四、剩余未修项详细说明与修复方案

### P1-2. Bailing Hybrid 开启原生 reentrant checkpoint 时，所有 predictor 梯度静默消失
- **位置**：`src/torchturbo/models/bailing_hybrid/modeling_bailing_moe_v3.py:1529-1548`
- **原因**：开启 `mtp_detach_heads=True` 后先对 `hidden_states` 与 `inputs_embeds` 执行 `.detach()`，其余传给 `self._gradient_checkpointing_func(...)` 的参数均无 `requires_grad=True`，reentrant checkpoint 不建立反向图，导致全部 predictor 参数梯度为 `None`（0/54）且训练不报错。
- **修复建议**：复用引擎 FSDP checkpoint wrapper 的 `grad_anchor` 做法（`backend.py:945-975`），在全 detached 输入 + reentrant checkpoint 时传入可导标量 anchor（或此处走 `use_reentrant=False`），并在测试中覆盖 `gradient_checkpointing_enable({"use_reentrant": True})`。

### P1-3. PEFT 包装的共享输出头存在 draft 梯度静默泄漏与首次投影崩溃
- **位置**：`src/torchturbo/models/modules/lm_head.py:132-153`
- **原因**：`register_mtp_head` 仅对 `type(head) is nn.Linear` 走 `_DraftProjections`，对其余所有类型一律通过 pre-hook 注入 `detach_weight=True`：
  1. `TrainableTokensWrapper` 静默丢弃未知 kwarg，导致共享 embedding 的 `trainable_tokens_delta` 收到 draft 梯度；
  2. `ModulesToSaveWrapper(ensure_weight_tying=True)`、普通 `nn.Linear` 子类及 `parametrizations.weight_norm(lm_head)` 直接报 `TypeError: unexpected keyword argument 'detach_weight'`。
- **修复建议**：为实际支持的 head 显式实现 detached projection（保留 adapter / bias / tying 语义）；对未支持的包装器在 `LMHead.prepare` / 准备阶段直接抛出明确配置错误，并同时校验 draft-only backward 与 joint-vs-main 共享参数梯度一致性。

### P2-1 ~ P2-9 与 P3（概要）
- **P2-1**：Qwen 三个建模文件的 `.loss` 只吃 main logits，直接 `.loss.backward()` 不训 MTP，与 `README.md:393-396` 承诺不一致 → 补齐 draft loss 或修正中英文 README 并提供手工聚合示例。
- **P2-2**：`lm_head.py:32-41, 118-125` 在关闭 MTP 时仍读 `ContextVar.get()`，破坏 `torch.compile(fullgraph=True)`（含普通 PEFT 模型）→ 保持默认非 detach 路径对 Dynamo 完全可追踪。
- **P2-3**：`lm_head.py:96-106` 依赖 `tensor in drafts` 对象身份，在原始头挂只读 `register_full_backward_hook` 后视图对象不匹配导致隔离失效 → 在调用点显式标记 draft 语义。
- **P2-4**：`peft/__init__.py:195-200` 无条件注册 `{LMHead: LMHeadLoRA}` 绕过 PEFT 对 `nn.Linear` 的 `fan_in_fan_out` 归一化，导致 `[7,3]` 头 merged 导出报错、`[3,3]` 方阵头静默算错 logits → 复用 PEFT linear 方向归一化并补导出后 logits 对照测试。
- **P2-5**：`peft/lora.py:60-67` 使用 `_reparametrize_module` 原地替换参数槽，并发 forward 会使 `nn.Parameter` 永久退化为无梯度 Tensor → 改为显式 detached 权重前向计算（不改写模块参数槽）。
- **P2-6**：`backend.py:1762-1774, 2004-2013` 在 batch 与 config 冲突时 regular / chunked 走不同布尔值 → 统一解析一次有效值（或显式拒绝冲突）。
- **P2-7**：`deepseek_v4/mtp.py:564` 仅用 `assert`，`-O` 模式下失效 → 改为显式 `NotImplementedError`，更新测试并修正 PR 正文。
- **P2-8**：`llamafactory_v0/patches.py:924-932` 与 `msswift/trainer.py:38-46` 无条件传 `mtp_parameters=()` 破坏旧签名自定义 backend → 仅在 `mtp_parameters` 非空时传参。
- **P2-9**：`engine/config.py:933-953` 对 `MTPConfig` 实例提前 return 跳过 flat alias 覆盖 → 先展开/复制实例再统一应用 alias（或显式拒绝混用）。
- **P3**：两适配器每步重复调用 `get_parameter_groups()` 遍历全量参数 → 收敛到模型/引擎单点查找，并在 `assign=True` 加载与 `finalize` 后缓存引用。

---

## 五、测试验证汇总（`ece9711`）

- **环境**：Linux x86_64，Python 3.12.7，PyTorch `2.10.0+cpu`，Transformers `5.9.0`，ms-swift `4.4.2`，PEFT `0.18.0`（并用 `0.21.2` 交叉验证），CPU/Gloo 分布式（未测 CUDA/NCCL、Ascend NPU/HCCL 与设备端 FA2/KDA kernel）。
- **18 个变更测试文件**：**626 passed / 1 failed / 3 xfailed / 0 skipped**（唯一失败为 merge base 与 main 均存在的基线问题 `test_swift_text_and_mixed_media_training[4-2]`）；本次改动的 4 个测试文件 **96 passed / 0 failed**。
- **专项与附加仓库测试**：
  - 梯度裁剪：单卡 21/21、双 rank 24/24 全过（含专家缩放、两组独立 norm、空组、零梯度、no-sync 累加）；
  - `LMHeadLoRA`：已构造模型 `tie_word_embeddings=True/False`、双 rank FSDP 8 组 tying × detach × FP32/BF16 与 7 种 adapter/merge/unmerge/disable 状态均通过（注：从 HF 权重重建时 tied + head LoRA 在 `tie_weights()` 报 `KeyError` 为 merge base 既有加载限制）；
  - 引擎两种 checkpoint 的 MoE token 计数均只累计一次；DCP/HF 导出与 merge 附加测试 38 passed；packed attention / checkpoint / router 附加测试 95 passed。

---

## 六、修改 Checklist

### 本次更新已解决
- [x] **P1-1（原 dtype 崩溃）**：在 `lm_head` 聚合后统一按 `lm_head_weight.dtype` 转换所有流（48/48 矩阵通过）。
- [x] **基线（Bailing Hybrid SP 边界，正常入口）**：在 `BailingMoeV3ForCausalLM` 全局准备 `mtp_shifted_input_ids` 并通过 `SequenceParallelInputSlicingSpec` 切片（正常模型/引擎入口 SP=2 对齐 SP=1）。

### 本次新引入（建议优先补齐）
- [ ] **New P2-1**：`backend.py:1989` 改为 `state.to(lm_head_weight.dtype).contiguous()`，修复非连续 BF16 hidden state 在 `chunk_loss` 抛 `ValueError` 的回归，并补非连续/多行 `logits_to_keep` 回归测试。
- [ ] **New P2-2**：`modeling_bailing_moe_v3.py:132-139` `_prepare_mtp_ids` 优先使用显式 2D `attention_mask`，修复左填充 + `cu_seq_lens_q` 下 draft 预测错位。
- [ ] **New P3-1**：`modeling_bailing_moe_v3.py:1532` 改用 `zip(mtp_layers, mtp_shifted_input_ids, strict=True)`（或显式长度校验）。

### 合并前必改（剩余 P1）
- [ ] **P1-2**：修复 `BailingMoeV3Model` 原生 `use_reentrant=True` checkpoint + `mtp_detach_heads=True` 下 predictor 梯度消失问题，补真实模型回归测试。
- [ ] **P1-3**：收紧 `LMHead` 对非原生线性头的分发策略，明确实现支持的包装器并对未支持包装器在准备阶段显式报错，补 draft-only 与 joint-vs-main 梯度测试。

### 建议一并修正（剩余 P2 / P3 / 文档）
- [ ] **P2-1**：补齐 Qwen 直接 `.loss` 的 draft loss 或修正中英文 README 说明。
- [ ] **P2-2**：避免未启用 detach 时触发 `ContextVar.get()`，恢复 `torch.compile(fullgraph=True)` 兼容（含普通 PEFT 模型）。
- [ ] **P2-3**：消除对 tensor 对象身份的依赖，防止只读 backward hook 破坏隔离。
- [ ] **P2-4**：修复 `LMHeadLoRA` 下 `fan_in_fan_out=True` 导致的 merged 导出 shape/logits 错误。
- [ ] **P2-5**：消除 `LMHeadLoRA` 原地参数槽交换导致的并发丢 Parameter 问题。
- [ ] **P2-6**：统一 `FSDP2Backend.compute_loss` 对 `detach_heads` 的解析，消除 batch/config 冲突下的 regular/chunked 分歧。
- [ ] **P2-7**：将 DeepSeek-V4 `assert` 改为显式 `NotImplementedError`，更新测试并同步修正 PR 正文（移除对 DeepSeek-V4 DSpark 隔离的宣称）。
- [ ] **P2-8**：仅在 `mtp_parameters` 非空时向 `clip_grad_norm_` 传该参数，保持旧签名自定义 backend 兼容。
- [ ] **P2-9**：修复 `EngineConfig.from_dict` 传 `MTPConfig` 实例时静默忽略 `mtp_detach_heads` 的问题。
- [ ] **P3（可选）**：收敛 MTP 参数组获取逻辑，避免每步重复遍历全量 `named_parameters()`。
