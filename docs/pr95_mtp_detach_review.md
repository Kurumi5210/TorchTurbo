# PR #95 (`feat(mtp): isolate draft gradients from the main model`) Review 与修改意见

- **PR 链接**：<https://github.com/inclusionAI/TorchTurbo/pull/95>（[变更视图](https://github.com/inclusionAI/TorchTurbo/pull/95/changes)）
- **评审基线**：
  - Head：`Kurumi5210:feat/mtp-detach-heads` · `fc9c947311e6f13da1a3ebec18f133f0f6d72a09`
  - Base：`inclusionAI:main` · `f814de6c61b35c9911f96f00598dbcbfe73e2157`
  - Merge Base：`cccd6de1a1a06c9c4c2ebb398e04ea72f5d684ff`
  - 变更规模：1 commit，42 files（`+1306 / -121`，含 16 个测试文件、4 个新增文件）
  - 历史评论：`casparcwang` 的两条旧评论（统一 `LMHead` 准备逻辑、向裁剪器传入 `mtp_parameters`）已在 `fc9c947` 中以 `LMHead.prepare(model)` 和双适配器传参形式回应；当前 head 无 CI check run 记录
- **评审结论**：**Request Changes**（建议至少修复 3 项 P1 阻断项并补齐对应回归测试后再合并）

---

## 一、仓库现有训练脚本受影响评估（优先级参考）

全量扫描 `scripts/runs/`（`bailing_v3`、`qwen3_5_moe`、`glm5_3`、`qwen4_exp`、`config_example.yaml`）及 `scripts/checkpoint/`（`dcp_to_hf.py`、`merge_lora_adapter.py`）的核对结果：

| 类别 | 问题项 | 现有脚本是否触发 | 触发路径 / 说明 |
|---|---|---|---|
| **P1 #1** | 默认 BF16 下 detached/MTP chunked CE 崩溃 | **直接命中现成脚本** | `scripts/runs/bailing_v3/{lf_sft,swift_sft}.sh` 共用的 `scripts/runs/bailing_v3/sft.yaml` 同时开启了 `loss_chunk.enabled: true`、`mtp.enabled: true` 与默认 `mixed_precision: bf16`。只要模型 `num_nextn_predict_layers > 0`，无论是否开启 `detach_heads`、无论外层有无 `--bf16` autocast，第一步都会必现 dtype 崩溃；后续给 `qwen3_5_moe` 启用 `loss_chunk + mtp` 同理。 |
| **既有缺陷** | Bailing Hybrid SP 边界 `roll_tensor` 错位 | **直接命中现成脚本** | `scripts/runs/bailing_v3/sft.yaml` 同时配了 `sp_size: 2` 和 `mtp.enabled: true`；`bailing_hybrid` 未覆写全局移位切片，本地 `roll_tensor` 补零会导致 `sp_rank=0` 尾部 draft embedding 读到 token `0` 而非下一 rank 首 token（merge base 已有，影响 SP 精度）。 |
| **P1 #2** | Bailing 原生 reentrant checkpoint 梯度静默为 `None` | 现有脚本**不触发** | `bailing_v3/sft.yaml` 虽设 `use_reentrant: true`，但 LF/Swift 适配器关闭了框架原生 GC，交由 `FSDP2Backend._apply_activation_checkpointing` 接管（`model.layers.*` 含 MTP 层，且引擎 wrapper 内置 `grad_anchor`）。仅**绕过引擎直接调用 HF `gradient_checkpointing_enable({"use_reentrant": True})`** 时触发。 |
| **P1 #3** | PEFT 包装共享 `lm_head` 梯度泄漏 / 崩溃 | 现有脚本**不触发** | 现成 LoRA 脚本仅 `glm5_3/{lf,swift}_sft_lora.sh`（未开 MTP）；且 LF/Swift 适配器都不透传 `trainable_token_indices` / `modules_to_save`，`target_modules=all` 展开 `all-linear` 也排除 `lm_head`。仅通过 Python API 传自定义 `LoraConfig` 时触发。 |
| **P2 #1–#9** | 文档/compile/hook/导出/并发/冲突/`-O`/旧 backend/`from_dict` | 现有脚本默认**均不触发** | 仅在原生 HF 调用、手动启用 `torch.compile(fullgraph=True)`、注册 backward hook、自定义 `LoraConfig(fan_in_fan_out=True)`、多线程共享实例、batch 覆写冲突、`python -O`、自定义第三方 backend 或 Python `from_dict` 混用时触发。 |
| **P3** | 每步重复遍历 `get_parameter_groups()` | 开启 `detach_heads` 后执行 | 仅轻微 CPU 遍历开销，不影响功能正确性。 |

---

## 二、P1 · 合并阻断项

### P1-1. 默认 BF16 下，detached chunked CE 的 draft 流因 dtype 不一致崩溃

- **代码定位**：
  - `src/torchturbo/engine/backends/fsdp2/backend.py:1111-1118`（`_forward_for_lm_loss` 提前按分片态 `lm_head.weight.dtype` 强转 hidden states）
  - `src/torchturbo/engine/backends/fsdp2/backend.py:1986-2013`（`_prepare_chunk_loss_lm_head(model, hidden_states[0])` 仅让 main 流经过 FSDP forward）
  - `src/torchturbo/models/modules/loss/chunk_loss.py:57-59, 96-122`（`F.linear` 与 `torch.mm(..., out=grad_c)`）
  - `src/torchturbo/models/base.py:88`（`TurboModel.init_context` 强制模型以 FP32 master weights 初始化）
  - `src/torchturbo/engine/config.py:629-637`（`mixed_precision` 默认 `bf16`）

- **根因分析**：
  1. 引擎构建的所有模型 master weights 均为 **FP32**，FSDP2 在默认 `mixed_precision=bf16` 下使用 `MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True)`。
  2. `_forward_for_lm_loss` 在 `lm_head` 仍处于分片态时读取 `hidden_dtype = lm_head.weight.dtype`（**FP32**），将 main 与全部 draft hidden states 都转为 FP32。
  3. 到 `_compute_lm_loss_with_sp` 时，`_prepare_chunk_loss_lm_head(model, hidden_states[0])` 仅把 **`hidden_states[0]`（main）** 传入 `lm_head` 的 FSDP synthetic forward：聚合后的 `lm_head_weight` 与 `hidden_states[0]` 被 FSDP cast 为 **BF16**，而 **`hidden_states[1:]`（draft）仍是 FP32**。
  4. 进入 `chunk_loss` 后，draft 流的 `grad_input = torch.empty_like(hidden)` 为 FP32，`weight` 为 BF16：
     - 无外层 autocast：`F.linear(hidden_c, weight)` 直接报 `float != c10::BFloat16`；
     - 有外层 BF16 autocast：`F.linear` 通过但 `torch.mm(grad_linear_output, weight, out=grad_c)` 因输出缓冲区 `grad_c` 仍为 FP32 报错。
  5. 注：该 dtype 根因在旧版联合 MTP 分块路径同样存在，但直接阻断了本 PR 承诺支持的 `BF16 + MTP detach + chunked CE` 组合，且 `scripts/runs/bailing_v3/sft.yaml` 已直接启用该配置组合。

- **复现结果**：
  - 2-rank Gloo + FP32 master + BF16 FSDP + 独立分片 `lm_head`（真实 Bailing Hybrid SP=1 与测试 predictor SP=2 均复现，有/无 autocast 均失败）。

- **修改建议**：
  - 在 `_prepare_chunk_loss_lm_head` 聚合得到真实计算精度的 `lm_head_weight` 之后，再将 **全部流（main 与 draft）** 的 `hidden_states` 统一 cast 到 `lm_head_weight.dtype`（移除或延迟 `_forward_for_lm_loss` 中读取分片态 `lm_head.weight.dtype` 的提前转换）。
  - 在 `tests/engine/backends/fsdp2/test_mtp_grad_distributed.py` 中补充 **BF16 混合精度（FP32 master + BF16 `mp_policy`）+ chunked CE + detach（含两种 checkpoint 模式）** 的梯度对齐回归测试。

---

### P1-2. Bailing Hybrid 开启原生 reentrant checkpoint 时，所有 predictor 梯度静默消失

- **代码定位**：
  - `src/torchturbo/models/bailing_hybrid/modeling_bailing_moe_v3.py:1511-1535`

- **根因分析**：
  - 开启 `mtp_detach_heads=True` 后，代码先执行 `hidden_states = hidden_states.detach()` 和 `inputs_embeds = inputs_embeds.detach()`，再把两者作为位置参数传给 `self._gradient_checkpointing_func(...)`。
  - 其余参数（`attention_mask`、`position_ids`、`past_key_values`、`position_embeddings`、`cu_seq_lens_*` 等）均无 `requires_grad=True`。
  - 根据 PyTorch reentrant checkpoint 语义，所有输入均无需梯度时不会构建反向图，导致首层及后续所有 MTP predictor 层的参数梯度均为 `None`；由于主 loss 仍然可导，训练不会报错，属于高危静默失效。

- **复现结果**：
  - 同一真实 Bailing 模型与输入执行 `model(ids, labels=ids, mtp_detach_heads=True).loss.backward()`：

| Checkpoint 模式 | Loss | 两层 `eh_proj.weight.grad` 范数 |
|---|---:|---|
| Eager | `4.9763222` | `1.034707`、`0.852286` |
| 原生 non-reentrant | `4.9763222` | `1.034707`、`0.852286` |
| 原生 reentrant | `4.9763222` | **`None`、`None`** |

- **修改建议**：
  - 参照引擎 FSDP checkpoint wrapper 已有的 `grad_anchor` 做法（`src/torchturbo/engine/backends/fsdp2/backend.py:945-975`），在 `BailingMoeV3Model.forward` 遇到全 detached 输入且启用 reentrant checkpoint 时挂接无副作用的 scalar `grad_anchor`（或在该处强制走 `use_reentrant=False`）。
  - 在 `tests/models/bailing_moe_v3_vl/test_model.py`（或 Bailing Hybrid 测试）中补充对真实模型直接调用 `model.gradient_checkpointing_enable({"use_reentrant": True})` + `mtp_detach_heads=True` 的回归测试，校验每层 predictor 参数梯度非 `None` 且数值与 eager 对齐。

---

### P1-3. PEFT 包装的共享输出头存在 draft 梯度静默泄漏与首次投影崩溃两类问题

- **代码定位**：
  - `src/torchturbo/models/modules/lm_head.py:132-153`

- **根因分析**：
  - `register_mtp_head` 仅将 `type(head) is nn.Linear` 当作原生线性头走 `_DraftProjections`；对其他所有模块类型，pre-hook 一律注入 `kwargs["detach_weight"] = True`。
  - 但实际只有 TorchTurbo 自定义的 `LMHeadLoRA` 识别 `detach_weight`，其他 PEFT 包装器或合法 `nn.Linear` 子类无法正确处理：
    1. **静默泄漏**：在完整 Qwen3.5 上使用 `tie_word_embeddings=True`、`target_modules=["mtp.fc"]`、`trainable_token_indices=[1, 2]` 时，PEFT 的 `TrainableTokensWrapper` 会丢弃未知 kwargs 并用带梯度的合并权重执行 `F.linear`。实测仅反传 draft logits 时，共享 embedding 的 `trainable_tokens_delta` 梯度范数为 **`0.0198432`**（应为 `None`）；经 `FSDP2Backend.compute_loss` 与纯 main loss 对比，共享参数梯度最大绝对偏差达 **`0.020517`**。
    2. **直接崩溃**：同一模型改用 `modules_to_save=["embed_tokens"]` + `ensure_weight_tying=True`，或通过 `set_output_embeddings()` 设置 `nn.Linear` 子类 / `torch.nn.utils.parametrizations.weight_norm(lm_head)` 时，首次 draft 投影即报 `TypeError: unexpected keyword argument 'detach_weight'`。

- **修改建议**：
  - 不要对所有 `type(head) is not nn.Linear` 盲目注入 `detach_weight=True`。
  - 为明确支持的 head 类型（如原生 `nn.Linear`、`LMHead`、`LMHeadLoRA`，以及如需支持的 `ModulesToSaveWrapper` / `TrainableTokensWrapper`）显式实现 detached projection，完整保留 adapter、bias 与 weight tying 语义。
  - 对未支持的包装器类型，在 `LMHead.prepare(model)` / `apply_peft` / 首次启用 `mtp_detach_heads=True` 时主动抛出清晰的 `NotImplementedError` 或 `TypeError`，杜绝静默泄漏。
  - 补充回归测试：同时验证 **draft-only backward**（共享参数梯度为 `None`）与 **联合 loss backward**（共享参数梯度与 main-only 参考值逐元素一致）。

---

## 三、P2 · 正确性、兼容性与健壮性

### P2-1. Qwen 直接 `.loss.backward()` 不会训练 MTP，与新 README 承诺不符
- **位置**：`README.md:393-396`、`README_zh.md`、`qwen3_5/modeling_qwen3_5.py:2077-2087`、`qwen3_5_moe/modeling_qwen3_5_moe.py:2394-2401`、`qwen3_5_moe_text/modeling_qwen3_5_moe_text.py:95-102`
- **现象**：三个 Qwen 实现虽计算了 `mtp_logits`，但 `self.loss_function(...)` 仅吃 main logits，直接执行 `model(..., labels=labels, mtp_detach_heads=True).loss.backward()` 时 predictor 梯度全为 `None`（dense 实测直接 loss `2.847392`，引擎 regular/chunked 为 `3.977493` 且 predictor grad norm `1.244423`）。新文档却声称直接调用与引擎训练有相同梯度规则。
- **建议**：要么在 Qwen forward 补齐明确的 draft loss 聚合逻辑，要么更正中英文 README 说明并给出手工结合 `.mtp_logits` 计算 draft loss 的示例。

### P2-2. 关闭 MTP 也会破坏 `torch.compile(fullgraph=True)`
- **位置**：`src/torchturbo/models/qwen3_5/model.py:32`（及同类注册处）、`src/torchturbo/models/modules/lm_head.py:118-121`
- **现象**：模型导入即无条件 `register_mtp_head(...)`，即便 0 个 MTP 层、`eval()` + `inference_mode()`，前向仍执行 `_current_drafts.get()`，在 `torch.compile(..., backend="eager", fullgraph=True)` 下触发 Dynamo `Unsupported`（merge base 正常返回 logits）。
- **建议**：保持默认/非 detach 路径对 TorchDynamo 完全可追踪（避免在未启用 `mtp_detach_heads` 时访问 `ContextVar.get()`），并补充 `fullgraph=True` 推理回归测试。

### P2-3. 在共享 `lm_head` 上挂载只读 backward hook 会静默破坏 detach 隔离
- **位置**：`src/torchturbo/models/modules/lm_head.py:96-106`
- **现象**：原生直接调用路径依赖 `tensor in drafts`（对象身份）与 `args[1] is self.raw_weight` 识别 draft。给原始 `lm_head` 注册空 hook `register_full_backward_hook(lambda *_: None)` 后，PyTorch 会把输入包装为 view，导致身份匹配失败：相同 draft-only loss（`0.006110839`）下，head 梯度从 `None` 变为范数 **`0.0720446`**。
- **建议**：在模型已知的 draft projection 调用点显式传递/标记 draft 语义，避免通过 tensor 对象身份反推调用来源。

### P2-4. 无条件注册 `{LMHead: LMHeadLoRA}` 可能破坏非方阵输出头的 LoRA merged 导出
- **位置**：`src/torchturbo/engine/peft/__init__.py:197-209`、`src/torchturbo/engine/peft/weights.py:204-211, 250-257`
- **现象**：`apply_peft` 无条件注册 `{LMHead: LMHeadLoRA}`，绕过了 PEFT 对 `nn.Linear` 自动把 `fan_in_fan_out=True` 归一化为 `False` 的处理。对 `[7, 3]` 非方阵头使用 `fan_in_fan_out=True` 时，merge base 可正常按默认 `merged` 模式导出，head 将 `B @ A` 转置成 `[3, 7]` 导致 `result + delta` 报 shape mismatch。
- **建议**：在 `LMHeadLoRA` 初始化或自定义 dispatch 中复用 PEFT 对 linear 的 `fan_in_fan_out` 归一化逻辑，并补充非方阵输出头的 merged 导出测试。

### P2-5. 同一 `LMHeadLoRA` 实例并发 forward 可永久丢失 `nn.Parameter`
- **位置**：`src/torchturbo/engine/peft/lora.py:60-67`
- **现象**：`_reparametrize_module(self, params)` 原地临时替换模块参数槽。同进程两线程交错进入/退出（A 进 → B 进 → A 出 → B 出）时，实测 `lora_B.default.weight` 从 `nn.Parameter` 永久退化为 `requires_grad=False` 的普通 Tensor。
- **建议**：改为显式基于 detached 权重计算线性投影（不修改模块参数槽），或若保留替换机制则加覆盖普通与 detached 两类前向的实例级锁。

### P2-6. batch 与 config 的 `mtp_detach_heads` 冲突时，regular 与 chunked CE 梯度不一致
- **位置**：`src/torchturbo/engine/backends/fsdp2/backend.py:1766-1779, 2005-2013`
- **现象**：当 `config.mtp.detach_heads=False` 而 batch 显式携带 `mtp_detach_heads=True` 时，模型按 batch 标志运行，但 chunk loss 按 config 决定是否 detach 权重。实测两者 loss 均为 `4.202676`，head 梯度范数分别为 `1.814788` 与 `1.833775`。
- **建议**：在 `compute_loss` 中只解析一次有效的 `detach_heads`（或显式拒绝与 config 冲突的 batch 键），统一传给模型 forward 和 chunk loss。

### P2-7. DeepSeek-V4 的不支持检查依赖 `assert`，在 `python -O` 下完全失效
- **位置**：`src/torchturbo/models/deepseek_v4/mtp.py:544-564`、`tests/models/deepseek_v4/test_mtp.py:289-296`
- **现象**：`assert not mtp_detach_heads` 在 `-O` / `PYTHONOPTIMIZE=1` 下会被裁剪掉，导致 MTP-only backward 实际更新共享 embedding/head（grad norm `0.06954 / 0.03373`）、DSpark-only 更新 backbone。此外 PR 描述仍列入了 DeepSeek-V4 DSpark 支持，与当前显式拒绝行为不一致。
- **建议**：改为显式抛出 `NotImplementedError`（或在配置校验阶段拒绝），同步更新对应测试断言与 PR 描述。

### P2-8. 旧自定义 backend 的 `clip_grad_norm_` 签名在默认配置下即会报错
- **位置**：`src/torchturbo/adapters/llamafactory_v0/patches.py:924-932`、`src/torchturbo/adapters/msswift/trainer.py:37-46`
- **现象**：两个适配器无条件传入 `mtp_parameters=()`，导致通过公开 `register_backend` 注册、沿用旧签名 `clip_grad_norm_(parameters, max_norm, norm_type)` 的自定义 backend 在默认配置下即报 `TypeError: unexpected keyword argument 'mtp_parameters'`。
- **建议**：仅在确实启用了拆组裁剪（`mtp_parameters` 非空）时才传递 `mtp_parameters` 参数，并保留旧签名 backend 的适配器兼容测试。

### P2-9. `EngineConfig.from_dict` 传入 `MTPConfig` 实例时会静默忽略 flat alias `mtp_detach_heads`
- **位置**：`src/torchturbo/engine/config.py:933-953`
- **现象**：`EngineConfig.from_dict({"mtp": MTPConfig(enabled=True), "mtp_detach_heads": True})` 命中 `if isinstance(mtp_d, MTPConfig): return mtp_d` 提前返回，实测得到 `detach_heads=False`，而将 `mtp` 换成等价 dict 则得到 `True`。
- **建议**：统一 `MTPConfig` 实例与 dict 两种输入下 flat alias 的覆盖优先级，或对混用显式报错。

---

## 四、P3 · 轻微优化建议与既有基线说明

- **P3 · 减少每步重复遍历具名参数**：两个适配器在每个启用拆组裁剪的 optimizer step 都会执行 `engine.model.get_parameter_groups().get(ParameterGroup.MTP, ())`，通用实现遍历全部 `named_parameters()`，Bailing override 又为 tail 层额外遍历一次（`models/base.py:213-228`、`bailing_hybrid/model.py:37-54`）。建议将查找收敛到模型/引擎单点实现；如要缓存参数引用，务必在 `finalize_model_load`（权重 `assign=True` 之后）建立。
- **既有基线缺陷（非本 PR 引入，但需注意）**：
  1. **Bailing Hybrid SP 边界错位**：`models/base.py:170-175` 默认先切 `input_ids`，随后 `modeling_bailing_moe_v3.py:1512-1516` 对本地 shard 做 `roll_tensor` 并补零（全局 `[1,2,3,4,5,6]` 在 2-rank SP 下 rank 0 首层 draft 读到 `[2,3,0]` 而非 `[2,3,4]`）。建议参考 `bailing_moe_v3_vl/model.py:128-138` 的全局移位后切片合约，并补真实模型 SP 测试。
  2. **既有单测基线失败**：`tests/models/qwen3_5/test_vision_balance_swift.py::test_swift_text_and_mixed_media_training[4-2]` 在 head、merge base 与当前 main 均以相同断言失败，与本 PR 无关（本 PR 新增的两个 flag 传递用例通过）。

---

## 五、修改 Checklist

### 必改（合并前）
- [ ] **P1-1**：修复 BF16 混合精度下 chunked CE 的 draft hidden state dtype 对齐问题（聚合 `lm_head_weight` 后统一按实际计算 dtype 准备所有流），并在 `test_mtp_grad_distributed.py` 新增 BF16 分布式梯度对比用例。
- [ ] **P1-2**：修复 `BailingMoeV3Model` 在原生 `use_reentrant=True` checkpoint + `mtp_detach_heads=True` 下 predictor 梯度消失问题，补充原生 `gradient_checkpointing_enable({"use_reentrant": True})` 回归测试。
- [ ] **P1-3**：收紧 `LMHead` 对非原生线性头的 hook 分发策略，对支持的包装器正确隔离、对未支持的 PEFT 包装器（如 `TrainableTokensWrapper` / `ModulesToSaveWrapper` / 自定义子类）在准备阶段显式校验报错，补充 draft-only 与联合 loss 梯度对齐测试。

### 建议一并修正（质量与兼容性）
- [ ] **P2-1**：补齐 Qwen 直接前向 draft loss 或更正 `README.md` / `README_zh.md` 对直接调用 `.loss.backward()` 的描述。
- [ ] **P2-2**：避免 MTP 关闭时触发 `ContextVar.get()`，恢复 `torch.compile(fullgraph=True)` 兼容并补测试。
- [ ] **P2-3**：消除对 tensor 对象身份（`tensor in drafts`）的脆弱依赖，防止只读 backward hook 破坏隔离。
- [ ] **P2-4**：修复 `LMHeadLoRA` 下 `fan_in_fan_out=True` 导致的非方阵头 merged 导出 shape mismatch。
- [ ] **P2-5**：消除 `LMHeadLoRA` 原地参数槽交换带来的并发风险。
- [ ] **P2-6**：在 `FSDP2Backend.compute_loss` 统一解析 `detach_heads` 有效值，消除 batch 与 config 冲突时的 regular/chunked 分歧。
- [ ] **P2-7**：将 DeepSeek-V4 的 `assert not mtp_detach_heads` 改为显式 `NotImplementedError`，同步更新测试与 PR 描述。
- [ ] **P2-8**：适配器仅在 `mtp_parameters` 非空时才向 `clip_grad_norm_` 传该参数，保持对旧签名自定义 backend 的向后兼容。
- [ ] **P2-9**：修复 `EngineConfig.from_dict` 传入 `MTPConfig` 实例时静默忽略 `mtp_detach_heads` 的问题。
- [ ] **P3（可选）**：收敛 MTP 参数组获取逻辑，避免每步重复遍历全量 `named_parameters()`。
