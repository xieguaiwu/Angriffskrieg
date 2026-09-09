# WP6 代码审查报告 — Angriffskrieg CTM Prover (R1)

> 审查者: Momus (critical reviewer)
> 日期: 2026-07-07
> 范围: `python/ctm/`, `cpp/ctm/`, `data/`, `tests/`, 构建文件, 架构一致性
> 严重度分级: 🔴 阻塞性 (Blocking) > 🟡 非阻塞建议 (Warning) > 🔵 风格 (Suggestion)

---

## 执行摘要

Python CTM 实现质量较高：10 个 ARCH §2 定义的类全部实现，形状/方程与论文一致，97 个 Python 测试全部通过，原型规模参数量 ≈1.85M 符合预期。C++ 侧 NLM/SyncMatrix 编译通过、9 个 gtest 全部通过。

但存在 **4 个阻塞性问题**：(1) 自适应停止头 `conf_head` 在所提供损失下**完全不被训练**（已实证零梯度）；(2) `ProofDataset` 的标签与模型输出/损失接口**范式不匹配**，无法端到端训练；(3) C++ `CTMCore` 接口与 ARCH §3.5 不符且**缺失 6+ 个 ARCH 定义的 C++ 模块**；(4) README/pyproject/CMakeLists/configs 描述的是**错误的项目**（"Category-Theoretic Mamba / 股票预测"），与实际 CTM 定理证明代码完全不符。

---

## 验证证据（实测）

| 命令 | 结果 | 说明 |
|------|------|------|
| `python -m pytest tests/ -q` | **97 passed** (3.32s) | 全部 Python 单测通过 |
| `cmake -B build_cpp -S .` | configured (Torch + OpenMP found) | CMake 配置成功 |
| `cmake --build build_cpp --target ctm_core` | built `libctm_core.so` | C++ 库编译成功 |
| `cmake --build build_cpp --target test_nlm && ./test_nlm` | **9 passed** | C++ gtest 全通过 |
| conf_head 梯度检查脚本 | `conf_head params WITH non-zero grad: []` | **conf_head 零梯度**（实证 B1） |
| val/test 重叠检查脚本 | `val∩test statements: 10 of val 10; VAL IS SUBSET OF TEST` | **验证集⊆测试集**（实证 W2） |
| kaiming 初始化脚本 | weight std ≈0.0032 vs 预期≈0.5 (ratio 0.0156) | **权重尺度偏小 ~64x**（实证 W1） |
| dataset/loss 接口脚本 | labels range 0..180, 模型期望 [0,32) | **接口不匹配**（实证 B2） |

> 注：为采集上述证据临时构建了 `build_cpp/`，审查后已删除，未遗留构建产物。Python torch=2.9.1+cpu, tokenizers=0.22.2, pytest=9.0.3。

---

## 🔴 阻塞性问题 (Blocking)

### B1. 自适应停止头 `conf_head` 完全未被训练（死参数）

**位置**: `python/ctm/loss.py:60-86` + `python/ctm/core_loop.py:103-109`

`ctm_prover_loss` 从 `tactic_logits` 的熵**重新计算** confidence（`loss.py:68-72`：`confidence = 1.0 - entropy / max_entropy`），**完全忽略** `model_output["confidence"]`（即 `conf_head` 的输出）。而 `conf_head`（MLP→Sigmoid）只在 `core_loop.py:148-153` 用于自适应早停判定 `c_t > conf_threshold`。

**实证**：对一个 2-样本前向+反向后检查命名参数梯度：
```
conf_head params WITH non-zero grad: []
conf_head params WITHOUT grad: ['core.conf_head.0.weight','core.conf_head.0.bias','core.conf_head.2.weight','core.conf_head.2.bias']
```
`conf_head` 全部 4 个参数零梯度。`W_in` 有梯度（正常）。

**后果**：`conf_head` 输出永远停留在 ~随机 sigmoid 值，`use_adaptive_stop=True` 形同虚设。测试 `test_adaptive_stop_produces_sensible_ticks` 只断言"多数样本用满 tick"——这恰恰是 conf_head 未训练、阈值 0.9 几乎不触发的副作用，**并非功能正确性的证据**。`generate()` 用 `confidence.argmax(dim=1)` 选 tick，同样基于未训练的 conf，无意义。

**为何阻塞**：自适应计算是 CTM 的核心卖点之一（ARCH §1.3 决策 4），当前实现无法学习何时停止。

**修复**（二选一）：
- (a) 让自适应停止使用与损失一致的**熵基 confidence**（`1 - H/log V`，从 logits 算），删除 `conf_head` 模块；
- (b) 保留 `conf_head` 但在损失中加入训练项：BCE(`conf_head(S_out)`, "本 tick 预测是否正确"的硬标签)，使其学会预测逐 tick 正确性。

ARCH §1.3 决策 4 称 "two-tick selection loss (argmin loss + argmax confidence) applies"——暗示停止应使用 argmax-confidence tick，但实现把"停止用的 conf"和"损失用的 conf"拆成了两套互不相干的信号。

---

### B2. `ProofDataset` ↔ 模型/损失 接口不匹配（无法端到端训练）

**位置**: `data/dataset.py:165-198` + `python/ctm/loss.py:38-50` + `python/ctm/prover_model.py`

三方接口互相矛盾：

| 组件 | 产出/期望 | 实际值域/形状 |
|------|----------|--------------|
| `ProofDataset` 标签 `labels` | 下一 tactic token 预测（LM 风格，右移） | `(T,)`，vocab-token IDs，range 0..vocab_size（实测 0..180） |
| `CTMProverModel` 输出 `tactic_logits` | 每 tick 的分类 logits | `(B, T, D_out*2)`，**非** vocab logits |
| `ctm_prover_loss` 期望 `tactic_targets` | 每样本一个类索引 | `(B,)`，值域 `[0, D_out*2)`（实测 `[0,32)`） |

**实证**：`ProofDataset(num_synthetic=10)` 样本 `labels` max=180；模型 `D_out*2=32`。dataset 的标签既不是 `[0,32)` 的标量类，模型也不输出 vocab logits。**没有任何 collator/适配器**把 dataset 样本转成 loss 可吃的 `(B,)` 标量目标。

**后果**：数据管道与模型/损失是两个割裂范式（next-token LM vs 每样本分类），**无法直接端到端训练**。所有测试都用 `torch.randint(0, D_out*2, (B,))` 伪造目标，掩盖了此裂缝。

**修复**（二选一，并据此统一三方）：
- (a) 模型加投影 `Linear(n_out_pairs, vocab_size)`，损失改为对 tactic 序列做 next-token CE（每 tick 预测一个 tactic token），dataset 标签不变；
- (b) dataset 把每个证明映射为单个 tactic-class 标签 ∈ `[0, D_out*2)`（如取首 tactic 的哈希/查表），损失不变。

并在修复后补一个"dataset batch → model → loss → backward"的集成测试。

---

### B3. C++ `CTMCore` 接口与 ARCH §3.5 不符 + 缺失大量 ARCH 定义的 C++ 模块

**位置**: `cpp/ctm/include/ctm/ctm_core.h` + `cpp/ctm/src/ctm_core.cpp` + `cpp/ctm/CMakeLists.txt`

1. **接口不符**：ARCH §3.5 规定 `forward(kv_features, CrossAttentionBridge& cross_attn, kv_padding_mask)`。实际 C++ `forward(const torch::Tensor& x)` 只接收静态 `(B, d_input)` 输入，**每 tick 重复同一输入**，无 cross-attention、无按 tick 演化的对定理重注意。C++ 模型与 Python 模型在架构上**不同构**。
2. **死计算**：`ctm_core.cpp:88-89` 计算 `q_next = W_in_->forward(S_action)` 后注释 "Computed but not consumed internally without CrossAttentionBridge"——算了即弃。
3. **模块缺失**：ARCH §3.6–3.8 + §3.8 CMakeLists 定义了 C++ 的 `CrossAttentionBridge`、`FeatureEncoder`、`CTMProverModel`、`SynapseModel`（独立）、`SuperLinear`（独立头）、`loss`、`tokenizer`。**均不存在**。实际 CMakeLists 只编译 `nlm.cpp`/`sync_matrix.cpp`/`ctm_core.cpp` 三个源。无 `loss.cpp` → **C++ 侧完全无法训练**。
4. **C++ CTMConfig 字段缺失**：`config.h` 无 `n_heads`/`d_attn`/`d_model`/`vocab_size`/`max_seq_len`/`encoder_layers`/`attn_dropout`/`nlm_dropout`/`synapse_depth`/`lr`/`batch_size`/`weight_decay`/`grad_clip`/`conf_temperature`/`random_seed_*`。即便补齐缺失模块，也无法配置。

**为何阻塞**：ARCH §4 的 Python↔C++ IPC 训练架构（C++ 高吞吐训练 + Python 奖励评分）在 C++ 侧无训练能力、无完整模型，无法落地。ARCH §3 严重过度承诺。

**修复**：明确 C++ 定位——
- 要么实现全部缺失模块 + 修正 `CTMCore::forward` 签名 + 扩展 `CTMConfig`（与 Python 对齐）；
- 要么把 C++ 显式标注为"NLM/SyncMatrix 基准 stub"，并修订 ARCH §3 使其与实际一致（删除未实现模块的伪规范）。

---

### B4. 项目级文档漂移：README/pyproject/CMakeLists/configs 描述的是错误项目

**位置**: `README.md`、`pyproject.toml`(`description`)、`cpp/ctm/CMakeLists.txt:3` 注释、`configs/default.yaml`

全部把项目描述为 **"Category-Theoretic Mamba" + "股票预测 + 形式化验证"**，含股票专属字段：`n_action: 5`（strong_sell..strong_buy）、`synch_type: "additive"`、`n_out: 2`（direction+magnitude）、`d_hidden: 500`、`T_max: 2048`（序列长度）。这是 WP1 脚手架基于陈旧简报的遗留。

实际 `ARCHITECTURE.md` 与代码是 **"Continuous Thought Machine" + "Lean 4 定理证明"**。

- `configs/default.yaml` 对 CTM prover **完全不可用**（字段名/语义全错）。
- ARCH §5.1 引用的 `configs/prototype_v1.yaml` **不存在**（实测 `configs/` 只有 `default.yaml`）。
- `README.md` Quick Start 的 `cmake .. && make` 缺少 `CMAKE_PREFIX_PATH`（ARCH §6.3.2 有写，README 没写）。

**为何阻塞**：任何按 README/pyproject/configs 上手的人会得到完全错误的项目认知；部署/复现路径断裂。

**修复**：重写 README、pyproject `description`、CMakeLists 注释；用 CTM prover 语义重写 `configs/default.yaml` 或新增 `configs/prototype_v1.yaml`（对齐 ARCH §5.1）。

---

## 🟡 非阻塞建议 (Warning)

### W1. SuperLinear kaiming 初始化用错 fan_in → 权重尺度偏小 ~64x

**位置**: `python/ctm/nlm.py:60` + `cpp/ctm/src/nlm.cpp:25`

`kaiming_uniform_(weight, a=sqrt(5))` 作用在 3D 张量 `(in_features, out_features, D)` 上。PyTorch 对 >2D 张量取 `fan_in = size[1] * prod(size[2:]) = out_features * D`，**而非** `in_features`。bias 的 `bound = 1/sqrt(in_features)` 却用对了 in_features，故 weight/bias 尺度不一致。

**实证**（in=8,out=128,D=256）：weight std ≈ 0.0032，预期 ≈ 0.5，比值 0.0156（~64x 偏小）。叠加 `init_z_scale=0.02`，训练初期前向信号极小。

注：此初始化与 ARCH §2.2 规范一致——即"按文档实现"，但文档本身的初始化欠妥。

**修复**：自定义初始化，如 `nn.init.normal_(self.weight, std=1.0/math.sqrt(in_features))`，或先 reshape 到 2D 做 kaiming 再 reshape 回。

---

### W2. 验证集是测试集的子集（数据泄漏）

**位置**: `data/dataset.py:144-152` (`_generate_synthetic`)

```python
cutoff = int(num_synthetic * train_ratio)            # 80
val  = all_pairs[cutoff : cutoff + (N - cutoff)//2]  # [80:90)
test = all_pairs[cutoff:]                            # [80:120)
```
`val ⊆ test`（val 是 test 的前缀子集）。**实证**：10/10 val 语句出现在 test。测试只查非空，未查不相交。

**修复**：`val = all_pairs[cutoff : cutoff+val_size]`，`test = all_pairs[cutoff+val_size:]`，`val_size = (N-cutoff)//2`。并加一个断言 val/test 语句集合不相交的测试。

---

### W3. C++ buffer 重赋值与注册表脱节

**位置**: `cpp/ctm/src/sync_matrix.cpp:62-65, 90-93`

`alpha_out_ = torch::zeros({B, n_out}, device)` 与 `alpha_out_ = r_out * alpha_out_ + ...` **重赋值 C++ 成员**，但 `register_buffer` 注册表仍持有原始零张量。与 Python 的 `__setattr__`（会同步更新注册 buffer）不同，C++ 重赋值**不**更新注册表。

后果：(1) `state_dict` 存的是零累加器（可接受——累加器本不该持久化）；(2) `module->to(device)` 移动的是注册表里的陈旧 buffer，而非成员——仅在 reset 路径于 `z.device()` 重建成员时才正确工作；若在 episode 中途 `.to()` 且不 reset，可能 device 不匹配崩溃。Python/C++ 序列化与 buffer 跟踪语义不一致。

**修复**：用 `alpha_out_.copy_(...)` 原地更新；或重赋值后重新 `register_buffer`；或把累加器作为普通成员（不注册）若无需序列化/移动。

---

### W4. C++/Python SuperLinear bias 存储布局不同 → 检查点不兼容

**位置**: `python/ctm/nlm.py:56`（bias 形状 `(D, out_features)`）vs `cpp/ctm/src/nlm.cpp:32`（`{out_features, D}`）+ forward 转置

二者计算均正确，但布局互为转置。Python 训练的检查点**无法**直接加载进 C++（需手动转置 bias）。ARCH §4 设想的 Python↔C++ 检查点共享会因此断裂。weight 布局 `(in, out, D)` 一致，仅 bias 不同。

**修复**：统一布局，建议 C++ 也用 `(D, out_features)` 以避免 forward 里的转置。

---

### W5. C++ CTMConfig 字段命名/语义与 Python 和 ARCH 不一致

**位置**: `cpp/ctm/include/ctm/config.h`

- `n_out`/`n_action` vs Python `D_out`/`D_action`；
- `deep_nlm`（bool）vs Python `nlm_type`（str "deep"/"shallow"）；
- `H=32` 注释 "Number of attention heads"——**错误**（ARCH 定义 H 为同步历史 tick 数，注意力头数是 `n_heads`）；C++ 无独立 `n_heads`；
- 单一 `dropout` vs Python 分离的 `attn_dropout`/`nlm_dropout`；
- 详见 B3 列举的缺失字段。

**修复**：以 Python `CTMConfig` 为单一事实源，对齐 C++ 字段名/语义与 ARCH §2.1/§3.1。

---

### W6. SynchronizationMatrix 把带梯度张量存入 buffer

**位置**: `python/ctm/sync_matrix.py:158-163`

`self.alpha_out = r_out * self.alpha_out + (1-r)*pairwise_out` 将计算图张量存为 buffer。单次 forward 内有利于 BPTT 穿过 EMA 递归；但 buffer 惯例上不 require grad，序列化/工具可能异常。若不 reset 连续调用 forward，会复用上一次的图附加 buffer → 潜在显存增长。`CTMCoreLoop` 总 reset，实际安全。

**修复**：推理路径在 forward 末尾 detach buffer；训练保留图。或文档化"BPTT 穿 buffer"设计。

---

### W7. core_loop 中 sync_matrix 返回的 S_action_t 被丢弃

**位置**: `python/ctm/core_loop.py:131`

`S_out, S_action_t = self.sync_matrix(z_t, reset=False)`——`S_action_t` 重赋值后未用，下一 tick 由 `_get_action_synch()` 重算。EMA 更新本身需要，但返回的归一化张量冗余。轻微浪费。

**修复**：`forward` 仅返回 `S_out`，或忽略（纯 cosmetic）。

---

### W8. 损失仅给 2/T 个 tick 梯度信号

**位置**: `python/ctm/loss.py:80-86`

`t1=argmin`、`t2=argmax` → 每样本仅这 2 个 tick 的 logits 得梯度。T_max=64 时 62 个 tick 零梯度，训练低效。属 Sakana two-tick 设计（ARCH §2.11），"按规范"，但 ARCH 附录 C 风险 #2 已自陈。原型阶段建议降低 T_max 或采用论文的"全 tick certainty 加权"变体。

---

### W9. FeatureEncoder pos_encoding 越界静默错误

**位置**: `python/ctm/feature_encoder.py:38`

若 `L > max_seq_len`，`pos_encoding[:, :L, :]` 只返回 `max_seq_len` 个位置，`x + pos` 广播失败（报错晦涩）。tokenizer 会截断，但直接调用方传长序列会踩坑。

**修复**：加 `assert L <= self.config.max_seq_len` 带清晰消息。

---

### W10. CTMConfig 默认 max_seq_len=1024 vs ARCH §5.1 原型 YAML=512

**位置**: `python/ctm/config.py` vs ARCH §5.1

轻微不一致。原型测试用 128/512。统一默认值。

---

### W11. tokenizer 词汇表重复条目 + 对长标识符退化为 unk

**位置**: `data/tokenizer.py`（KEYWORDS: `omega`/`apply`/`refine`/`exact`/`have`/`let`/`simpa`/`calc`/`positivity`/`exfalso`/`=>` 各重复；DIGITS `0,1,2` 重复）

去重逻辑处理了，但源表是噪音。`_split_and_append` 最长匹配 8 字符无法把 `mathd_algebra_17` 整体切分 → 多为 unk。对合成证明可用，真实 mathlib 定理需走 BPE 路径。

**修复**：去重源表；文档标注 fallback tokenizer 仅适用于合成数据。

---

### W12. C++ CTMCore 不 clone expand 视图（与 Python 不一致）

**位置**: `cpp/ctm/src/ctm_core.cpp:62-63` vs `python/ctm/core_loop.py:120-121`

Python `.expand(...).clone()`；C++ 裸 `.expand(...)`。当前安全（无原地写），但若日后加原地算子会破坏 `init_z_`/`init_A_`。建议 C++ 也 clone 或文档化"只读视图"约束。

---

## 🔵 风格/可维护性 (Suggestion)

- **S1**. 每个_forward 都 `torch.isnan(x).any()` NaN 守卫（nlm.py/sync_matrix.py/synapse.py/cross_attn.py/feature_encoder.py/prover_model.py/loss.py）→ 每次调用强制 CPU-GPU 同步，训练有性能损失。建议只在顶层模型边界或 debug build 守卫。
- **S2**. `tests/test_ctm_core.py` 覆盖充分（形状/NaN/梯度/自适应停止/三策略/集成/参数量）。但**无** B2 的"dataset→model→loss"集成测试——因为会失败。B2 修复后补上。
- **S3**. C++ `test_nlm.cpp` 仅测 SuperLinear+NLM。**未测** `SynchronizationMatrix`（配对数、EMA 累积、reset）与 `CTMCore`（输出形状、梯度流）——这是最复杂的两个 C++ 模块。补 gtest。
- **S4**. `loss.py` 的 `ctm_prover_loss_detailed` 复制了 `ctm_prover_loss` 逻辑。重构为前者调用后者 + 额外指标，防漂移。
- **S5**. README Quick Start 的 `cmake .. && make` 缺 `CMAKE_PREFIX_PATH`（ARCH §6.3.2 有）。补上。
- **S6**. ARCH §6.6 "Quick Health Check" 引用 `from ctm_prototype import CTMProverModel` 与 `from lean_verifier import LeanVerifier`——前者实际是 `from ctm import CTMProverModel`，后者 `lean_verifier.py` 不存在。ARCH §6 自身有 bug。

---

## 架构一致性报告

### ✅ 已实现且与 ARCH 一致

- **Python**：ARCH §2 的 10 个类全部实现——`CTMConfig`、`SuperLinear`、`NeuronLevelModel`、`SynchronizationMatrix`、`SynapseModel`、`CrossAttentionBridge`、`FeatureEncoder`、`CTMCoreLoop`、`CTMProverModel`、`ctm_prover_loss`。形状与方程（Eq.1/2/3/5/6/8/9/10/11）一致。
- einsum SuperLinear ✓、递归 EMA sync ✓（O(D_out) 复杂度，random_pairing）、two-tick 损失 ✓、cross-attn Q 来自 action synch ✓、自适应停止机制存在 ✓（但不可训练，见 B1）。
- 原型规模参数量 ≈1.85M ✓（测试断言 1.5M–2.5M）。
- 三种 sync strategy 均实现并有测试 ✓。

### ❌ ARCH 定义但未实现 / 偏离

| ARCH 条目 | 状态 | 说明 |
|-----------|------|------|
| §3.5 C++ `CTMCore::forward` 签名 | 偏离 | 实际取静态 `x`，非 `(kv_features, cross_attn, mask)` |
| §3.6 C++ `CrossAttentionBridge` | 未实现 | 无头文件/源文件 |
| §3.7 C++ `CTMProverModel` | 未实现 | — |
| §3.8 C++ `FeatureEncoder`/`SynapseModel`/`SuperLinear`(独立)/`loss`/`tokenizer` | 未实现 | 仅 NLM/SyncMatrix/CTMCore(stub) |
| §3.1 C++ `CTMConfig` | 不完整 | 缺 ~15 字段（见 B3/W5） |
| §5.1 `configs/prototype_v1.yaml` | 未实现 | 不存在；`configs/default.yaml` 是股票预测遗留（B4） |
| §4 IPC 协议 | 未实现 | 无 `reward_scorer.py`/`ctm_trainer`/JSON-stdio harness（原型阶段可接受，但 §6.4 启动命令无法工作） |
| §1/§6 Lean 4 FFI / 验证器 | 未实现 | 无 `lean_verifier.py`/`lean.h` 集成；§6.6 健康检查引用不存在的模块 |
| §2.1 `H`（同步历史 tick） | Python 缺失 | Python `config.py` 无 `H`；C++ 有 `H` 但误注为注意力头数（W5） |
| §2.1 `conf_temperature` | 未实现 | Python/C++ 均无；损失未用温度 |

### 一致性结论

Python 侧与 ARCH §2 高度一致（除 `H`/`conf_temperature` 缺失、W1 初始化、B1 conf_head 不可训练）。C++ 侧仅实现约 30% 的 ARCH §3 规范，且 `CTMCore` 接口偏离。文档层（README/configs/pyproject）与实际项目严重脱节（B4）。**建议在合并前至少修复 B1–B4**；B3 的 C++ 完整实现可作为后续 WP，但需同步修订 ARCH §3 降低承诺。

---

## 残余风险

1. **B1 修复方案选择影响训练动态**：选 (a) 熵基 conf 还是 (b) 训练 conf_head，会改变自适应停止的语义与梯度路径，需实验确认。
2. **B2 修复方案影响整个数据-损失链路**：选 next-token LM 还是单类分类，决定模型输出头设计与 RL/GRPO 接入方式（ARCH 附录 C 风险 #2 已自陈 two-tick 对多步证明的适配风险）。
3. **C++ 完整性**：即便补齐 C++ 模块，Python↔C++ 检查点兼容性（W4 bias 布局）与 buffer 语义（W3）仍需统一，否则 IPC 训练架构（ARCH §4）无法可靠交换权重。
4. **初始化尺度（W1）**：虽非致命，但 ~64x 偏小的权重可能掩盖架构正确性在 overfit 单批实验中的表现（ARCH 附录 C 风险隐含）。
5. **Lean 4 FFI 稳定性**（ARCH 附录 C 风险 #4）：本项目无任何 Lean 集成代码，整个奖励信号管道未落地，是后续最大未验证风险。
