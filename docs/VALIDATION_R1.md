# WP7 集成验证报告 (VALIDATION_R1)

> **验证者**: Oracle (verification & validation specialist)
> **日期**: 2026-07-07
> **对象**: `/home/xieguiawu/Desktop/ML/Angriffskrieg/` — CTM Prover Python 原型 + C++ LibTorch 镜像
> **环境**: Python 3.13, torch 2.9.1+cpu, pytest 9.0.3, cmake 4.3.2, GCC 15.2.1, LibTorch (pip torch)

## 验证清单总览

| # | 检查项 | 状态 | 关键证据 |
|---|--------|------|----------|
| 1 | Python CTM 前向验证 | ✅ PASS | (2,32)→(2,64,128), NaN=0 |
| 2 | 同步矩阵验证 | ⚠️ PARTIAL | 对称✓, 递归==直接✓, 全矩阵PSD✓(init), 衰减初始化bug |
| 3 | 自适应停止验证 | ✅ PASS | tick_used≤T_max, conf∈[0,1] |
| 4 | C++ 编译验证 | ✅ PASS | cmake配置✓, 4头文件独立编译✓, 9/9测试通过 |
| 5 | 合成数据验证 | ✅ PASS | 100/100有效, 5模板各20 |
| 6 | Tokenizer 验证 | ⚠️ WARN | 特殊token稳定✓, 8字符窗口bug, 5/8往返通过 |
| 7 | Dataset 验证 | ❌ FAIL | test split 2x过大(20≠10), val⊂test潜在泄漏 |
| 8 | 现有测试套件 | ✅ PASS | Python 97/97, C++ 9/9 |

**总结**: 5 PASS, 2 WARN/PARTIAL, 1 FAIL。发现 3 个 bug（1 critical, 2 warning）。

---

## 1. Python CTM 前向验证 — ✅ PASS

**配置**: `CTMConfig(D=256, d_hidden=64, T_max=64, D_out=64, D_action=32, ...)`

**证据**:
```
CTMProverModel(D=256, d_hidden=64, T_max=64) 实例化成功
输入: token_ids shape = (2, 32)  [B=2, L=32 随机定理 token]
输出: tactic_logits shape = (2, 64, 128)  [B=2, T=64, D_out*2=128]
      final-tick slice = (2, 128) = (B, D_out*2)
      confidence shape = (2, 64)
      tick_used shape = (2,)
      post_acts shape = (2, 64, 256)
      synch_out shape = (2, 64, 64)
NaN count in tactic_logits = 0
参数量: ~1.85M (符合架构文档估计)
```

**说明**: 任务描述"输出形状 (B, n_out)"有歧义。实际输出为 **per-tick** logits `(B, T, D_out*2)`，而非单步 `(B, n_out)`。最终 tick 切片为 `(B, D_out*2) = (B, 128)`。这是 CTM 架构的设计特征（每个内部 tick 都产生预测），非 bug。

---

## 2. 同步矩阵验证 — ⚠️ PARTIAL

### 2a. 对称性 — ✅ PASS
同步矩阵存储的是**选定神经元对**的成对乘积 `z_i · z_j`。由于乘法可交换 (`z_i·z_j = z_j·z_i`)，每个 pair 的值天然对称。将 pair 值镜像填充到 D×D 矩阵后：
```
max |M - M^T| = 0.00e+00  (完全对称)
```

### 2b. 正半定性 (PSD) — ⚠️ 需要澄清
- **概念全矩阵 (init, 均匀 r)**: PASS。在初始化时所有 `r_ij` 相等，全 D×D EMA 矩阵是非负加权和的 rank-1 PSD 外积，故 PSD。
  ```
  uniform r=0.4737, T=5: min eigenvalue = -1.73e-07 ≈ 0  (PSD ✓)
  ```
- **稀疏子集填零为 D×D**: NOT PSD（min eig = -0.58）。这是**预期行为**：将 PSD 矩阵的某些 entry 置零一般不保持 PSD。实现存储的是稀疏向量，不是全矩阵。
- **per-pair 衰减 (训练后, 非均匀 r)**: NOT PSD（min eig = -0.15）。Per-pair `r_ij` 破坏了凸组合论证；Sakana CTM 论文**不声称**同步矩阵 PSD。

**结论**: "S[t] 对称正半定" 作为概念性全矩阵属性在 init 时成立；作为稀疏实现属性不成立。这不构成 bug，但任务描述应澄清。

### 2c. 递归更新 == 直接计算 — ✅ PASS
```
recursive vs direct over T=6 ticks: max |S_rec - S_dir| = 0.00e+00
```
EMA 递归 (`α_t = r·α_{t-1} + (1-r)·p_t`) 与闭式直接计算 (`α_t = Σ (1-r)·r^{t-k}·p_k`) 完全一致。

### 2d. ⚠️ BUG: 衰减初始化公式错误
**文件**: `python/ctm/sync_matrix.py:78-80`
```python
# 当前 (BUG):
init_val = -math.log(config.sync_decay_init)  # = -log(0.9) = 0.105
self.log_decay_out = nn.Parameter(torch.full((n_out_pairs,), init_val))
# 实际 r = exp(-softplus(0.105)) = exp(-0.747) = 0.4737  ≠ 0.9
```
**意图**: docstring 写 "Initialise so that r ≈ sync_decay_init" (0.9)。
**实际**: `r = exp(-softplus(log_decay))`，要使 `r=0.9`，需 `softplus(x) = -log(0.9) = 0.105`，即 `x = log(exp(0.105)-1) = -2.197`。
**影响**: 初始衰减率 ~0.474 而非 0.9，同步矩阵累积更短记忆。模型可通过训练纠正，但收敛可能变慢。
**修复**: `init_val = math.log(math.exp(-math.log(config.sync_decay_init)) - 1)` 即 `-2.197`。

**C++ 镜像同样有此 bug** (`cpp/ctm/src/sync_matrix.cpp:24`): `torch::full({n_out}, -std::log(config_.sync_decay_init))`。

---

## 3. 自适应停止验证 — ✅ PASS

**证据** (proto scale, `conf_threshold=0.95`):
```
tactic_logits: (4, 64, 128)  — T_actual=64 (全部 tick 运行)
tick_used: [64, 64, 64, 64]  — 全部 ≤ T_max=64  ✓
confidence range: [0.4646, 0.4646]  — ⊂ [0,1]  ✓
```
- `tick_used` 初始化为 `T_max`，仅在 `c_t > conf_threshold` 时更新为 `t+1 < T_max`，故恒有 `tick_used ≤ T_max`。
- `confidence` 来自 `Sigmoid` 输出，数学上 `∈ [0, 1]`。
- 未训练模型 confidence ~0.46 < 0.95，故运行全部 64 tick（符合预期）。
- `conf_threshold=0.0` 时在 tick 1 即停止（验证早停机制有效）。

---

## 4. C++ 编译验证 — ✅ PASS

### 4a. CMake 配置 — ✅ PASS
```bash
$ cmake /home/xieguiawu/Desktop/ML/Angriffskrieg -DCMAKE_BUILD_TYPE=Release
-- Found Torch: .../torch/lib/libtorch.so
-- Found OpenMP: TRUE (version 4.5)
-- Configuring done (10.1s)
-- Generating done (0.0s)
```
- `find_package(Torch REQUIRED)` 成功
- `FetchContent` 拉取 GoogleTest v1.14.0
- `add_subdirectory(cpp/ctm)` 正确链接

### 4b. 干净构建 — ✅ PASS
```bash
$ cmake --build . -j4
[100%] Built target ctm_core       # libctm_core.so
[100%] Built target test_nlm       # 可执行测试
```
3 个源文件 (`nlm.cpp`, `sync_matrix.cpp`, `ctm_core.cpp`) 全部编译通过。

### 4c. 头文件独立编译 — ✅ PASS
```bash
$ for hdr in ctm/config.h ctm/nlm.h ctm/sync_matrix.h ctm/ctm_core.h; do
    g++ -std=c++17 -fsyntax-only -Iinclude -I$TORCH_INC -I$TORCH_API test.cpp
  done
PASS  ctm/config.h      (compiled cleanly)
PASS  ctm/nlm.h         (compiled cleanly)
PASS  ctm/sync_matrix.h (compiled cleanly)
PASS  ctm/ctm_core.h    (compiled cleanly)
```
所有 4 个头文件可独立编译（`#pragma once` + 完整依赖声明）。

### 4d. C++ 测试 — ✅ PASS
```bash
$ ./test_nlm
[==========] 9 tests from 2 test suites ran. (5 ms total)
[  PASSED  ] 9 tests.   # SuperLinear×4 + NeuronLevelModel×5
```

---

## 5. 合成数据验证 — ✅ PASS

**证据**:
```python
generate_simple_theorems(100) → 100 pairs
有效 Lean 4 形状 (start="theorem ", end=":="): 100/100
模板覆盖: {'add_comm': 20, 'eq_reflexive': 20, 'eq_transitive': 20,
           'add_zero': 20, 'mul_one': 20}
全部 5 种模板出现: True
```
- 每个定理有唯一随机后缀（4 字符 alphanumeric），保证名称唯一。
- Round-robin cycling 保证 5 种模板均匀分布（n=100 → 每种 20 个）。
- 证明块至少含 1 个 tactic（`rfl` 到多行 `induction`）。

---

## 6. Tokenizer 验证 — ⚠️ WARN

### 6a. 特殊 token 稳定 — ✅ PASS
```
<|pad|>→0  <|bos|>→1  <|eos|>→2  <|unk|>→3  <|hole|>→4
```
特殊 token 索引在 builtin vocab 中固定为前 5 位。

### 6b. encode(decode(x)) == x (忽略空白) — ⚠️ PARTIAL
```
5/8 测试字符串通过往返 (忽略所有空白)
PASS: "theorem a : a = a := by rfl"
PASS: "simp"
PASS: "rw [h1, h2]"
PASS: "exact h1"
PASS: "intro a"
FAIL: "theorem eq_transitive_x1y2 ..."  (out-of-vocab 标识符 → unk → 丢失)
FAIL: "induction a with"               (10字符关键字, 8字符窗口无法匹配)
FAIL: "theorem add_comm_abcd ..."       (out-of-vocab 后缀 + 'induction')
```

### 6c. ⚠️ BUG: 8 字符匹配窗口限制
**文件**: `data/tokenizer.py:_split_and_append`
```python
for end in range(min(i + 8, len(word)), i, -1):  # 最长匹配 8 字符
    sub = word[i:end]
    if sub in vocab: ...
```
**影响**: 17 个关键字长度 >8 字符，**永远无法**作为单 token 匹配：
```
generalize, induction, injection, contradiction, constructor, nlinarith,
field_simp, positivity, dec_trivial, native_dec_trivial, assumption,
by_contra, noncomm_ring, library_search, all_goals, any_goals
```
其中 `induction` (10 字符) 在 5 个合成模板的 3 个中使用。

### 6d. 影响 — 合成数据 100% 往返失败
```
100/100 synthetic proofs have lossy round-trip
原因: 每个定理含唯一随机后缀 (out-of-vocab) + 3/5 模板用 'induction'
```

### 6e. BPE 路径 — 可用但需训练
HuggingFace `tokenizers` 库已安装，BPE 路径 (`_load_bpe`/`train`) 功能正常，但需在 mathlib4 语料上训练后才能保证精确往返。builtin lookup tokenizer 是 fallback，不保证精确往返。

**修复建议**:
1. 将 8 字符窗口提高到 20（覆盖最长关键字 `native_dec_trivial` = 18 字符）。
2. 或对 `induction` 等长关键字做特殊预分割。
3. 生产环境应训练 BPE tokenizer 替代 builtin。

---

## 7. Dataset 验证 — ❌ FAIL

### 7a. ❌ BUG (CRITICAL): test split 2x 过大
**文件**: `data/dataset.py:_generate_synthetic`
```python
cutoff = int(num_synthetic * train_ratio)  # = 80
if split == "train":
    return all_pairs[:cutoff]                                    # 80
elif split == "val":
    return all_pairs[cutoff : cutoff + (num_synthetic - cutoff) // 2]  # 80:90 = 10
else:  # test
    return all_pairs[cutoff:]                                    # 80:100 = 20  ← BUG
```
**实际 split 大小**: train=80, val=10, **test=20** (期望 10)。
**应为**: `return all_pairs[cutoff + (num_synthetic - cutoff) // 2:]` → `all_pairs[90:]` = 10。
**影响**: test set 是 val set 的 2 倍；若共享数据池则 val ⊂ test（数据泄漏）。

### 7b. ⚠️ BUG (WARNING): 数据池不共享，掩盖了泄漏
**文件**: `data/synthetic_proofs.py:_random_suffix` 使用全局 `random.choices`，而非 `ProofDataset` 的 seeded `rng`。
```python
def _random_suffix(length=4):
    return "".join(random.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=length))  # 全局 random
```
**后果**: 每次 `ProofDataset(split=...)` 调用都重新生成 100 个定理（不同随机后缀），train/val/test 来自**不同数据池**。
- 全局 random 重置时 (`random.seed(42)` before each call): val ⊂ test, **10 个重叠 statement = 数据泄漏**。
- 不重置时: 无重叠，但 splits 不是同一数据集的分区（train/val/test 各自从独立 100 样本池中切片）。

**验证**:
```python
# 全局 seed 重置 → 泄漏
random.seed(42); val_ds = ProofDataset(num_synthetic=100, split="val", seed=42)
random.seed(42); test_ds = ProofDataset(num_synthetic=100, split="test", seed=42)
val ∩ test = 10 statements  ← DATA LEAKAGE
val ⊂ test = True
```

### 7c. 批次形状 — ✅ PASS
```python
DataLoader(train_ds, batch_size=8)
batch["theorem_tokens"].shape = (8, 64)  ✓
batch["tactic_tokens"].shape  = (8, 64)  ✓
batch["attention_mask"].shape = (8, 64)  ✓
batch["labels"].shape         = (8, 64)  ✓
all dtype = torch.long  ✓
```

### 7d. Split 不相交性 — ✅ PASS (仅因数据池不同)
```python
# 默认调用 (无全局 seed 重置):
val ∩ test = 0  (不同随机后缀)
train ∩ val = 0, train ∩ test = 0
```
**警告**: 不相交性是随机后缀差异的副作用，非正确 split 逻辑的结果。修复 7a 后应显式保证同池分区。

### 7e. 修复建议
```python
# 修复 7a (test split):
else:  # test
    return all_pairs[cutoff + (num_synthetic - cutoff) // 2:]

# 修复 7b (共享数据池): 在 _generate_synthetic 中传入 rng 给 generate_simple_theorems,
# 或在模块级缓存生成的 all_pairs by (num_synthetic, seed)
```

---

## 8. 现有测试套件 — ✅ PASS

### 8a. Python pytest
```bash
$ PYTHONPATH=python:. python -m pytest tests/ -v
============================== 97 passed in 3.25s ==============================
```
- `tests/test_ctm_core.py`: 67 tests (SuperLinear, NLM, SyncMatrix, Synapse, CrossAttention, CoreLoop, ProverModel, Loss, FeatureEncoder, Integration)
- `tests/test_dataset.py`: 30 tests (SyntheticProofs, Tokenizer, ProofDataset)

### 8b. C++ GoogleTest
```bash
$ ./test_nlm
[==========] 9 tests from 2 test suites ran. (5 ms total)
[  PASSED  ] 9 tests.
```

**注意**: 现有测试套件**未覆盖**上述发现的 3 个 bug:
- 衰减初始化 r≠0.9 (无断言验证 r 的实际值)
- Tokenizer 8 字符窗口 (无测试用 `induction` 等长关键字)
- Dataset test split 2x (测试只断言 `len(ds) >= 0`，未验证精确大小)

---

## 残余风险 (Residual Risks)

1. **[CRITICAL] Dataset test split 2x + 潜在 val/test 泄漏** — 在全局 random 可预测时（如训练脚本中 `random.seed(...)` 后构造多个 split），val 数据会泄漏到 test，导致 test 指标虚高。**必须在训练前修复**。
2. **[WARNING] 衰减初始化 r≈0.474 而非 0.9** — 同步矩阵初始记忆窗口约为预期的一半。影响训练初期收敛速度，不阻断功能。C++ 镜像同样有此 bug。
3. **[WARNING] Tokenizer 8 字符窗口** — 17 个 Lean 关键字（含 `induction`）无法正确分词；100% 合成证明往返有损。生产训练前需修复或训练 BPE。
4. **[INFO] 同步矩阵 PSD 属性** — per-pair 衰减破坏全矩阵 PSD；Sakana 论文不保证 PSD。非 bug，但任务描述应澄清。
5. **[INFO] configs/default.yaml 与 CTMConfig 语义不一致** — YAML 中 `D=256` 指 "token embedding dim"，`d_hidden=512`，`n_out=2`；而 `CTMConfig` 中 `D=256` 指 "latent neurons"，`d_hidden=64`，`D_out=64`。YAML 似为旧 Mamba 配置，未被代码消费。建议同步或删除。
6. **[INFO] C++ CTMCore.forward 接受 `(B, d_input)` 外部输入**，不集成 CrossAttentionBridge（与 Python 版有架构差异）。C++ 版是简化核心循环，非完整镜像。

## 修复优先级

| 优先级 | Bug | 文件 | 修复 |
|--------|-----|------|------|
| P0 | Dataset test split 2x | `data/dataset.py:103` | `return all_pairs[cutoff + (num_synthetic - cutoff) // 2:]` |
| P0 | Dataset 数据池不共享 | `data/synthetic_proofs.py` + `data/dataset.py` | 传入 rng 或缓存 |
| P1 | 衰减初始化公式 | `python/ctm/sync_matrix.py:78` + `cpp/ctm/src/sync_matrix.cpp:24` | `init_val = log(exp(-log(r)) - 1)` |
| P1 | Tokenizer 8 字符窗口 | `data/tokenizer.py:_split_and_append` | 窗口提高到 20，或特殊处理长关键字 |
| P2 | configs/default.yaml 漂移 | `configs/default.yaml` | 同步 CTMConfig 语义或删除 |
