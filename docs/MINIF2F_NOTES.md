# MiniF2F 数据集接入调研

> 用于 CTM Prover (**Angriffskrieg**) 训练管道
> 日期: 2026-07-07
> 状态: 调研完成

---

## 1. 数据集概述

**MiniF2F** 是一个跨形式系统的奥林匹克数学基准测试集，包含来自 AMC、AIME、IMO 以及高中/本科数学竞赛的题目。

- **论文**: [MiniF2F: a cross-system benchmark for formal Olympiad-level mathematics](https://arxiv.org/abs/2109.00110)
- **当前原始仓库**: [facebookresearch/minif2f](https://github.com/facebookresearch/minif2f) (Lean 3)
- **原始仓库**: [openai/miniF2F](https://github.com/openai/miniF2F) (历史版本)
- **许可**: Apache 2.0 (Lean)

### 统计

| 形式系统 | Test | Valid |
|:--------:|:----:|:-----:|
| Lean 3   | 244  | 244   |
| Metamath | 244  | 244   |
| Isabelle | 244  | 244   |
| Hol Light| 165  | 165   |
| Informal | 244  | 244   |

---

## 2. 下载方式

### 方式 A: GitHub （Lean 3 原始版）

```bash
# 原始仓库 (295 MB, 包含所有形式系统)
git clone https://github.com/facebookresearch/minif2f.git

# 目录结构
minif2f/
├── lean/
│   ├── src/
│   │   ├── minif2f_import.lean   # 公共导入
│   │   ├── valid.lean             # 244 条验证题
│   │   └── test.lean              # 244 条测试题
│   └── scripts/
│       ├── mk_minif2f.sh          # 构建脚本
│       ├── simple_formatter.sh    # 格式化工具
│       └── lint_style.py          # 风格检查
├── isabelle/
├── hollight/
├── metamath/
└── informal/
```

### 方式 B: HuggingFace Datasets **（推荐 — Lean 4 格式）**

```bash
pip install datasets pyarrow
```

**推荐数据集**: [`cat-searcher/minif2f-lean4`](https://huggingface.co/datasets/cat-searcher/minif2f-lean4)

```python
from datasets import load_dataset

ds = load_dataset("cat-searcher/minif2f-lean4")
# ds["test"]      → 244 samples
# ds["validation"] → 244 samples

# 每行包含:
#   - id: str                  问题 ID
#   - split: str               "test" / "valid"
#   - formal_statement: str    Lean 4 定理 (以 := sorry 结尾)
#   - header: str              导入语句 + open
#   - informal_stmt: str       自然语言题面
#   - informal_proof: str      自然语言证明（部分有）
```

### 方式 C: DeepSeek-Prover-V1.5 JSONL（验证训练兼容）

**参考**: [deepseek-ai/DeepSeek-Prover-V1.5](https://github.com/deepseek-ai/DeepSeek-Prover-V1.5)

```bash
wget https://raw.githubusercontent.com/deepseek-ai/DeepSeek-Prover-V1.5/main/datasets/minif2f.jsonl
```

JSONL 每行格式：

```json
{
  "name": "amc12a_2019_p21",
  "split": "valid",
  "informal_prefix": "/-- ... -/\n",
  "formal_statement": "theorem ... := by\n",
  "goal": "z : ℂ\nh₀ : ...\n⊢ ...",
  "header": "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n"
}
```

### 方式 D: 其他 HuggingFace 版本

| 数据集 | 格式 | 说明 |
|--------|------|------|
| `HaimingW/miniF2F-lean4` | Parquet | Lean 4 格式备选 |
| `pkuAI4M/minif2f-lean4-normalized` | Parquet | 标准化格式 |
| `AI-MO/minif2f_test` | Parquet | IMO 子集 |
| `roozbeh-yz/miniF2F_v2` | Parquet | 带更多元数据 |

---

## 3. Lean 4 证明文件格式

### 3.1 原始 Lean 3 格式 (facebookresearch/minif2f/lean/src/valid.lean)

```lean4
/-
Copyright (c) 2021 OpenAI. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import minif2f_import

open_locale big_operators
open_locale real

theorem amc12a_2019_p21
  (z : ℂ)
  (h₀ : z = (1 + complex.I) / real.sqrt 2) :
  (∑ k in finset.Icc 1 12, (z^(k^2))) * (∑ k in finset.Icc 1 12, (1 / z^(k^2))) = 36 :=
begin
  sorry
end

theorem mathd_numbertheory_169 :
  nat.gcd 20! 200000 = 40000 :=
begin
  sorry
end
```

- 所有证明在 `begin ... end` 块中，未证位置为 `sorry`
- 部分已证题目包含完整 tactic 序列（约 10%）
- **不是 Lean 4 语法** — `open_locale`、`begin/end` 均为 Lean 3 风格

### 3.2 Lean 4 转换后格式 (cat-searcher/minif2f-lean4)

```lean4
import Mathlib.Algebra.BigOperators.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Data.Complex.Basic
import Mathlib.Data.Nat.Log
import Mathlib.Data.Complex.Exponential
import Mathlib.NumberTheory.Divisors
import Mathlib.Data.ZMod.Defs
import Mathlib.Data.ZMod.Basic
import Mathlib.Topology.Basic
import Mathlib.Data.Nat.Digits

open BigOperators
open Real
open Nat
open Topology

theorem amc12a_2019_p21
  (z : ℂ)
  (h₀ : z = (1 + Complex.I) / Real.sqrt 2) :
  (∑ k in Finset.Icc 1 12, (z^(k^2))) * (∑ k in Finset.Icc 1 12, (1 / z^(k^2))) = 36 := sorry
```

关键差异: `open_locale` → `open`, `begin/end` → `:=` + 缩进, `real.sqrt` → `Real.sqrt`

### 3.3 DeepSeek-Prover-V1.5 格式

---

## ⚠ 关键发现: 内置 Tokenizer 与 MiniF2F 不兼容

**实测结论**: 当前 CTMProofTokenizer 的内置词典 (仅 ~206 tokens) **无法处理 MiniF2F 定理**。

| 指标 | 数值 |
|------|------|
| 内置词典大小 | 206 tokens |
| 测试样本数 | 20 条 MiniF2F 定理 (带 header) |
| 平均 UNK token 数/样本 | **229.9/512** (45% 不可识别) |
| 完全可编码样本 | **0/20** |

**根本原因**:
1. MiniF2F 大量使用 Unicode 数学符号 (ℝ, ℂ, ℤ, ℕ, ∑, ∧, 等) — 不在内置词典
2. Mathlib4 标识符 (Finset.Icc, Real.sqrt, Complex.I, ZMod 等) — 未收录
3. Header 包含大量 import 路径 (Mathlib.Algebra.BigOperators.Basic) — 每个都是 UNK

**必须解决**: 在接入 MiniF2F 前先训练 BPE tokenizer（CTMProofTokenizer 已支持 .train() 方法）

```python
# 解决方案: 在 mathlib4 语料上训练 BPE tokenizer
tokenizer = CTMProofTokenizer()
tokenizer.train(
    corpus_path="path/to/mathlib4/**/*.lean",
    vocab_size=8192,  # 足够覆盖 mathlib4 词汇
)
tokenizer.save("data/bpe_tokenizer.json")
```

验证: BPE 应对 MiniF2F 的 UNK 率应 <1%


---
## 4. 当前 CTM Prover 数据管道

### 4.1 Tokenizer (`data/tokenizer.py`)

```
CTMProofTokenizer
├── 内置词典 (~530 tokens): 特殊标记 + Lean 4 关键字 + 标识符 + 操作符 + 数字
├── BPE 模式: 可通过 .train(corpus_path, vocab_size=8192) 在 mathlib4 语料上训练
├── encode(text) → (token_ids, attention_mask)
└── decode(ids) → str
```

### 4.2 Dataset (`data/dataset.py`)

```
ProofDataset
├── 数据来源: JSON/JSONL 文件 或 合成 (5 种模板)
├── 每样本: (theorem_statement, tactic_list)
├── tokenize → {
│     theorem_tokens: (L,),   # 定理语句 token IDs
│     tactic_tokens:  (T,),   # 策略序列 token IDs
│     attention_mask: (L,),   # 定理部分掩码
│     labels:         (T,),   # 下一个策略预测标签 (shifted)
│   }
└── 当前缺陷: 只支持战术序列，不接受 Lean 4 代码块
```

### 4.3 Training Script (`scripts/train.py`)

```python
# 当前使用随机合成数据（占位符）
input_ids = torch.randint(0, cfg.vocab_size, (n_samples, seq_len), device=device)
labels = torch.randint(0, cfg.vocab_size, (n_samples, seq_len), device=device)
```

---

## 5. 接入设计

### 5.1 总体架构

```
MiniF2F (HF Parquet)
       │
       ▼
MiniF2FProofDataset (新增)
  ┌─────────────────────┐
  │ 从 HF 加载           │
  │ formal_statement     │
  │ + header             │
  │ + (optional)         │
  │   informal_prefix    │
  └─────────┬───────────┘
            │ tokenize
            ▼
    CTMProofTokenizer.encode()
            │
            ▼
    CTM Prover 训练输入
    {theorem_tokens, ...}
```

### 5.2 新的 `MiniF2FDataset` 类设计

```python
# data/minif2f_dataset.py

from datasets import load_dataset
from torch.utils.data import Dataset
from typing import Optional, Dict, List
import torch

class MiniF2FDataset(Dataset):
    """MiniF2F 数据集封装 — 直接从 HuggingFace 加载 Lean 4 定理。

    每样本:
      - theorem_tokens:  (L,)  定理语句 + header 的 token IDs
      - attention_mask:  (L,)  填充掩码
      - problem_id:      str   问题 ID (用于验证)

    支持模式:
      1. theorem_only: 只编码 formal_statement (默认)
      2. with_header:   拼接 header + formal_statement (推荐)
      3. with_informal: 拼接 informal_prefix + formal_statement
    """

    MODELS = {
        "hf": "cat-searcher/minif2f-lean4",
        "jsonl": "minif2f.jsonl",  # DeepSeek 格式
    }

    def __init__(
        self,
        source: str = "hf",
        split: str = "validation",
        tokenizer=None,
        max_length: int = 512,
        mode: str = "with_header",
    ):
        if source == "hf":
            self._data = load_dataset("cat-searcher/minif2f-lean4", split=split)
        elif source == "jsonl":
            import json
            self._data = []
            with open("minif2f.jsonl") as f:
                for line in f:
                    obj = json.loads(line)
                    if obj["split"] == split:
                        self._data.append(obj)
        else:
            raise ValueError(f"Unknown source: {source}")

        self.tokenizer = tokenizer  # CTMProofTokenizer instance
        self.max_length = max_length
        self.mode = mode
        self._tokenized = [self._tokenize(s) for s in self._data]

    def _tokenize(self, sample) -> Dict[str, torch.Tensor]:
        """将一条 MiniF2F 样本编码为模型输入。"""
        if self.mode == "theorem_only":
            text = sample["formal_statement"]
        elif self.mode == "with_header":
            text = sample.get("header", "") + "\n\n" + sample["formal_statement"]
        elif self.mode == "with_informal":
            prefix = sample.get("informal_prefix", sample.get("informal_stmt", ""))
            text = prefix + "\n" + sample["formal_statement"]
        else:
            text = sample["formal_statement"]

        ids, mask = self.tokenizer.encode(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            pad_to_max=True,
        )
        return {
            "theorem_tokens": ids,
            "attention_mask": mask,
            "problem_id": sample.get("id", sample.get("name", "unknown")),
        }

    def __len__(self):
        return len(self._tokenized)

    def __getitem__(self, idx):
        return self._tokenized[idx]
```

### 5.3 训练脚本集成

```python
# 在 scripts/train.py 中替换合成数据:

from data.minif2f_dataset import MiniF2FDataset

# 加载 MiniF2F
train_dataset = MiniF2FDataset(
    source="hf",
    split="validation",  # MiniF2F 没有标准 train split
    tokenizer=model.tokenizer,
    max_length=config["tokenizer"]["max_length"],
    mode="with_header",
)

dataloader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    collate_fn=collate_proof_samples,  # 处理不同长度的填充分批
)
```

### 5.4 数据预处理脚本

```python
# scripts/prepare_minif2f.py
"""下载并缓存 MiniF2F 数据集，构建 JSONL 训练格式。"""

import json
from datasets import load_dataset


def convert_hf_to_jsonl(split: str = "validation", output: str = "data/minif2f.jsonl"):
    ds = load_dataset("cat-searcher/minif2f-lean4", split=split)
    with open(output, "w") as f:
        for sample in ds:
            # 构建与 DeepSeek-Prover 兼容的输出
            record = {
                "name": sample["id"],
                "split": "valid" if split == "validation" else "test",
                "formal_statement": sample["formal_statement"],
                "header": sample["header"],
                "informal_stmt": sample.get("informal_stmt", ""),
                "informal_proof": sample.get("informal_proof", ""),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"已转换 {len(ds)} 条 {split} 样本到 {output}")


def proofnet_conversion():
    """ProofNet 数据集（DeepSeek-Prover 的训练集）下载参考。"""
    # ProofNet 位于 DeepSeek-Prover-V1.5 仓库:
    # https://github.com/deepseek-ai/DeepSeek-Prover-V1.5/blob/main/datasets/proofnet.jsonl
    # 格式同上，包含更多本科数学题，适合作为训练集
    pass
```

### 5.5 依赖安装

```bash
# 新增依赖
pip install datasets>=2.14 pyarrow>=14.0
```

---

## 6. DeepSeek-Prover 数据格式参考

### 6.1 JSONL 每行结构

| 字段 | 类型 | 说明 | CTM 使用 |
|------|------|------|----------|
| `name` | str | 问题 ID | problem_id |
| `split` | str | `"valid"` / `"test"` | 数据集划分 |
| `informal_prefix` | str | 自然语言题面 (Lean 注释 `/- ... -/`) | 可选 NL 条件 |
| `formal_statement` | str | 定理声明 (`:= by` 结尾) | 主要编码目标 |
| `goal` | str | 当前目标状态 (人类可读) | 调试/可视化 |
| `header` | str | import + open + set_option | 编码上下文 |

### 6.2 特点

- `formal_statement` 以 `:= by` 结尾（不是 `:= sorry`），明确告知模型需要填充证明
- 使用 `import Mathlib`（单个导入，不是精细导入）简化 tokenization
- `header` 包含 `set_option maxHeartbeats 0` 禁用 Lean 服务端超时
- DeepSeek 在工作时还会发送 `Aesop` 自动策略包作为辅证工具

### 6.3 Lean 4 验证接口（参考）

```python
# 来自 DeepSeek-Prover-V1.5 prover/lean/verifier.py
# 使用 lean --repl 交互式验证
command = {
    "cmd": code,        # 完整 Lean 4 代码
    "allTactics": True,
    "ast": True,
    "tactics": True,
}

# 启动 lake exe repl 子进程，验证代码
# 返回: {pass, complete, sorries, errors, tactics, ...}
```

---

## 7. 验证与测试

### 7.1 验证步骤

1. **下载并检查数据完整性** — 验证 244 valid + 244 test
2. **tokenize 一致性** — 确保所有 488 条定理均可被 tokenizer 编码（无 OOV 异常）
3. **格式验证** — 检查 formal_statement 是否以 `:=` 结尾，header 是否包含必要 import
4. **过拟合测试** — 用 single batch 在 CTM Prover 上过拟合验证 loss 能否降到 0

### 7.2 残差风险

| 风险 | 描述 | 缓解措施 |
|------|------|----------|
| 无标准 train split | MiniF2F 只提供 valid/test，无训练集 | 从 valid 中划分 80% train / 20% dev，或使用 ProofNet 做训练 |
| Theorem 长度超出 max_length | 部分复数代数问题定理较长 (256+ tokens) | 动态 max_length；截断 header 部分 |
| Lean 4 语法兼容性 | `cat-searcher/minif2f-lean4` 经过自动转换，可能有不兼容处 | 抽样检查每条定理的语法完整性 |
| 无 ground-truth tactic 序列 | 当前 CTM 训练需要 tactic 标签，但 MiniF2F 提供的是 `:= sorry` 状态 | 修改训练目标：从 next-tactic prediction 改为 next-token prediction (Causal LM) |
| 当前模型 vocab=500，MiniF2F 的数学符号多 | 复合数学符号（如 `∑`、`ℂ`）可能不在内置词典中 | 切换到 BPE tokenizer（在 mathlib4 语料上训练 vocab_size=8192） |
| Lean 4 repl 验证器集成 | CTM 当前无 Lean 验证组件 | 未来集成 `lake exe repl` |

---

## 8. 下一步行动（推荐顺序）

1. **训练 BPE Tokenizer** — 在 mathlib4 语料上训练 vocab_size=8192 的 BPE tokenizer (**阻塞项**，内置 206-token 词典无法处理 MiniF2F)
2. **安装依赖** — `pip install datasets pyarrow`
3. **运行预处理** — `python scripts/prepare_minif2f.py`（下载并缓存）
4. **验证 tokenizer** — 确认 BPE tokenizer 在 MiniF2F 上 UNK 率 <1%
5. **实现 MiniF2FDataset** — 替换当前合成数据
6. **调整训练目标** — 从 next-tactic prediction → Causal LM (next-token prediction)
7. **训练小规模原型** — 超参数: `D=256, T_max=64, batch=4, lr=5e-5`
8. **集成 Lean 验证器** — 将 `lake exe repl` 集成到验证循环

---

## 附录 A: 关键代码路径

| 文件 | 作用 | 修改状态 |
|------|------|----------|
| `data/tokenizer.py` | Lean 4 tokenizer | **需训练 BPE**: 内置词典无法处理 MiniF2F → 需要 mathlib4 BPE |
| `data/dataset.py` | 现有合成数据 Dataset | **扩展**：添加 MiniF2F 加载模式 |
| `data/minif2f_dataset.py` | **新文件** — MiniF2F 专用 Dataset | **需创建** |
| `scripts/train.py` | 训练启动器 | **需修改**：替换合成数据 |
| `scripts/prepare_minif2f.py` | **新文件** — 数据预处理 | **需创建** |
| `configs/default.yaml` | 配置 | **需更新**：添加 max_length、数据源路径 |

## 附录 B: 数据格式对比

```
=== CTM Prover 当前格式 (合成) ===
(theorem_text, tactic_list)
"theorem add_comm_abcd (a b : Nat) : a + b = b + a :="
["induction a with", "| zero =>", "  simp", "| succ a ih =>", "  simp [ih]"]

=== MiniF2F (cat-searcher/lean4) ===
{"formal_statement": "theorem ... := sorry",
 "header": "import Mathlib...",
 "informal_stmt": "Solve for $a$: ..."}

=== DeepSeek-Prover 格式 ===
{"formal_statement": "theorem ... := by",
 "header": "import Mathlib\nimport Aesop...",
 "informal_prefix": "/-- ... -/\n",
 "goal": "x y : ℤ\nh₀ : ...\n⊢ ..."}
```

## 附录 C: 资源参考

- [facebookresearch/minif2f](https://github.com/facebookresearch/minif2f) — 原始 Lean 3 仓库
- [openai/miniF2F](https://github.com/openai/miniF2F) — 原始 OpenAI 仓库
- [cat-searcher/minif2f-lean4 (HF)](https://huggingface.co/datasets/cat-searcher/minif2f-lean4) — Lean 4 版（推荐）
- [deepseek-ai/DeepSeek-Prover-V1.5](https://github.com/deepseek-ai/DeepSeek-Prover-V1.5) — JSONL 格式参考
- [Mathlib4](https://github.com/leanprover-community/mathlib4) — 用于训练 BPE tokenizer 的语料库
- [Lean 4 repl](https://github.com/leanprover-community/lean4-cli) — 交互式验证接口
