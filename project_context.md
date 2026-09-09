# Angriffskrieg — 专精形式化推理证明模型项目上下文

> 将形式化定理证明（Lean 4）与 CTM 架构、多语言 C/C++ 训练基础设施、神经符号损失函数相结合的实验性研究项目。

---

## 项目起源与演进

### 初始构想
建立一个**不学习自然语言、专精于形式化推理证明**的模型。核心思路：
- 使用 Mamba (SSM) 作为基础架构
- 通过 Lean 4 作为形式化通信语言
- 用 Judea Pearl 因果形式化 + 统计学手段在矩阵中计算损失
- 使用时序逻辑、模态逻辑作为辅助损失
- 以通识为代价换形式化推理效率

### 架构演化
1. **Mamba (SSM)** → 初始代码库 Burgerkrieg 的 C++ 从零实现
2. **Transformer** → 基于已读论文（DeepSeek-Prover 系列、LongCat-Flash-Prover）的实证性能考量
3. **CTM (Continuous Thought Machine)** → Sakana AI 的 NeurIPS 2025 新架构，内部时间维度天然映射到证明步骤

### 当前架构：CTM + 神经符号损失

| 组件 | 选择 | 理由 |
|------|------|------|
| 基础架构 | CTM (Sakana AI, NeurIPS 2025) | 内部 tick = 证明步骤，同步矩阵 = 证明状态，自适应计算 |
| 训练核心 | C++ (GGML/LibTorch) | 无 GIL、GPU 内核优化、Lean 4 C FFI 直连 |
| 编排层 | Python (HuggingFace + IPC) | 模型发现、数据准备、奖励评分 |
| Lean 4 集成 | C FFI (`lean.h`) | 零子进程开销，嵌入为共享库 |
| 教师模型 | DeepSeek-Prover-V2-671B / LongCat-Flash-Prover | Python rollouts → C++ 学生训练 |

---

## 核心技术调研结果

### 语言生态评估

| 语言 | ML训练 | Lean 4 FFI | 模型加载 | 成熟度 |
|------|--------|-----------|---------|--------|
| Python | ⭐⭐⭐⭐⭐ (PyTorch/HF) | ⭐⭐⭐⭐⭐ (leanclient) | ⭐⭐⭐⭐⭐ | 不可替代用于编排 |
| C++ (llama.cpp) | ⭐⭐⭐⭐ (QLoRA+GRPO) | ⭐⭐⭐ (lean.h) | ⭐⭐⭐ (GGUF) | 训练核心首选 |
| C++ (LibTorch) | ⭐⭐⭐⭐⭐ (完整) | ⭐⭐⭐ (lean.h) | ⭐⭐ (手动) | 全参数微调备选 |
| Rust | ⭐⭐⭐ (Burn/Candle) | ⭐⭐⭐⭐ (leo3) | ⭐⭐⭐ | 长期迁移目标 |

**结论**：Python 不可替代用于模型发现和编排。C++ (llama.cpp GGML) 是最佳训练核心。混合架构是最务实路径。

### CTM (Continuous Thought Machine)

- **论文**：Sakana AI, NeurIPS 2025 spotlight, arXiv:2505.05522
- **代码**：GitHub SakanaAI/continuous-thought-machines (1.9K stars, Apache 2.0)
- **语言**：Python/PyTorch only — **无 C++ 实现**
- **核心创新**：
  1. 神经元级模型 (NLM)：每个神经元是私有 MLP，处理自身历史
  2. 同步矩阵作为表示：成对神经元时间相关性编码信息
  3. 内部时间维度：与数据解耦的"思考"时间轴
- **对证明搜索的理论优势**：内部 tick = 证明步骤，自适应计算 = 证明长度灵活分配
- **当前局限**：研究阶段、无 LLM 规模训练、无 C++ 内核、准确率落后于 Transformer SOTA

### NL 预训练必要性分析

- **反证据**：FormalMATH (2025) 发现 NL 引导在纯形式验证中可能引入噪声
- **涌现证据**：Transformer 可从纯符号数据中发展推理能力（三阶段：记忆→泛化→跨分布泛化）
- **真正瓶颈**：形式数据稀缺（~10⁵ vs 10⁹ 规模），而非 NL 必要性
- **CTM 特异性**：基于同步的表示可能比 Transformer 注意力模式更少依赖语义 token 嵌入

### 模态逻辑与因果逻辑的理论力量

- **模态逻辑**：□/◇ 可嵌入依赖类型论，Lean 4 已有 ProofChecker (bimodal) 实现。是依赖积的**重新描述**，非新证明论力量。价值在工程层面（作为训练信号的归纳偏置）。
- **因果逻辑 (Pearl)**：do-calculus 可通过拓扑斯理论嵌入类型论。但证明步骤间的关系是确定性的（验证器算法），不是 Pearl 意义上的因果关系。价值在**元理论**（归因、反事实），非证明论。

---

## 损失函数体系

### 层级结构

```
L_total = L_CE                                  # 交叉熵（基础）
        + α_modal · L_modal                     # 模态逻辑约束（torchmodal）
        + α_temporal · L_temporal               # 时序逻辑约束（DTL/DeepLTL）
        + α_causal · L_causal                   # Pearl 因果约束（NCMs/IIT）
        + α_sync · L_sync                       # CTM 同步正则化（专属）
        + α_ns · L_neuro-symbolic               # 神经符号约束（LTN/DL2/SemLoss）
```

### 同步正则化（CTM 专属）
- **熵损失**：防止同步矩阵退化（过均匀或过退化）
- **时序平滑损失**：惩罚 tick 间同步突变
- **稀疏损失**：鼓励每个 tick 仅有少量神经元对强同步

### 神经符号损失框架

| 框架 | 逻辑 | 可微性 | 量化 | 实现 |
|------|------|--------|------|------|
| **LTN** | 一阶 + 模糊语义 | ✅ t-norms | ✅ pMean | Python/LTNtorch |
| **DL2** | 一阶(数值) + 精确 | ✅ a.e. | ❌(需手实例化) | Python/eth-sri |
| **SemLoss** | 命题 + 精确概率 | ✅ WMC | ❌ | Python/PySDD |

**推荐**：DL2（精确损失，处理浮点同步矩阵）为主，LTN（量化证明公理）为辅。

---

## 关键研究缺口

1. **CTM LLM 规模训练**：从未有人做过，完全未知领域
2. **零 NL 消融实验**：从零纯 Lean 4 训练 vs NL 预训练 — 文献中的空白
3. **神经符号损失用于定理证明**：无现成系统 — 需自建 DL2 风格 C++ 内核
4. **CTM 同步矩阵可视化**：可解释的证明推理过程 — 潜在研究贡献

---

## 当前文件结构

```
/home/xieguiawu/Desktop/ML/
├── Burgerkrieg/                    # 原始 Mamba C++ 项目
│   ├── src/                        # Matrix 类 + Mamba 骨架
│   ├── include/                    # 头文件
│   ├── DeepSeek-Prover*/           # 参考论文（中译）
│   ├── LongCat-Flash-Prover/       # 参考论文（中译）
│   └── RNN行动指南.md              # Mamba 实现指南
│
├── Angriffskrieg/                  # 正式行动计划
│   ├── prover_guide.tex            # LaTeX 行动指南（990行）
│   └── prover_guide.pdf            # 编译输出（145 KB）
│
└── angriffskrieg/                  # 项目上下文
    └── project_context.md          # 本文件
```

## 文档版本

- **prover_guide.pdf**：CTM 为基础、C/C++ 优先、多语言架构的完整行动指南
  - Phase 1a: 复现 Sakana CTM (Python)
  - Phase 1b: GGML NLM + 同步矩阵 CUDA 内核 (C++)
  - Phase 2: 多语言 IPC 桥梁 + Lean 4 C FFI
  - Phase 3: 蒸馏训练（Transformer 教师 → CTM 学生）
  - Phase 4: 自定义损失（模态/时序/因果/同步/神经符号）
  - Phase 5: 训练循环与评估
  - Phase 6: Rust 替代方案
  - Phase 7: CTM 高级方向（自适应证明搜索、同步可视化）

---

*最后更新：2026-05*
