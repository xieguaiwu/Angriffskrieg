# HANDOVER — Angriffskrieg CTM Prover

> **文档日期**: 2026-07-12 (revised based on Momus REVIEW_R2)
> **交接范围**: Ralph Loop 1/25 → Loop 2/25
> **项目状态**: Goedel SFT-v2 训练运行中 (epoch 8/200, val_loss 过拟合中); Leandojo 10K 训练已于 2026-07-12 21:25 停止

---

## 1. 项目概要

**Continuous Thought Machine (CTM, Sakana 2025)** 用于 **Lean 4 形式化定理证明** — 一个基于神经元级循环同步架构的定理证明系统，含 Python (PyTorch) 原型 + C++ (LibTorch) 训练核心。

---

## 2. 当前状态 (2026-07-12, 实测)

### Ralph Loop 1/25 — 实现完成，但训练管线需要大幅改进 ✅ / ⚠️

从零到全栈原型，覆盖所有既定目标。但 **Momus 评审 (REVIEW_R2) 发现多项系统性失真**：训练已死而文档声称运行中、数据严重欠采、损失函数存在 padding 泄漏。

| 阶段 | 产出 | 状态 |
|------|------|------|
| **Train 原型** | V1 (标准 CTM) + V2 (架构改进) 完整 PyTorch 实现，含训练脚本 | ✅ |
| **Phase 1b C++** | C++ LibTorch 镜像，26 测试通过 | ✅ |
| **数据接入** | 合成数据生成器 + MiniF2F loader + Leandojo loader + BPE tokenizer + **Goedel loader** | ✅ |
| **BPE Tokenizer** | vocab=8192, UNK rate=0.0%, 保存在 `data/bpe_leandojo_8192.json` | ✅ |
| **Leandojo 10K 预 tokenize** | 训练集 10K + 验证集 4.3K, 保存为 `.pt` 文件 | ✅ |
| **Goedel 全量缓存** | **25 GB / 1.7M 样本** (HF 缓存已在服务器) | ✅ |
| **Goedel 5K 预 tokenize** | 5K train / 1K val | ✅ |
| **V1 Leandojo 训练** | ~~epoch 3/200, val_loss=0.7615↓~~ → **已死** (无进程, 日志冻结于 batch 550/625) | ❌ **已停止** |
| **Goedel SFT-v2 训练** | epoch 8/200, val_loss 自 epoch 2 后持续上升 (过拟合) | ⚠️ **运行中但过拟合** |

### 2.1 测试覆盖

| 测试套件 | 数量 | 状态 |
|----------|------|------|
| Python pytest | **141** | ✅ 隔离运行全部通过 (并发训练时 1 flaky FAIL) |
| C++ GoogleTest | **26** | ✅ 全部通过 (17.49s) |
| **总测试** | **167** | **✅** |

> Python 测试数从 Loop 1 初始的 114 增至 141。注意：训练并发时存在 1 个 flaky failure (test_ctm_core.py 区间)，需隔离环境运行。

### 2.2 训练运行状态 (实测)

| 训练 | GPU | Config | Epoch | 关键指标 | 状态 |
|------|-----|--------|-------|----------|------|
| **Goedel SFT-v2** | **双卡 DataParallel** (PID 33543) | BPE 8192, batch=16, LR=1e-4, 200 epochs | **8/200** (持续) | val_loss: 1.32→1.96↑ (自 epoch 2 上升), **过拟合** | ⚠️ **运行中，需干预** |
| V1 Leandojo 10K | ~~GPU 0~~ | BPE 8192, batch=16, LR=1e-4, 200 epochs | ~~17/200 (死前最高)~~ | val_loss 1.27→1.56↑ (同样过拟合趋势) | ❌ **已死，日志冻结 21:25** |
| V2 Leandojo | GPU 1 (空闲) | — | — | 初始化失败多次 | ❌ 阻塞 (vocab=1000 vs BPE 8192 不匹配) |
| V1 合成数据 (旧) | — | 已完成 | — | — | ✅ |

**Goedel 训练详细指标 (实测 metrics_goedel.jsonl):**

| Epoch | train_loss | val_loss | val_ce | val_conf |
|-------|-----------|----------|--------|----------|
| 1 | 2.578 | **4.800** | 4.590 | 0.210 |
| 2 | 2.486 | **1.323** (最佳) | 1.096 | 0.227 |
| 3 | 1.829 | 1.648 | 1.496 | 0.152 |
| 4 | 2.042 | 1.681 | 1.547 | 0.133 |
| 5 | 1.916 | **1.960** | 1.752 | 0.207 |
| 6+ | — | 持续上升 | — | — |

> **趋势**: val_loss 自 epoch 2 后持续上升，过拟合明显。最佳检查点停在 epoch 2。

### 2.3 GPU / 资源 (实测)

| 资源 | 实测 | 问题 |
|------|------|------|
| GPU 0 | 7% util, 961 MiB / 10 GB | **利用率极低** |
| GPU 1 | 8% util, 773 MiB / 10 GB | **利用率极低** |
| 进程 | Goedel (DataParallel) 占用双卡 | model=2.65M 对 GPU 过小 |
| 磁盘 | 134G/196G, 62G 空闲 | 检查点膨胀 (723MB) |
| CPU | load 1.93 | 正常 |

### 2.4 检查点

| 文件 | 大小 | 说明 |
|------|------|------|
| `checkpoints/best_model_goedel.pt` | **30 MB** | Goedel SFT-v2, val_loss=1.323 (epoch 2) — **当前最优** |
| `checkpoints/best_model_leandojo.pt` | 31 MB | Leandojo 10K, val_loss=??? (epoch 16, 已死) |
| `checkpoints/best_model.pt` | 13 MB | V1, 合成数据 (旧) |
| `checkpoints/v2/` | 空 | V2 检查点目录 |
| 各 epoch 中间检查点 | ~723MB 合计 | 多个 epoch 中间文件，命名冲突，需清理 |

---

## 3. 项目结构

```
angriffskrieg/
├── python/ctm/                    # PyTorch 实现 (10 基础 + 4 V2 模块)
│   ├── config.py / v2_config.py
│   ├── nlm.py                     # NeuronLevelModel + SuperLinear
│   ├── sync_matrix.py             # SynchronizationMatrix (EMA)
│   ├── synapse.py                 # SynapseModel
│   ├── cross_attn.py              # CrossAttentionBridge
│   ├── feature_encoder.py / v2_feature_encoder.py
│   ├── core_loop.py / v2_core_loop.py
│   ├── loss.py                    # Two-tick selection loss (Eq.11) — ⚠️ docstring lambda_conf=0.1 过时
│   ├── prover_model.py / v2_prover_model.py
│
├── cpp/ctm/                       # C++ LibTorch 镜像 (~30% 覆盖)
│   ├── include/ctm/               # 9 个头文件
│   └── src/                       # 实现 + tests/ (GoogleTest, 26 tests)
│
├── data/                          # 数据管道
│   ├── tokenizer.py               # CTMProofTokenizer — BPE / 内置回退
│   ├── synthetic_proofs.py        # 5 模板合成证明生成器
│   ├── dataset.py                 # ProofDataset (PyTorch Dataset)
│   ├── leandojo_loader.py         # Leandojo benchmark (~250K tactic-state 对)
│   ├── minif2f_loader.py          # MiniF2F loader (488 定理)
│   ├── bpe_leandojo_8192.json     # ✅ BPE tokenizer (vocab=8192, 558 KB)
│   ├── leandojo_10k.pt            # ✅ 预 tokenize 训练集 (243 MB)
│   └── leandojo_val_4k.pt         # ✅ 预 tokenize 验证集 (104 MB)
│
├── scripts/                       # 训练脚本
│   ├── train.py                   # V1 训练 (合成数据/MiniF2F)
│   ├── train_v2.py                # V2 训练
│   ├── train_leandojo.py          # V1 Leandojo + BPE 训练脚本
│   ├── train_goedel.py            # Goedel SFT-v2 训练脚本 ⬅️ **当前活跃**
│   ├── prep_goedel.py             # Goedel 预 tokenize 脚本
│   ├── pre_tokenize_leandojo.py   # Leandojo 预 tokenize
│   └── train_remote.sh            # 远程管理 (已更新为服务器 <SERVER_IP_REDACTED>:10924)
│
├── tests/                         # Python 测试 (141 tests)
├── configs/                       # YAML 配置
│   ├── default.yaml               # V1 baseline (vocab 500, 100 epochs)
│   ├── default_v1_continue.yaml   # V1 extended (vocab 1000, 2000 samples, 200 epochs)
│   └── v2_default.yaml            # V2 config (vocab 1000, 200 epochs)
├── checkpoints/                   # 训练好的模型 (723MB, 需清理)
├── logs/                          # 训练日志
├── docs/                          # 文档
│   ├── ARCHITECTURE.md            # 全架构规格 (1837 行)
│   ├── HANDOVER.md                # ← 本文档
│   ├── REVIEW_R1.md               # 代码审查发现
│   ├── REVIEW_R2.md               # Momus 项目状态评审 (2026-07-12) ⚠️ **必读**
│   ├── VALIDATION_R1.md           # 集成验证报告
│   └── ...
└── prover_guide.tex / .pdf        # LaTeX 项目指南
```

---

## 4. 服务器命令

### 最终服务器 (唯一活跃)

| 参数 | 值 |
|------|------|
| 地址 | `root@<SERVER_IP_REDACTED> -p 10924` |
| 密码 | `<your-password>` |
| GPU | **2× RTX 3080** (各 10 GB) |
| CPU | 16 核 AMD EPYC |
| RAM | 31 GB |
| 磁盘 | **62 GB 空闲** (总计 196 GB, 已用 134 GB) |
| 项目路径 | `/root/Angriffskrieg/` |
| C++ | **已构建, 26/26 测试通过** |

> ⚠️ 旧服务器 `<SERVER_IP_REDACTED>:25916` (<REDACTED>) 和 `<SERVER_IP_REDACTED>:14932` (<REDACTED>) **均已断连**。全部工作已迁移到新服务器 `<SERVER_IP_REDACTED>:10924`。

```bash
# SSH 连接
sshpass -p '<your-password>' ssh root@<SERVER_IP_REDACTED> -p 10924

# 查看活跃训练 (Goedel SFT-v2)
tmux attach -t ctm-train-goedel

# 查看 Leandojo (已死, 无会话)
tmux attach -t ctm-train          # ❌ 此会话已消失

# 训练日志
tail -f /root/Angriffskrieg/logs/train_goedel.log

# GPU 状态
nvidia-smi

# 磁盘
df -h /

# 远程测试 (停训练后运行)
cd /root/Angriffskrieg && PYTHONPATH=python python -m pytest tests/ -q

# 同步代码
./scripts/train_remote.sh sync
```

### `train_remote.sh` 用法

```bash
./scripts/train_remote.sh sync      # 同步代码
./scripts/train_remote.sh test      # 远程运行所有测试 (Python + C++)
./scripts/train_remote.sh gpu       # GPU 状态
./scripts/train_remote.sh train     # 启动训练 (V1 Leandojo) — 当前需改为 Goedel
./scripts/train_remote.sh train-v2  # V2 训练
./scripts/train_remote.sh watch     # V1 日志跟进
./scripts/train_remote.sh status    # 完整状态
```

### 环境变量覆盖

```bash
SSH_HOST="root@other-server" SSH_PORT=2222 SSH_PASS="other-pass" ./scripts/train_remote.sh sync
```

---

## 5. 数据源对比

| 数据 | 样本数 | Vocab | UNK 率 | 状态 |
|------|--------|-------|--------|------|
| **合成 5 模板** | 400–2000 | 206 (内置) | 0% | ✅ 已训练 (旧 best_model.pt) |
| **MiniF2F** | 488 定理 | — | — | 📋 Loader 就绪, 未生产验证 |
| **Leandojo 10K (预 tokenize)** | 10K train / 4.3K val | BPE 8192 | 0.0% | ❌ **训练已死** |
| **Leandojo 全量** | 250K | BPE 8192 | 0.0% | ⏳ 待流式 DataLoader 实现 |
| **Goedel SFT-v2 (HF 缓存)** | **全量 1.7M** (25 GB, 41 arrow 文件) | BPE 8192 | 0.0% | ✅ **已在服务器, 待利用** |
| **Goedel 5K (预 tokenize)** | **5K / 1.7M (0.3%)** | BPE 8192 | 0.0% | ⚠️ **严重欠采样 → 过拟合** |

### BPE Tokenizer 详情

| 属性 | 值 |
|------|------|
| 训练数据 | Leandojo 50K 文本 |
| 词汇量 | **vocab=8192** |
| UNK 率 | **0.0%** (完全覆盖) |
| 文件 | `data/bpe_leandojo_8192.json` (558 KB) |
| 自动加载 | ✅ 训练脚本自动检测并加载 |

### 关键数据问题 (Momus)

- **Goedel 训练仅用 5K / 1.7M 样本**: `prep_goedel.py` 默认 `--max-samples 5000`，物化为 `goedel_5k.pt` (34MB)。2.65M 参数 / 4K 训练样本 = **662 参数/样本** → 严重过参数化。
- **全量 25GB 缓存已在服务器**: HuggingFace 缓存包含全部 1.7M 样本 (41 arrow 文件)，但预处理脚本物化后仅保留 5K。
- **修复方向**: 短期扩至 50K~200K；中期实现 HF 流式 `IterableDataset` (不物化)。

---

## 6. V1 vs V2 架构

| 版本 | 参数 | 说明 |
|------|------|------|
| **V1** (标准 CTM) | **2.65M** (vocab=8192, D=256) | Sakana 基线: FeatureEncoder + CrossAttention + SynapseModel + NLM + SyncMatrix + conf_head |
| **V2** (改进版) | ~1.25M (vocab=1000) | V1 + Transformer-XL 片段递归 + GRU 门控 + Universal 残差 |

V2 三项改进:
- **Transformer-XL 片段递归** — 缓存历史 KV 片段, 支持长定理上下文
- **Universal Transformer 残差连接** — tick 间残差连接, 加深传播深度
- **GRU 门控更新** — 残差连接的门控更新, 稳定深循环

### V2 当前状态

❌ **V2 Leandojo 训练多次初始化失败** — GPU 1 上启动 5+ 次但未进入训练循环。根因: 配置 (vocab=1000) 与 BPE 8192 不匹配。需修复兼容性。

### ⚠️ 架构问题 (Momus W2)

当前 CTM ticks 被误用作序列位置 — 模型非自回归地并行预测所有 token，各 tick 不依赖已生成的前序 token。对于证明生成 (每个 tactic 依赖前一证明状态) 不合适。

- `prover_model.py` 返回 `tactic_logits (B, T, vocab)`;
- `train_goedel.py` 截断 `labels[:, :T]` → tick t 预测证明的第 t 个 token;
- `loss.py` two-tick selection: 每个 batch 仅选 2 个 tick 平均损失 → **T=64 中仅 2 个位置贡献梯度**，梯度信号极弱。

**修复方向**: 全位置 CE + 自回归 teacher forcing，或在 ARCHITECTURE.md 明确论证此设计选择。

---

## 7. 损失函数

### Two-Tick Selection Loss (Sakana Eq.11)

```
1. 每个 tick 交叉熵:          L_t = CE(y^t, target)
2. 每个 tick 置信度:        C_t = 1 − entropy(softmax(y^t)) / log(V)
3. 选择两个 tick:
     t1 = argmin(L)   (最佳预测)
     t2 = argmax(C)   (最确信)
4. main_loss = (L_{t1} + L_{t2}) / 2
```

### 损失组成

```python
LAMBDA_CONF = 1.0      # ⚠️ docstring 仍称 0.1 (过时)
conf_loss = BCE(conf_head_logits, correct_mask)
total_loss = main_loss + LAMBDA_CONF * conf_loss
```

### ⚠️ Padding 泄漏 (Momus B4)

- `tokenizer.py` SPECIALS[0]=`"<|pad|>"` → `pad_token_id = 0`
- `prep_goedel.py:99` 标签 padding 填入 `pad_id`(=0)
- `loss.py:32` `ignore_index=-100` — **仅屏蔽 -100, 不屏蔽 pad(0)**
- **影响**: 长度 < T(≤64) 的证明，padding 位 (label=0) 进入 CE → 模型被训练去预测 pad token
- **修复**: 在 `prep_goedel.py` 把 labels padding 位设为 `-100` (HF 标准约定)

---

## 8. 已知问题和待办 (优先级排序, 基于 Momus REVIEW_R2)

### 🔴 P0 — 阻塞 Loop 2/25 启动

| # | 问题 | 说明 | 修复 |
|---|------|------|------|
| **B1** | Leandojo 训练已死 | 无 python 进程, tmux 会话消失, 日志冻结于 21:25:45。根因: Goedel DataParallel 占双卡冲突后静默 SIGKILL | ① 标注 HANDOVER；② 决策重启/放弃；③ 每进程 `CUDA_VISIBLE_DEVICES` 锁独立 GPU |
| **B2** | Goedel 训练过拟合 | val_loss 4.80→1.32→1.96↑ (自 epoch 2 上升), best 停在 epoch 2 | 扩大数据量 (见 B3)；或减小模型；或加正则化 |
| **B3** | 仅用 5K / 1.7M Goedel 样本 (0.3%) | `prep_goedel.py` 默认 `--max-samples 5000`；全量 25GB 缓存已在服务器但未利用 | 短期: 物化 50K~200K；中期: HF 流式 `IterableDataset` |
| **B4** | Padding 泄漏 | `ignore_index=-100` 不屏蔽 `pad_id=0` → padding 位进入 CE | 在 `prep_goedel.py` 把 labels padding 位设为 `-100` |
| **B5** | Flaky 测试 | 训练并发时 `pytest` 1 FAIL (test_ctm_core.py 区间) | 定位 flaky 测试；放宽浮点容差；固定随机种子；测试与训练解耦 |

### 🟡 P1 — 重要

| # | 问题 | 说明 | 修复 |
|---|------|------|------|
| **W1** | 文档系统性过时 | README/HANDOVER 未反映 Goedel 管线、Leandojo 已死、141 测试 | 重写状态表 (本文档已完成初步修正) |
| **W2** | 架构: CTM ticks 误用作序列位置 | 非自回归生成 + two-tick selection 仅 2/64 位置贡献梯度 | 决策自回归 vs NAR；全位置 CE + teacher forcing；在 ARCHITECTURE.md 记录决策 |
| **W3+W4** | GPU 利用率极低 (7-8%) + DataParallel | 2.65M 模型对 2×RTX 3080 过小；DataParallel 已弃用且导致 B1 | 单 GPU + batch 256+；移除 DataParallel |
| **W5** | 明文密码泄露 | HANDOVER.md 和 train_remote.sh 含明文 `<REDACTED>` | 移除明文，改用环境变量/密钥存储 |
| **W6** | 检查点膨胀 + 命名冲突 | checkpoints/ = 723MB；多运行同名覆盖 | 仅保留 best + 最近 N；检查点命名加 run-id |
| **W7** | loss.py docstring 过时 | 称 `lambda_conf=0.1`，代码为 `1.0` | 更新 docstring |

### 🟢 P2 — 推荐

| 任务 | 说明 |
|------|------|
| **MiniF2F 验证** | Loader 就绪, 端到端验证管道待完成 |
| **V2 继续训练对比 V1** | V2 训练修复后, 与 V1 做对比实验 |
| **Goedel 流式 DataLoader** | 从 HF 缓存流式读取，不物化 `.pt` 文件 |
| **git init** | 立即纳入版本控制，提交当前快照 |

### 推荐路径 (短期)

```
1. ⬜ 停止 Goedel 训练，移除 DataParallel
2. ⬜ 修复 padding 泄漏 (prep_goedel.py  labels padding → -100)
3. ⬜ 重新预 tokenize 50K-200K Goedel 样本 (--max-samples 50000)
4. ⬜ 单 GPU 重启 Goedel 训练 (CUDA_VISIBLE_DEVICES=0, batch=256), 观察 val_loss
5. ⬜ 清理旧检查点 (仅保留 best + 最近 N)
6. ⬜ 定位并修复 flaky 测试
7. ⬜ 文档清理: README 状态表、loss.py docstring、明文密码
8. ⬜ 架构决策: 自回归 vs NAR → 全位置 CE + teacher forcing
```

---

## 9. 文件修改历史 (最后一次修改)

| 日期 | 变更 |
|------|------|
| **2026-07-12** | **Momus REVIEW_R2**: 发现 Leandojo 已死、Goedel 过拟合、padding 泄漏、GPU 冲突等 P0 问题 |
| **2026-07-12** | HANDOVER.md 重写: 反映真实状态、Goedel 管线、141 测试、Momus 调查结果 |
| 2026-07-12 | 最终服务器迁移到 `<SERVER_IP_REDACTED>:10924`, 旧服务器全部断连 |
| 2026-07-12 | 修复 `LAMBDA_CONF=1.0`, 日志字段修复 |
| 2026-07-12 | BPE tokenizer 训练: vocab=8192, UNK rate=0.0% |
| 2026-07-12 | Leandojo 10K 预 tokenize 完成 |
| 2026-07-12 | V1 Leandojo 训练启动 → 21:25 停止 |

---

## 10. 关键命令速查

### 本地开发

```bash
# Python 测试 (141 tests, 隔离运行)
python3 -m pytest tests/ -v

# C++ 测试 (26 tests)
cd cpp/ctm/build && cmake .. && make -j$(nproc) && ctest

# 本地训练 (V1, Leandojo + BPE)
python3 scripts/train_leandojo.py --epochs 200 --batch-size 16

# Goedel 预 tokenize (⚠️ 默认仅 5K)
python3 scripts/prep_goedel.py --max-samples 50000 --max-length 256 --output data/goedel_50k.pt

# Goedel 训练
python3 scripts/train_goedel.py --epochs 200 --batch-size 256 --cache-path data/goedel_50k.pt --max-length 256

# 仅验证
python3 scripts/train.py --validate-only
```

### 远程服务器

```bash
# SSH
sshpass -p '<your-password>' ssh root@<SERVER_IP_REDACTED> -p 10924

# 同步
./scripts/train_remote.sh sync

# Goedel 训练日志 (实时)
sshpass -p '<your-password>' ssh root@<SERVER_IP_REDACTED> -p 10924 "tail -f /root/Angriffskrieg/logs/train_goedel.log"

# GPU 状态
sshpass -p '<your-password>' ssh root@<SERVER_IP_REDACTED> -p 10924 nvidia-smi

# 磁盘
sshpass -p '<your-password>' ssh root@<SERVER_IP_REDACTED> -p 10924 "df -h / && du -sh /root/Angriffskrieg/checkpoints/"

# 确认训练死活
sshpass -p '<your-password>' ssh root@<SERVER_IP_REDACTED> -p 10924 "tmux ls; ps aux | grep 'train_goedel\|train_leandojo' | grep -v grep"

# Goedel 训练指标
sshpass -p '<your-password>' ssh root@<SERVER_IP_REDACTED> -p 10924 "tail -20 /root/Angriffskrieg/logs/metrics_goedel.jsonl"

# 远程测试 (停训练后)
sshpass -p '<your-password>' ssh root@<SERVER_IP_REDACTED> -p 10924 "cd /root/Angriffskrieg && PYTHONPATH=python python -m pytest tests/ -v --tb=short 2>&1 | tail -30"

# C++ 测试
sshpass -p '<your-password>' ssh root@<SERVER_IP_REDACTED> -p 10924 "cd /root/Angriffskrieg/cpp/ctm/build && ctest --output-on-failure"
```

### tmux 会话管理

```bash
# 列出所有 tmux 会话
sshpass -p '<your-password>' ssh root@<SERVER_IP_REDACTED> -p 10924 "tmux ls"

# 当前会话:
#   ctm-train-goedel  — Goedel SFT-v2 训练 (DataParallel, 双卡) ← 当前唯一活跃
#   ctm-train-v1      — 旧 V1 合成数据训练 (已完成)
#   ctm-train-v2      — V2 训练 (初始化失败)

# 注意: ctm-train (Leandojo) 会话已消失
```

### 文档

```bash
less docs/ARCHITECTURE.md      # 核心架构 (1837 行)
less docs/REVIEW_R1.md         # 代码审查发现
less docs/REVIEW_R2.md         # ⬅️ Momus 项目状态评审 (136 行, 当前最重要)
less docs/VALIDATION_R1.md     # 集成验证报告
```

---

## 附录 A: 远程服务器文件结构

```bash
/root/Angriffskrieg/
├── checkpoints/
│   ├── best_model_goedel.pt     # 30 MB — Goedel SFT-v2, val_loss=1.323 (epoch 2, 最优)
│   ├── best_model_leandojo.pt   # 31 MB — Leandojo 10K (epoch 16, 训练已死)
│   ├── best_model.pt            # 13 MB — V1 合成数据 (旧)
│   ├── v2/                      # V2 检查点目录 (空)
│   └── [epoch_*.pt 多文件]      # ~723MB 合计, 需清理
├── logs/
│   ├── train_goedel.log         # Goedel 训练日志 ✅ 主要活跃日志
│   ├── train_leandojo_final.log # Leandojo 日志 (冻结于 batch 550/625, 21:25)
│   ├── train_leandojo.log       # 旧 Leandojo 日志
│   ├── train.log                # V1 合成数据日志
│   ├── train_v2.log             # V2 日志 (含多次失败尝试)
│   ├── train_v2_leandojo.log    # V2 Leandojo 日志
│   ├── metrics_goedel.jsonl     # Goedel 训练指标 (epoch 1-5+)
│   └── metrics_leandojo.jsonl   # Leandojo 训练指标 (epoch 1-16+)
├── data/
│   ├── bpe_leandojo_8192.json   # 558 KB — BPE tokenizer
│   ├── leandojo_10k.pt          # 243 MB — Leandojo 训练集 (10K)
│   ├── leandojo_val_4k.pt       # 104 MB — Leandojo 验证集 (4.3K)
│   ├── goedel_5k.pt             # 34 MB — Goedel 训练集 (5K)
│   └── goedel_val_1k.pt         # — Goedel 验证集 (1K)
├── python/ctm/
├── cpp/ctm/build/               # C++ 已构建, 26/26 测试通过
├── docs/
│   ├── ARCHITECTURE.md
│   ├── HANDOVER.md              # ← 本文档
│   ├── REVIEW_R1.md
│   ├── REVIEW_R2.md             # ⬅️ Momus 评审 — 必读
│   ├── VALIDATION_R1.md
│   └── ...
└── scripts/
    ├── train.py
    ├── train_v2.py
    ├── train_leandojo.py
    ├── train_goedel.py          # ⬅️ 当前活跃训练脚本
    ├── prep_goedel.py           # Goedel 预 tokenize (默认 5K — 需修改)
    └── train_remote.sh
```

## 附录 B: 残余风险 (基于 Momus 评审)

| 风险 | 严重度 | 说明 |
|------|--------|------|
| **Leandojo 训练已死** | 🔴 | 需决策重启或放弃。epoch 17+ 进度丢失 |
| **Goedel 过拟合** | 🔴 | 仅 5K/1.7M 样本 (0.3%)。不扩数据无改善希望 |
| **Padding 泄漏** | 🔴 | 模型被训练预测 pad token，污染梯度 |
| **架构天花板 (W2)** | 🟡 | 非自回归生成对证明生成不适合；two-tick selection 仅 2/64 位置贡献梯度 |
| **GPU 冲突 (DataParallel)** | 🟡 | 多训练竞争 GPU 可导致静默 SIGKILL |
| **GPU 利用率低** | 🟡 | 7-8% util — 2.65M 模型对 RTX 3080 过小，浪费算力 |
| **HuggingFace 网络限制** | 🟡 | 服务器无法在线下载/更新数据集，依赖已有 25GB 缓存 (够用) |
| **明文密码泄露** | 🟡 | HANDOVER.md 和 train_remote.sh 含明文密码；若仓库公开需轮换 |
| **无版本控制** | 🟡 | Loop 2/25 阶段无 git 是重大可维护性风险 |
| **C++ 仅 30% 覆盖** | 🟡 | Synapse 模型是存根，训练循环未实现，检查点兼容性未定义 |
| **Lean 4 FFI 未实现** | 🟡 | 奖励信号管道不可用，无真实证明环境集成 |
| **V2 训练阻塞** | 🟡 | vocab 不匹配问题未修复 |

## 附录 C: 模块依赖图

```
CTMProverModel / CTMProverModelV2
├── FeatureEncoder / V2FeatureEncoder           →  (B, L, d_attn) KV features
├── CrossAttentionBridge                        →  Q=action_synch, KV=features → o_t
└── CTMCoreLoop / V2CTMCoreLoop                 →  核心循环
    ├── SynapseModel                            →  concat(o_t, z_t) → a_t
    ├── NeuronLevelModel                        →  A_t → z_{t+1} (per-neuron)
    │   └── SuperLinear                         →  einsum("bdi,iOd->bdO")
    ├── SynchronizationMatrix                   →  z_t → S_out, S_action (EMA)
    └── conf_head                               →  S_out → confidence

Loss: ctm_prover_loss(output, labels)
    → main_loss (two-tick selection, Eq.11)
    + conf_loss (BCE on conf_head, λ=1.0)
```

---

## 附录 D: Momus REVIEW_R2 核心发现 (精华版)

| # | 发现 | 优先级 | 状态 |
|---|------|--------|------|
| B1 | Leandojo 训练已死 (无进程, 日志冻结) | P0 ❗ | 本文档已更正 |
| B2 | Goedel 过拟合 (val_loss 上升) | P0 ❗ | 本文档已记录 |
| B3 | 仅用 5K/1.7M Goedel 样本 | P0 ❗ | 本文档已记录 |
| B4 | Padding 泄漏 (ignore_index 未屏蔽 pad_id=0) | P0 ❗ | 本文档已记录 |
| B5 | Flaky 测试 (训练并发时 FAIL) | P0 ❗ | 本文档已记录 |
| W1 | 文档系统性过时 | P1 | 本文档已修正 (初次) |
| W2 | CTM ticks 误用作序列位置 (非自回归) | P1 | 本文档已记录 |
| W3+W4 | GPU 利用率低 + DataParallel | P1 | 本文档已记录 |
| W5 | 明文密码泄露 | P1 | 本文档已记录 |
| W6 | 检查点膨胀 + 命名冲突 | P2 | 本文档已记录 |
| W7 | loss.py docstring 过时 | P2 | 本文档已记录 |
| S5 | 无版本控制 | P2 | 本文档已记录 |
