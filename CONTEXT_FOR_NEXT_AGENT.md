# Angriffskrieg CTM Prover — 资产文档 v1.0

> **写给下一个接手这个项目的 Agent（人类或 AI）**
> **备份日期**: 2026-07-27
> **备份原因**: 训练服务器关停，紧急全量备份
> **项目目标**: 用 Continuous Thought Machine (CTM) 架构做 Lean 4 定理证明

---

## 一句话项目状态

D=512 CTM 模型在 Goedel SFT-v2 数据上达到 **val_loss=0.0049**（目前最佳），但模型在 Leandojo 真实数据上 OOD 崩溃（CE=1459）。训练服务器已关停，所有资产已备份到本地。下一步需要 GPU 来训练 Leandojo 分布内模型。

---

## 备份文件清单

备份目录：`backup_20260724/`（90 MB，含 4 个文件）

### 1. `angriff_leandojo_backup.tar.gz` (63 MB) — 🔥 最重要

**内容**：预 tokenize 的 Leandojo 训练数据。这是整个项目**最昂贵**的资产——重新生成需要下载原始数据集、跑 BPE tokenizer、切片存 shard。

```
data/
  leandojo_shards.json          ← 索引文件（6 shards, 250,814 样本）
  leandojo_shard_0000.pt        ← 334 MB，预 tokenized tensor
  leandojo_shard_0001.pt        ← 334 MB
  leandojo_shard_0002.pt        ← 334 MB
  leandojo_shard_0003.pt        ← 334 MB
  leandojo_shard_0004.pt        ← 334 MB
  leandojo_shard_0005.pt        ← 5.5 MB
  goedel_shards.json            ← Goedel 数据索引（35 shards, 500K 样本）
  bpe_leandojo_8192.json        ← BPE tokenizer（8192 vocab）
configs/
  v1_large.yaml                 ← D=512 模型配置（6.6M params）
  v2_default.yaml               ← V2 架构配置（Transformer-XL + GRU）
  default_v1_continue.yaml      ← D=256 基线配置
CONTEXT_FOR_NEXT_AGENT.md       ← 2026-07-24 项目上下文
FALSIFICATION_SUMMARY.md        ← 证伪结论
```

**使用方法**：
```bash
tar xzf angriff_leandojo_backup.tar.gz -C /path/to/Angriffskrieg/
# 然后 data/ 和 configs/ 就位，可直接训练
```

### 2. `angriff_full_backup.tar.gz` (27 MB) — 模型 + 日志

**内容**：D=256 训练好的模型 + 所有训练日志。

```
checkpoints/
  best_model_goedel.pt          ← D=256 最佳模型（30 MB, val_loss=0.0051）
logs/
  train_goedel.log              ← Goedel 训练日志
  train_leandojo_200k_20ep.log  ← Leandojo 200K 训练日志
  train_leandojo_250k_20ep.log  ← Leandojo 250K 训练日志
  metrics_goedel.jsonl          ← 训练指标（JSONL 格式）
configs/                        ← 同上
CONTEXT_FOR_NEXT_AGENT.md       ← 项目上下文
FALSIFICATION_SUMMARY.md        ← 证伪结论
angriff_core.tar.gz             ← 项目源码快照（42 文件）
```

**D=256 模型用途**：可作为基线对比、推理验证、或初始化 D=512 训练的 embedding 层。

### 3. `angriff_local_source.tar.gz` (6.5 MB) — 本地源码

**内容**：当前开发机上的完整项目源码（Python + C++ + 测试）。

```
python/ctm/           ← CTM 核心实现（15 个模块）
scripts/              ← 训练/评估/预处理脚本
configs/              ← 所有配置文件
tests/                ← 132 pytest + 26 GoogleTest
cpp/ctm/              ← C++ LibTorch 镜像（~30% 覆盖率）
data/                 ← 数据加载器（不含 shard 文件本身）
docs/                 ← 架构文档
```

### 4. `D512_TRAINING_RESULTS.md` (2.8 KB) — D=512 训练记录

**内容**：D=512 完整 20 epoch 损失曲线 + D=256 vs D=512 对比表 + 核心结论。

⚠️ **D=512 checkpoint 已丢失**（存在 20840 服务器，密码失效无法访问）。但 config（v1_large.yaml）和数据（Goedel shards）完好，可在 GPU 就绪后复现。

---

## 训练结果知识库

### D=256 基线系列

| 实验 | 数据量 | 最佳 val_loss | Perplexity | 耗时 | 稳定性 |
|:---|:---|---:|---:|---:|:---|
| Goedel 200K | 160K/40K | 0.0065 | 1.0065 | 23.5 min | ✅ |
| Goedel 1M | 800K/200K | 0.0051 | 1.0051 | 187 min | ⚡ 不稳定 (epoch 6-8 崩溃) |
| Leandojo 200K | 160K/40K | ~0.01 | — | ~30 min | ✅ |
| Leandojo 250K | 200K/50K | 运行中 | — | — | Server A 宕机中断 |

### D=512 Goedel 500K — 🏆 当前最佳

| 指标 | 值 |
|:---|---:|
| 模型参数 | 6,621,313 |
| 数据 | Goedel SFT-v2 500K (400K/100K) |
| 最佳 epoch | 10 |
| val_loss | **0.0049** |
| val_ce | 0.0031 |
| val_conf | 0.0018 |
| 训练时间 | 204.5 min (3.4h) |
| 稳定性 | ✅ 完全平稳（无 D=256 的 spike 问题） |
| Checkpoint | ❌ 丢失（在 20840 服务器上） |

### 关键发现

1. **D=512 > D=256**：val_loss 0.0049 vs 0.0051，改善 3.9%，且训练稳定性质变
2. **容量饱和**：D=512 在 epoch 10 也停止改善，6.6M 参数对 500K 数据也已饱和
3. **OOD 崩溃**：Goedel 训练的模型在 Leandojo 上完全失效（logits [-1300, 270]，CE=1459）
4. **D=256 不稳定**：1M 训练在 epoch 6-8 出现 loss 飙升到 0.17，可能与 SGD + 大学习率有关
5. **数据瓶颈 < 容量瓶颈**：500K D=512 > 1M D=256，说明模型容量才是当前瓶颈

### 已证伪的假设

| 假设 | 证伪证据 |
|:---|:---|
| "Goedel 训练的模型可以 zero-shot 迁移到 Leandojo" | CE=516→1459, accuracy=0%. Logits 爆炸 |
| "更多数据可以替代更大模型" | 5× 数据仅带来 0.0014 改善，D=512 用 0.5× 数据超过 D=256 |
| "D=256 的不稳定是随机性的" | D=512 完全不出现同样 spike，说明是容量不足导致的 |

---

## 下一步路线图

### 即刻可做（无 GPU）

| 优先级 | 任务 | 说明 |
|:---:|:---|:---|
| P0 | **修复 V2 训练脚本** | `train_v2.py` 后台运行时无输出/Sleeping，需诊断修复 |
| P1 | **用 D=256 模型正确评估 Leandojo** | 关闭 adaptive_stop + clamp logits，获取真实 OOD 性能基准 |
| P2 | **创建统一训练入口** | 合并 train.py / train_goedel.py / train_v2.py 的重复代码 |

### GPU 就绪后

| 优先级 | 实验 | 配置 | 预计耗时 |
|:---:|:---|:---|:---:|
| 🔥 P0 | **Leandojo 250K D=512 训练** | v1_large.yaml + leandojo_shards | ~3h |
| P0 | **V2 Leandojo 训练** | v2_default.yaml（先修复脚本） | ~4h |
| P1 | **复现 D=512 Goedel**（checkpoint 丢失） | v1_large.yaml + goedel_shards | ~3.5h |
| P1 | **Goedel + Leandojo 混合训练** | 80% Goedel / 20% Leandojo，500K 总 | ~4h |
| P2 | **D=768 容量扩展** | D=768, d_model=384 | ~6h |

---

## 部署操作手册

### 在新 GPU 服务器上启动

```bash
# 1. 上传源码和配置
scp angriff_local_source.tar.gz root@new-server:/root/
scp angriff_leandojo_backup.tar.gz root@new-server:/root/
ssh root@new-server

# 2. 解压
cd /root
tar xzf angriff_local_source.tar.gz -C Angriffskrieg/
tar xzf angriff_leandojo_backup.tar.gz -C Angriffskrieg/

# 3. 安装依赖
cd Angriffskrieg
pip install -e .
pip install torch transformers datasets pyyaml

# 4. 验证环境
python -c "import torch; print(torch.cuda.is_available())"
PYTHONPATH=python pytest tests/ -v --tb=short

# 5. 烟雾测试（必须！）
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONPATH=python \
python3 -u scripts/train_goedel.py \
  --use-shards --epochs 1 --batch-size 16 \
  --D 512 --d-model 256 --d-hidden 128 --D-out 128 --D-action 64 --n-heads 8 \
  --T-max 64 --shard-dir data --shard-index goedel_shards.json \
  --max-samples 5000 --log-dir logs --ckpt-dir /tmp/smoke

# 6. 启动正式训练
nohup bash scripts/start_d512.sh > logs/train_d512_goedel.log 2>&1 &
# 或使用 tmux（更可靠）
tmux new-session -d -s ctm-train 'bash scripts/start_d512.sh'
```

### 启动脚本内容（start_d512.sh）

```bash
#!/bin/bash
cd /root/Angriffskrieg
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/Angriffskrieg/python:$PYTHONPATH
export PYTHONUNBUFFERED=1
exec python3 -u scripts/train_goedel.py \
  --use-shards --epochs 20 --batch-size 16 \
  --D 512 --d-model 256 --d-hidden 128 --D-out 128 --D-action 64 --n-heads 8 \
  --T-max 64 \
  --shard-dir data --shard-index goedel_shards.json \
  --max-samples 500000 \
  --log-dir logs --ckpt-dir checkpoints \
  </dev/null >logs/train_d512_goedel.log 2>&1
```

---

## 已知陷阱（训练时必读）

| 陷阱 | 表现 | 修复 |
|:---|:---|:---|
| **输出缓冲** | 训练在跑但日志无输出数分钟 | `PYTHONUNBUFFERED=1` + `-u` + log 框架直接写文件 |
| **GPU 用错卡** | 跑到别人占用的 GPU 上 | `CUDA_VISIBLE_DEVICES=X python3 --device cuda:0` 成对使用 |
| **OOD adaptive_stop** | 评估时仅 1 tick 就停止 | `model.core.use_adaptive_stop = False` |
| **OOD logits 爆炸** | logits 范围 [-1300, 270] | `torch.clamp(logits, -50, 50)` |
| **SSH 断开杀进程** | nohup 但 fd 继承导致挂起 | `setsid bash script </dev/null &>/log &` 或 tmux |
| **训练不稳定** | D=256 epoch 6-8 loss 飙升 | 换 D=512（更大模型天然更稳定） |
| **V2 后台无输出** | `train_v2.py` 后台 Sleeping | 待诊断修复（可能是 Transformer-XL segment 缓存问题） |

---

## 项目架构速查

```
CTMProverModel (V1) / CTMProverModelV2
├── FeatureEncoder (2-layer Transformer)
├── CrossAttentionBridge (Q=action_synch, KV=features)
└── CTMCoreLoop (T=64 ticks)
    ├── SynapseModel → a_t
    ├── NeuronLevelModel (D=256/512, private MLP per neuron)
    ├── SynchronizationMatrix (D×D, EMA decay)
    └── conf_head → stop when confidence > 0.9

Loss = main_loss (two-tick CE) + 1.0 × conf_loss (BCE)
```

### 关键配置参数含义

| 参数 | D=256 | D=512 | 含义 |
|:---|:---:|:---:|:---|
| D | 256 | 512 | 神经元数量（模型容量核心参数） |
| d_model | 128 | 256 | 特征编码器维度 |
| d_hidden | 64 | 128 | NLM 隐藏层维度 |
| T_max | 64 | 64 | 最大思考 tick 数 |
| M | 8 | 8 | 激活历史窗口大小 |
| vocab_size | 8192 | 8192 | BPE 词表大小 |

---

## 服务器历史

| 地址 | 别名 | GPU | 最后状态 | 当前 |
|:---|:---|:---|:---|:---|
| 36:10924 | 原主服务器 | 2×3080 | VERSION2.5 训练 | ❌ 宕机 |
| 36:13132 | Server B | 1×3080 | D=512 训练完成 | ❌ 宕机/端口变更 |
| 36:13140 | 当前连接 | — | 无 GPU，用作备份 | ⚠️ 即将关停 |
| 36:10212 | Server A | 1×3080 | Leandojo V1 训练中 | ❌ 宕机 |
| 11:20840 | 备份 1 | — | 存有 D=512 checkpoint | ❌ 密码失效 |
| 11:11844 | 备份 2 | — | Leandojo 数据 | ❌ 密码失效 |

---

*最后更新: 2026-07-27 — 服务器关停备份*
*写给下一个 Agent：你已经知道项目是什么、做到哪了、怎么继续。去干活吧。*
