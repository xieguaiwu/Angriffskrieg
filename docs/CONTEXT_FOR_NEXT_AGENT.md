# CONTEXT_FOR_NEXT_AGENT — Angriffskrieg CTM Prover

> **更新日期**: 2026-07-13
> **交接范围**: Ralph Loop 1/25 → 2/25（损失函数修复后）

---

## 0. 一句话现状

**损失函数已修复（argmin→mean），Goedel SFT-v2 全量 1.7M 训练进行中，但服务器不稳定频繁掉线。**

---

## 1. 服务器

| 参数 | 值 |
|------|-----|
| 地址 | `root@<SERVER_IP_REDACTED> -p 10924` |
| 密码 | `<REDACTED>` |
| GPU | 2× RTX 3080 (10GB) |
| RAM | 31 GB |
| 磁盘 | ~50 GB 空闲 |
| **状态** | ⚠️ **频繁掉线，需重试** |

---

## 2. 训练状态

### 当前训练（ctm-train-goedel）
| 指标 | 值 |
|------|-----|
| 数据 | Goedel-SFT-v2, 1.7M samples |
| 分词 | BPE 8192 (UNK=0%) |
| 损失函数 | ✅ **修复: mean over ticks** (原argmin导致loss collapse) |
| Batch size | 128 (原16, 提速8×) |
| GPU 0 | 训练中 (掉线前 epoch 8/200, loss=5.47) |
| 预计时长 | ~2 小时/200 epochs |

### 损失修复记录
- **B-1**: argmin 选择最易位置（boilerplate前缀）→ **改为 mean over all ticks**
- **B-4**: padding 泄漏 (pad_id=0 未屏蔽) → **pad_token_id=0 → ignore_index=-100**
- 详见 `docs/REVIEW_OVERFIT.md`

---

## 3. 关键文档索引

| 文档 | 内容 | 必读 |
|------|------|------|
| `docs/HANDOVER.md` (531行) | 完整项目交接 | ✅ **第一阅读** |
| `docs/REVIEW_R2.md` (260行) | Momus 全面评审 | ✅ 了解历史问题 |
| `docs/REVIEW_OVERFIT.md` (398行) | 损失函数崩溃分析 | ✅ **理解fix理由** |
| `docs/ARCHITECTURE.md` (1871行) | V1+V2 架构 | 架构参考 |
| `docs/RECURRENT_TRANSFORMER_NOTES.md` (570行) | 循环Transformer调研 | V2改进来源 |
| `README.md` (426行) | 项目概览 | 快速入门 |

---

## 4. 下次连接服务器后

```bash
# 1. 检查训练是否还活着
sshpass -p '<REDACTED>' ssh root@<SERVER_IP_REDACTED> -p 10924 "tmux list-sessions; tail -3 /root/Angriffskrieg/logs/train_goedel_full.log"

# 2. 如果训练已死，重启
tmux kill-session -t ctm-train-goedel
tmux new-session -d -s ctm-train-goedel \
  'export CUDA_VISIBLE_DEVICES=0; export PYTHONPATH=/root/Angriffskrieg/python:\$PYTHONPATH; cd /root/Angriffskrieg && python scripts/train_goedel.py --epochs 200 --batch-size 128 2>&1 | tee logs/train_goedel_full.log'

# 3. 更新本文件
```

---

## 5. 未完成工作

- [ ] 服务器不稳定问题（频繁掉线）
- [ ] Goedel 全量 1.7M 训练完成 200 epochs
- [ ] MiniF2F 验证
- [ ] C++ 完整训练循环（仅30%覆盖）
- [ ] Lean 4 C FFI 集成
