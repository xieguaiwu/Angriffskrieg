# REVIEW_R2 — Angriffskrieg CTM Prover 项目状态评审

> **评审人**: Momus (批判性审查 Agent)
> **评审日期**: 2026-07-12 21:30 CST
> **评审范围**: Ralph Loop 1/25 → 2/25 过渡期
> **服务器**: `root@<SERVER_IP_REDACTED> -p 10924`
> **方法**: SSH 实时检查 + 本地代码静态审查

---

## 0. 一句话结论

**当前项目状态存在系统性失真**: 训练已死而文档声称运行中、数据严重欠采而 GPU 大量闲置、损失函数存在 padding 泄漏、CTM 架构被误用于非自回归序列生成。在启动 Loop 2/25 之前必须修复 5 个阻塞项。

---

## 1. 当前状态评估 (实测, 非文档声称)

### 1.1 训练状态

| 训练任务 | 文档声称 | 实测结果 | 判定 |
|----------|----------|----------|------|
| **Goedel SFT-v2** | 文档未提及 | ✅ 运行中, tmux `ctm-train-goedel`, epoch 6/200 进行中 | 运行但过拟合 |
| **Leandojo 10K V1** | HANDOVER §2 声称 "运行中 epoch 3/200" | ❌ **已死**, 无 python 进程, tmux 会话消失, 日志冻结于 batch 550/625 (21:25:45) | **阻塞** |
| **V2 Leandojo** | HANDOVER 称 "多次初始化失败" | ❌ 未运行 (确认死因: vocab=1000 vs BPE 8192 不匹配) | 阻塞 (已知) |

**Goedel 训练指标 (metrics_goedel.jsonl, 实测)**:

| Epoch | train_loss | val_loss | val_ce | val_conf |
|-------|-----------|----------|--------|----------|
| 1 | 2.578 | **4.800** | 4.590 | 0.210 |
| 2 | 2.486 | **1.323** | 1.096 | 0.227 |
| 3 | 1.829 | 1.648 | 1.496 | 0.152 |
| 4 | 2.042 | 1.681 | 1.547 | 0.133 |
| 5 | 1.916 | **1.960** | 1.752 | 0.207 |

→ **val_loss 自 epoch 2 (1.32) 后持续上升 (1.96)**, best 检查点停留在 epoch 2 (best_model_goedel.pt, 21:16, 30MB)。训练未在改善。

**Leandojo 训练指标 (死前)**: train_loss ~1.0↓, val_loss 1.27→1.56↑ (epoch 13-16), 同样过拟合趋势。

### 1.2 GPU / 资源

| 资源 | 实测 | 问题 |
|------|------|------|
| GPU 0 | 7% util, 961 MiB / 10 GB | **利用率极低** |
| GPU 1 | 8% util, 773 MiB / 10 GB | **利用率极低** |
| 进程 | PID 33543 (Goedel) 占用 **两块 GPU** (DataParallel) | 与已死 Leandojo (GPU0) 冲突 |
| 磁盘 | 134G/196G 已用, 62G 空闲 (↓ 从 HANDOVER 的 88G) | 检查点膨胀 (723MB) |
| CPU | load 1.93 | 正常 |

### 1.3 数据状态

| 数据 | 实测 | 说明 |
|------|------|------|
| Goedel SFT-v2 HF 缓存 | **25 GB**, 41 arrow 文件 | **全量 1.7M 样本已在服务器** |
| goedel_5k.pt | 34 MB | 仅用了 **5K / 1.7M** (0.3%) |
| leandojo_10k.pt | 243 MB (10K) | Leandojo 仅 10K / 250K |
| leandojo_val_4k.pt | 104 MB | 验证集 |
| bpe_leandojo_8192.json | 558 KB | BPE tokenizer, vocab=8192 |

### 1.4 代码完整性

| 测试 | 文档声称 | 实测 | 判定 |
|------|----------|------|------|
| Python pytest | "132/132 ✅" (README+HANDOVER) | **141 collected**; 训练并发时 **1 个 FAIL** (flaky), 隔离运行全过 | 文档过时 + 测试脆弱 |
| C++ GoogleTest | "26/26 ✅" | **26/26 ✅** (17.49s) | ✅ 准确 |

### 1.5 文档一致性

| 文档 | 服务器地址 | 密码 | 判定 |
|------|-----------|------|------|
| README.md | 10924 ✅ | 未出现 ✅ | 但状态/测试数/检查点全部过时 |
| HANDOVER.md | 10924 ✅ | **明文 `<REDACTED>`** (4处) ⚠️ | 状态过时, 泄露密码 |
| train_remote.sh | 10924 ✅ | **明文 `<REDACTED>`** (line 26) ⚠️ | 支持 env 覆盖 |

**关键**: README 和 HANDOVER 均**未提及 Goedel 训练管线** (train_goedel.py / prep_goedel.py)。最后一次同步 (19:02) 早于 Goedel 脚本创建 (21:02)。当前实际训练方向在文档中完全不可见。

---

## 2. 发现的问题

### 🔴 BLOCKING — 阻塞 Loop 2/25 启动

#### B1. Leandojo 训练已死, 但 HANDOVER 声称运行中
- **证据**: `tmux ls` 仅显示 `ctm-train-goedel`; `ps aux | grep train_leandojo` 无 python 进程; 日志冻结于 `Batch 550/625` (21:25:45, 已停滞 4+ 分钟), 无 traceback/error。HANDOVER §2/§4 声称 "V1 Leandojo 10K 训练运行中 epoch 3/200"。
- **根因**: Goedel 训练 (21:04 启动) 用 DataParallel 占用**两块 GPU** (PID 33543 同时在 GPU0+GPU1); Leandojo 被 `CUDA_VISIBLE_DEVICES=0` 锁在 GPU0。两者在 GPU0 上冲突, Leandojo ~21:25 被静默杀死 (无 Python 异常 → 疑似 SIGKILL/OOM 或 CUDA 致命错误, 进程连同 tmux 会话 `ctm-train` 一起消失)。
- **影响**: 下一位 Agent 会相信一个不存在的训练在进展; Leandojo epoch 17+ 的所有进度丢失; "best_model_leandojo.pt" 停在 epoch 16。
- **修复**:
  1. 立即更正 HANDOVER: Leandojo 已死。
  2. 决策: 重启 Leandojo 或放弃 (优先 Goedel?)。
  3. **绝不**让 DataParallel(全 GPU) 与单 GPU 训练并发。每进程用 `CUDA_VISIBLE_DEVICES` 锁定独立 GPU, 或串行运行。
  4. 调查为何无 traceback 被记录 (tmux+tee 应捕获; 可能是 OOM killer 的 SIGKILL, 检查 `journalctl -k` 或 `/var/log/syslog`)。

#### B2. Goedel 训练过拟合, val_loss 上升, 不再改善
- **证据**: 见 §1.1 表, val_loss 4.80→1.32→1.65→1.68→1.96, 自 epoch 2 起上升。best 停在 epoch 2。
- **根因**: 2.65M 参数训练于 4K 样本 (5K × 80%) = **662 参数/样本**, 严重过参数化。
- **修复**: 增加数据量 (见 B3); 或减小模型; 或加正则化 (dropout/weight-decay 已有但不足)。

#### B3. 仅用 5K / 1.7M Goedel 样本 (全量 25GB 已在服务器)
- **证据**: `du` 显示 Goedel 缓存 25GB (41 arrow, 全量 1.7M); `goedel_5k.pt` 仅 34MB (5K)。`prep_goedel.py` 默认 `--max-samples 5000`。
- **影响**: 直接导致 B2 过拟合; 浪费已下载的 25GB 数据; GPU 闲置 (见 W3)。
- **为何不用全量**: `prep_goedel.py` 物化到 `.pt` (5K=34MB → 1.7M 估算 ~12GB, 全量加载进 RAM 不可行)。脚本支持 `--max-samples 0` 但会 OOM。**应改用流式 DataLoader** (prep 已用 `streaming=True` 读 HF 缓存, 但物化步骤仍是全量列表)。
- **修复**:
  1. 短期: `--max-samples 50000~200000`, 物化中等规模子集。
  2. 中期: 实现从 HF 缓存流式读取的 `IterableDataset`, 不物化, 直接喂 DataLoader。
  3. 验证: 训练 val_loss 应恢复下降。

#### B4. 损失函数未屏蔽 padding — 标签用 pad_id(0), 损失用 ignore_index=-100
- **证据**:
  - `data/tokenizer.py` SPECIALS[0]=`"<|pad|>"` → `pad_token_id = 0`。
  - `scripts/prep_goedel.py:99` `pad_id = tokenizer.pad_token_id`; 标签 padding 填入 `pad_id`(=0)。
  - `python/ctm/loss.py:32` `ignore_index=-100`; `:81` `valid_mask = (labels != ignore_index)` → 仅屏蔽 -100, **不屏蔽 pad(0)**。
- **影响**: 长度 < T(≤64) 的证明, padding 位 (label=0) 进入 CE → 模型被训练去预测 pad token, 污染损失与梯度。(T_max=64, max_length=256, 仅前 64 token 作为目标, 短证明会触发。)
- **修复** (二选一):
  1. 在 `prep_goedel.py` 把 `labels` 的 padding 位设为 `-100` (HF 标准约定), 不用 pad_id。
  2. 或在 `train_goedel.py` 调用 `ctm_prover_loss(..., ignore_index=tokenizer.pad_token_id)`。
  - 推荐 (1), 与主流 SFT 管线一致。

#### B5. Python 测试套件存在 flaky 失败 (训练并发时 FAIL, 隔离时全过)
- **证据**: 训练并发下全量运行: `test_ctm_core.py .......F... [44%]` (141 collected, 1 FAIL); 同文件 CPU 隔离运行: 63/63 过; `test_dataset.py` 78 隔离运行全过。
- **影响**: "测试通过" 在训练运行时不可信; CI 信号是噪声。README/HANDOVER 声称 "132/132 ✅" 但实际 141 测试且 1 个环境脆弱。
- **修复**:
  1. 在训练运行时用 `pytest tests/ -x --tb=long` 重复 3 次定位 flaky 测试 (位于 test_ctm_core.py ~50-63 区间, 疑为数值容差/timing 测试)。
  2. 加固定随机种子或放宽浮点容差。
  3. 测试运行与训练解耦 (停止训练再跑 CI)。

### 🟡 WARNING — 重要

#### W1. 文档系统性过时
- README "Latest Status" 称 "Dual training: V1 on GPU0, V2 on GPU1" — **完全错误** (实际是 Goedel DataParallel 占双卡, V2 从未运行, Leandojo 已死)。
- README/HANDOVER 称 "132/132 pytest" — 实际 141。
- README best checkpoint "best_model.pt 13MB val_loss=0.70" — 服务器 best_model.pt 实为 30M; 真正最优是 best_model_goedel.pt (epoch 2) / best_model_leandojo.pt。
- README/HANDOVER **完全未提及 Goedel 管线** (train_goedel.py / prep_goedel.py) — 当前训练方向在文档中不可见。
- 项目结构遗漏 train_leandojo.py / train_goedel.py / prep_goedel.py / pre_tokenize_leandojo.py。
- **修复**: 重写 README 状态表 + HANDOVER, 反映 Goedel+Leandojo 实况、Leandojo 已死、141 测试、正确检查点。

#### W2. 架构: CTM ticks 被误用作序列位置; 非自回归生成
- **证据**:
  - `prover_model.py` forward 返回 `tactic_logits (B, T, vocab)`; `train_goedel.py` 截断 `labels[:, :T]` → tick t 预测证明的第 t 个 token。
  - 无 teacher forcing / 无自回归反馈: 各 tick 的预测仅依赖定理编码与 CTM 内部状态, **不依赖已生成的前序 token**。
  - `loss.py` two-tick selection: 每个 batch 仅选 2 个 tick (batch 级 argmin/argmax) 平均损失 → **T=64 中仅 2 个位置贡献梯度**。
- **影响**:
  1. 仅前 64/256 token 作为目标 (75% 证明被丢弃)。
  2. 模型非自回归地并行预测所有 token — 对证明生成根本不合适 (每个 tactic 依赖前一证明状态)。
  3. two-tick selection 损失仅训 2/64 位置 → 梯度信号极弱, 解释训练慢/不稳。
  4. 这给模型能力设定了上限。
- **这是结构性设计选择, 应被明确论证或重新考虑。** 序列生成通常需要全位置 CE + 自回归 teacher forcing。
- **修复 (选项)**:
  1. 保留 CTM 范式: 让所有 tick 预测**同一个**下一 token (真 CTM), 自回归生成。
  2. 序列生成: 用全位置 CE 替换 two-tick selection + 加自回归反馈。
  3. 至少在 ARCHITECTURE.md 文档化此决策及其权衡。

#### W3. GPU 利用率极低 (~7-8%) — 模型对硬件过小
- **证据**: nvidia-smi: Goedel 训练时 GPU0 7%/961MiB, GPU1 8%/773MiB。模型 2.65M 参数 (30MB), 每块 RTX 3080 10GB。
- **影响**: 浪费 2× RTX 3080; 250 batch 的 epoch 耗时 ~213-231s。CTM 顺序 tick 循环 (T=64 串行小 MLP) 是延迟受限而非算力受限 → GPU 空闲。
- **修复**: 大幅增大 batch (16→256-512), 或增大模型, 或优化 64-tick 循环, 或接受 CPU-bound 现实。2.65M 模型用 DataParallel 纯属添乱。

#### W4. 使用 DataParallel (已弃用, 对 CTM 内部状态有风险)
- **证据**: `train_goedel.py` 在 `device_count>1` 时包 `nn.DataParallel`。DataParallel 每次 forward 都 gather/scatter, 开销大; 已被 DDP 取代。且直接导致 B1 的 GPU 冲突。
- **修复**: 单 GPU 即可 (模型 <1GB); 若需多卡用 DDP; 每进程 `CUDA_VISIBLE_DEVICES` 锁定独立 GPU。

#### W5. 明文 root 密码泄露于文档
- **证据**: HANDOVER.md (lines 117,129,375,382) 和 train_remote.sh (line 26) 含明文 `<REDACTED>`。README 正确地未含。
- **影响**: 虽无 git 仓库 (风险较低), 但 HANDOVER 是交接工件; 若仓库版本化/共享则密码泄露。
- **修复**: 从 HANDOVER 移除明文, 改引用环境变量/密钥存储 (train_remote.sh 已支持 `SSH_PASS` 覆盖)。

#### W6. 检查点膨胀 + 跨运行命名冲突
- **证据**: checkpoints/ = 723MB; Leandojo epoch 1-19 (各 31MB) 时间戳**非单调** (ep17 @ 18:03, ep3 @ 19:35) → 多次运行覆盖同名。Goedel 每 epoch 亦存。
- **影响**: 磁盘浪费 (62G↓); 同名覆盖使来源不明; "best" 跨运行歧义。
- **修复**: 仅保留 best + 最近 N; 检查点命名加 run-id; 训练脚本加清理。

#### W7. loss.py docstring 过时 (称 lambda_conf=0.1, 代码为 1.0)
- **证据**: `loss.py` 顶部 docstring "lambda_conf = 0.1" 但 `LAMBDA_CONF = 1.0` (2026-07-07 修复未同步文档)。
- **修复**: 更新 docstring 为 1.0。

### 🟢 SUGGESTION — 建议

- **S1. 仓库根目录垃圾文件 `10s}`**: 内容为非法 Python (`print(f{cat-searcher/minif2f-lean4:40s}`), 系 shell 重定向误操作产物。删除。
- **S2. `prover_model.py` docstring 称 `tactic_logits (B, T, D_out*2)` 但实际为 `(B, T, vocab_size=8192)`**。修正 docstring。
- **S3. `torch.load(..., weights_only=False)` (prep_goedel.py, train_goedel.py)**: 任意代码执行风险。本地生成缓存风险低, 但优先 `weights_only=True` 或记录信任假设。
- **S4. Leandojo 同样过拟合** (train ~1.0↓, val 1.27→1.56↑, epoch 13-16) — 与 B2 同根因 (10K 样本 vs 2.65M 参数)。
- **S5. 无 git 仓库**: Loop 2/25 阶段无版本控制是重大可维护性风险 (无法追踪文档漂移、无法 bisect、无历史)。**强烈建议立即 `git init`。**

---

## 3. 改进建议 (优先级排序)

| 优先级 | 项 | 动作 |
|--------|-----|------|
| P0 | B1 | 更正 HANDOVER (Leandojo 已死); 决策重启/放弃; 修复 GPU 调度 (每进程锁独立 GPU) |
| P0 | B3+B2 | Goedel 增至 ≥50K 样本 (或流式 DataLoader), 验证 val_loss 恢复下降 |
| P0 | B4 | 修复 padding 屏蔽 (labels padding 用 -100 或 ignore_index=pad_id) |
| P0 | B5 | 定位并修复 flaky 测试; 测试与训练解耦 |
| P1 | W1 | 重写 README 状态 + HANDOVER, 反映 Goedel 实况与 141 测试 |
| P1 | W2 | 决策 CTM 架构方向 (自回归 vs NAR) 并文档化; 至少修正损失为全位置 CE |
| P1 | W3+W4 | 单 GPU + 大 batch; 移除 DataParallel |
| P1 | W5 | 移除文档明文密码 |
| P2 | W6 | 检查点清理 + 命名加 run-id |
| P2 | W7/S1/S2 | 文档/垃圾文件清理 |
| P2 | S5 | `git init` 版本控制 |
| P3 | S3 | torch.load 安全性 |

---

## 4. 给下一 Agent 的指示

### 立即行动 (按顺序)

1. **确认 Leandojo 状态**: `tmux ls` + `ps aux | grep train_leandojo`。确认已死后, 更新 HANDOVER §2 标注 "Leandojo 训练已于 2026-07-12 21:25 停止"。
2. **决策训练调度**: 不要让两个训练抢同一 GPU。建议: Goedel 锁 GPU0 (`CUDA_VISIBLE_DEVICES=0`), 移除 DataParallel; 若要重启 Leandojo 则锁 GPU1。或串行。
3. **扩大 Goedel 数据**: 重新预 tokenize ≥50K 样本 (`python scripts/prep_goedel.py --max-samples 50000 --max-length 256 --output data/goedel_50k.pt`), 修改 `train_goedel.py --cache-path` 指向新文件。重启训练, 观察 val_loss 是否恢复下降。
4. **修复 padding 损失**: 在 `prep_goedel.py` 把 labels padding 位改为 `-100` (而非 pad_id), 重新预 tokenize。
5. **定位 flaky 测试**: 停训练后跑 `pytest tests/ -v --tb=long` 确认全过; 训练时跑 3 次定位 FAIL 项并修。

### 短期 (Loop 2/25)

6. **重写文档**: README 状态表 + HANDOVER 反映: Goedel 管线、Leandojo 已死、141 测试、正确检查点、真实 GPU 状态。
7. **架构决策 (W2)**: 这是最重要的一项。当前 CTM 用 tick=位置、非自回归生成 — 证明生成的天花板。与架构师/负责人确认: 是否改为自回归? 若是, 损失改为全位置 CE + teacher forcing。在 ARCHITECTURE.md 记录决策。
8. **GPU 效率**: 单 GPU + batch 256+; 移除 DataParallel。
9. **git init**: 立即纳入版本控制, 提交当前快照 (含本文 REVIEW_R2)。

### 关键命令速查

```bash
# SSH
sshpass -p '<REDACTED>' ssh root@<SERVER_IP_REDACTED> -p 10924

# 确认训练状态
tmux ls; ps aux | grep -E "train_goedel|train_leandojo" | grep -v grep
tail -5 /root/Angriffskrieg/logs/train_goedel.log
tail -5 /root/Angriffskrieg/logs/train_leandojo_final.log

# 重启 Goedel (单 GPU, 50K 数据)
CUDA_VISIBLE_DEVICES=0 python3 scripts/train_goedel.py --epochs 200 --batch-size 256 \
  --cache-path data/goedel_50k.pt --max-length 256

# 隔离测试 (停训练后)
cd /root/Angriffskrieg && PYTHONPATH=python python -m pytest tests/ -v --tb=short

# C++ 测试
cd /root/Angriffskrieg/cpp/ctm/build && ctest --output-on-failure
```

### 残余风险

- **HuggingFace 网络限制**: 服务器无法在线下载/更新数据集, 依赖已有 25GB 缓存 (Goedel 全量已够用)。
- **架构天花板 (W2)**: 若不改为自回归, 模型无法生成有效证明 (token 间无依赖)。
- **无版本控制 (S5)**: 任何误操作无法回滚。
- **密码泄露 (W5)**: 若仓库公开则需轮换服务器密码。

---

## 附录: 评审方法与证据

- **SSH 实测**: `tmux ls`, `ps aux`, `nvidia-smi`, `df`, `du`, `tail` 日志, `metrics_*.jsonl`, `ctest`, `pytest` (并发 + 隔离对比)。
- **本地静态审查**: `loss.py`, `prover_model.py`, `tokenizer.py`, `config.py`, `train_goedel.py`, `prep_goedel.py`, `train_remote.sh`, `README.md`, `HANDOVER.md`, `v2_default.yaml`。
- **C++ 测试**: 26/26 通过 (17.49s) ✅。
- **Python 测试**: 141 collected; 隔离 (CPU, 无训练) 全过; 并发训练时 1 FAIL (flaky)。

> 评审立场: 此报告故意严苛。所有问题均有具体文件/行号证据与可执行修复。目标是在 Loop 2/25 启动前消除失真与隐患。
