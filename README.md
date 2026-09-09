# Angriffskrieg CTM Prover

**Continuous Thought Machine for Lean 4 Theorem Proving.** A theorem proving system that applies the Continuous Thought Machine (CTM) architecture — a neuron‑like population synchronization mechanism with an internal time dimension — to formal proof search in Lean 4.

---

## Latest Status

| Item | Detail |
|------|--------|
| **Server** | `root@<SERVER_IP_REDACTED> -p 10924` (2× RTX 3080 10 GB, 31 GB RAM, 16‑core CPU) |
| **Training** | Dual training running: V1 on GPU 0, V2 on GPU 1 (200 epochs each) |
| **Tokenizer** | BPE tokenizer with 8192 vocabulary size (trainable from Leandojo corpus via `tokenizer.train()`) |
| **Python tests** | 132 / 132 pytest ✅ |
| **C++ tests** | 26 GoogleTest ✅ |
| **Best checkpoint** | `checkpoints/best_model.pt` (13 MB, V1, 50 epochs, `val_loss=0.70`) |

---

## Project Structure

```
angriffskrieg/
├── CMakeLists.txt                    # Top-level CMake (C++17, LibTorch, OpenMP)
├── pyproject.toml                    # Python package config
├── README.md                         # ← you are here
│
├── python/ctm/                       # PyTorch CTM implementation (10 modules)
│   ├── __init__.py
│   ├── config.py                     # V1 configuration schema
│   ├── nlm.py                        # Neuron-Level Model (deep MLP)
│   ├── sync_matrix.py                # Synchronization matrix evolution
│   ├── synapse.py                    # Synapse model (pre-act state update)
│   ├── cross_attn.py                 # Cross-attention bridge
│   ├── feature_encoder.py            # V1 Transformer feature encoder
│   ├── core_loop.py                  # V1 CTM core loop + ACT
│   ├── loss.py                       # Loss: CE + confidence + sync regularization
│   ├── prover_model.py               # V1 full model assembly
│   ├── v2_config.py                  # V2 configuration (extends V1)
│   ├── v2_feature_encoder.py         # V2 encoder (Transformer-XL recurrence)
│   ├── v2_core_loop.py               # V2 core loop (Universal residual + GRU)
│   └── v2_prover_model.py            # V2 full model assembly
│
├── data/                             # Data pipeline
│   ├── __init__.py
│   ├── tokenizer.py                  # CTMProofTokenizer — BPE + built-in vocab (~530 tokens)
│   ├── synthetic_proofs.py           # 5-template synthetic proof generator
│   ├── dataset.py                    # ProofDataset (PyTorch Dataset)
│   ├── leandojo_loader.py            # Leandojo benchmark (~250K tactic-state pairs)
│   └── minif2f_loader.py             # MiniF2F real-data loader
│
├── cpp/ctm/                          # LibTorch C++ mirror (~30% architecture coverage)
│   ├── CMakeLists.txt
│   ├── include/ctm/
│   │   ├── config.h                  # Configuration struct
│   │   ├── nlm.h                     # NLM forward
│   │   ├── sync_matrix.h             # Synch matrix evolution
│   │   ├── synapse.h                 # Synapse model
│   │   ├── cross_attn.h              # Cross-attention (declaration)
│   │   ├── feature_encoder.h         # Feature encoder (declaration)
│   │   ├── ctm_core.h                # CTM core loop
│   │   ├── loss.h                    # Loss computation
│   │   └── prover_model.h            # Full model assembly
│   ├── src/                          # 9 implementation files
│   └── tests/                        # GoogleTest: test_nlm, test_prover
│
├── scripts/
│   ├── train.py                      # V1 training script
│   ├── train_v2.py                   # V2 training script
│   └── train_remote.sh               # Remote server management
│
├── configs/
│   ├── default.yaml                  # V1 baseline (vocab 500, 100 epochs)
│   ├── default_v1_continue.yaml      # V1 extended (vocab 1000, 2000 samples, 200 epochs)
│   └── v2_default.yaml               # V2 config (vocab 1000, 200 epochs)
│
├── checkpoints/
│   ├── best_model.pt                 # V1 trained checkpoint (13 MB, 50 epochs)
│   └── v2/                           # V2 checkpoint directory (pending)
│
├── logs/
│   └── metrics.jsonl                 # Training metrics log
│
├── tests/
│   ├── __init__.py
│   ├── test_ctm_core.py              # 67 tests: all modules
│   └── test_dataset.py               # 30 tests: synthetic/tokenizer/dataset
│
├── docs/
│   ├── ARCHITECTURE.md               # Full architecture spec (1837 lines)
│   ├── HANDOVER.md                   # Ralph Loop 1→2 handover
│   ├── REUSE_CATALOG.md              # Component reuse analysis
│   ├── REFERENCE_NOTES.md            # Sakana CTM + Lean 4 notes
│   ├── REVIEW_R1.md                  # Code review findings
│   ├── VALIDATION_R1.md              # Integration validation
│   ├── MINIF2F_NOTES.md              # MiniF2F dataset notes
│   └── RECURRENT_TRANSFORMER_NOTES.md # Survey: Universal Transformer, RMT, XL, etc.
│
├── prover_guide.tex                  # LaTeX project guide (990 lines)
└── prover_guide.pdf                  # Compiled PDF
```

---

## Quick Start

### Prerequisites

- Python ≥ 3.10, PyTorch ≥ 2.0
- C++17 compiler, CMake ≥ 3.18, LibTorch (for C++ build)
- Lean 4 (optional — for theorem environment integration)

### Install

```bash
pip install -e ./python
# or: pip install -e .
```

### Run Tests

```bash
# Python tests (132 tests)
PYTHONPATH=python pytest tests/ -v

# C++ tests (GoogleTest, 26 tests)
cd cpp/ctm && cmake -B build && cmake --build build && cd build && ctest
```

### C++ Build

```bash
cd cpp/ctm
cmake -B build -DCMAKE_PREFIX_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)")
cmake --build build -j$(nproc)
```

### Train (V1 — Baseline CTM)

```bash
# Quick prototype (synthetic data, 10 epochs)
python scripts/train.py --data synthetic --epochs 10 --batch-size 8

# Extended training (200 epochs)
python scripts/train.py --data synthetic --epochs 200 --batch-size 16

# Resume from checkpoint
python scripts/train.py --resume checkpoints/best_model.pt --epochs 200

# Leandojo data (real tactic-state pairs)
python scripts/train.py --data leandojo --epochs 200 --batch-size 16

# MiniF2F data
python scripts/train.py --data minif2f --epochs 100 --batch-size 4
```

### Train (V2 — Improved CTM)

```bash
python scripts/train_v2.py --epochs 200 --batch-size 16
python scripts/train_v2.py --config configs/v2_default.yaml
```

---

## Remote Server

**Connection:**

| Parameter | Value |
|-----------|-------|
| SSH | `root@<SERVER_IP_REDACTED> -p 10924` |
| GPUs | 2× RTX 3080 (10 GB each) |
| CPU | 16‑core AMD EPYC |
| RAM | 31 GB |
| Disk | ~101 GB free |
| OS | Ubuntu 22.04 |
| Project | `/root/Angriffskrieg/` |

**Management script** (`scripts/train_remote.sh`):

```bash
# Sync local code to server (rsync over sshpass)
./scripts/train_remote.sh sync

# Run all tests on remote (Python pytest + C++ ctest)
./scripts/train_remote.sh test

# Check GPU status
./scripts/train_remote.sh gpu

# Launch training (V1)
./scripts/train_remote.sh train

# Launch training (V2)
./scripts/train_remote.sh train-v2

# Follow training logs
./scripts/train_remote.sh watch       # V1
./scripts/train_remote.sh watch-v2    # V2

# Full status (tmux sessions + GPU + disk + memory)
./scripts/train_remote.sh status
```

**Environment overrides:**

```bash
SSH_HOST="root@other-server" SSH_PORT=2222 SSH_PASS="other-pass" ./scripts/train_remote.sh sync
```

### Training Sessions

| Model | tmux session | Config | Log |
|-------|-------------|--------|-----|
| V1 | `ctm-train-v1` | `configs/default_v1_continue.yaml` | `logs/train_v1.log` |
| V2 | `ctm-train-v2` | `configs/v2_default.yaml` | `logs/train_v2.log` |

### Metrics Format

Training metrics are logged to `logs/metrics.jsonl`:

```json
{"epoch": 0, "train_loss": 5.49, "train_main_loss": 5.38,
 "train_conf_loss": 1.17, "val_loss": 0.70, ...}
```

---

## Architecture Overview

### CTM Core (Sakana AI, NeurIPS 2025, arXiv:2505.05522)

The system replaces the standard Transformer attention stack with a **neuron‑level model (NLM)** + **synchronization matrix** loop:

```
Theorem Text (Lean 4)
    │
    ▼
BPE Tokenizer ──▶ Embedding ──▶ Feature Encoder (Transformer)
    │                                               │
    │                                               │ KV features
    ▼                                               │
Cross-Attention Bridge ◀──── q^t (action synch query for tick t)
    │
    ▼
┌──────────────────────────────────────────────────────────┐
│               CTM Core Loop (T ticks)                     │
│                                                           │
│  s^t ──▶ Pre-Act History ──▶ NLMs ──▶ Post-Act History ──▶ s^(t+1)
│  (synch)   (D × M)          (D neurons,  (D × t)
│                               private MLP)
│                                                           │
│  conf_head: stop when confidence > 0.9                    │
└──────────────────────────────────────────────────────────┘
    │
    ▼
Output: next-tactic logits + confidence score
```

**Key components:**
- **NLM (Neuron-Level Model)** — Each of D = 256 neurons has a private MLP processing its own activation history across ticks.
- **Synchronization Matrix** — A D × D matrix encoding pair‑wise neuron synchrony; evolves each tick via the synapse model.
- **Cross-Attention Bridge** — Queries come from CTM action synch; keys/values from the theorem feature encoder.
- **Adaptive Computation Time (ACT)** — A confidence head decides when to stop thinking; max T = 64 ticks.

### V1 — Baseline CTM

| Component | Specification |
|-----------|---------------|
| Feature encoder | 2‑layer Transformer (d_model = 128) |
| NLM depth | D = 256 neurons, d_hidden = 64 |
| Max ticks | T = 64 |
| History window | M = 8 |
| Parameters | **857 K** (vocab 500) → ~**1.1 M** (vocab 1000) |
| Config | `configs/default.yaml` |

### V2 — Improved CTM

Three architectural enhancements built on V1:

| Improvement | Source | File |
|-------------|--------|------|
| **Transformer‑XL segment recurrence** — caches past KV segments for long theorem context | Dai et al. 2019 | `v2_feature_encoder.py` |
| **Universal Transformer cross‑tick residual** — residual connections across ticks for deeper propagation | Dehghani et al. 2019 | `v2_core_loop.py` |
| **GRU gating** — gated update for residual connections, stabilises deep loops | Cho et al. 2014 | `v2_core_loop.py` |

**Parameters**: ~**1.25 M** (vocab 1000) · Config: `configs/v2_default.yaml`

### V2 Key Behaviour

```python
# V1: replace z_t
z_t = z_raw  # (B, D)

# V2: residual + optional GRU gate
if use_gru_gate:
    u = sigmoid(W_gru([z_t, z_raw]))
    z_t = (1 - u) * z_t + u * z_raw
elif use_universal_residual:
    z_t = z_t + z_raw
else:
    z_t = z_raw  # fallback to V1
```

---

## Data Sources

| Source | Description | Size | Format | Status |
|--------|-------------|------|--------|--------|
| **Synthetic** | 5‑template generated proofs (theorem + application) | Configurable (default 2000) | Built‑in generator | ✅ Active |
| **Leandojo** | `cat-searcher/leandojo-benchmark-4-random` — ~250K tactic‑state pairs from mathlib4 | 250 K train / 4.3 K val / 4.5 K test | HuggingFace `datasets` | ✅ Implemented |
| **MiniF2F** | Formal‑to‑formal benchmark of 488 competition‑level theorems | 488 theorems | JSONL | ⚠️ Implemented, untested in production |

### Tokenizer

The `CTMProofTokenizer` (in `data/tokenizer.py`) supports two modes:

1. **Built‑in vocabulary** (~530 tokens) — static set of Lean 4 keywords, tactics, operators, and identifiers. Ready out of the box.
2. **BPE from corpus** — HuggingFace `tokenizers` BPE model trained on mathlib4. Default target vocab size: **8192**. Train with:

```python
from ctm import CTMProofTokenizer
tok = CTMProofTokenizer()
tok.train("corpus.txt", vocab_size=8192)
```

---

## Known Issues

### Fixed (2026-07-07)

| Issue | Fix |
|-------|-----|
| Negative cross‑entropy in logs | Log computation fixed to read `main_loss` field directly |
| `conf_head` not learning | `LAMBDA_CONF 0.1 → 1.0` |
| Dataset/test set overlap | Split logic corrected |
| Vocab mismatch on resume | Embedding layer padded with random init for new tokens |
| Synch matrix decay init off by design | Formula corrected: `init_val = log(exp(-log(r)) - 1)` |
| V2 architecture untested in production | Tests pass; full training pending |

### Residual Risks

- V2 model has never completed a full training run (architecture verified via tests only)
- Leandojo data pipeline implemented but not end‑to‑end validated in production training
- MiniF2F data pipeline untested in production
- C++ mirror covers ~30% of full architecture (NLM, synch matrix, cross‑attn, core loop, loss; feature encoder + full training loop pending)
- No Lean 4 FFI integration (planned for Iteration 2)
- Python↔C++ checkpoint compatibility not defined
- Shared server may have GPU contention from other user workloads

### Backlog

| Priority | Task |
|----------|------|
| **P1** | Leandojo end‑to‑end training run |
| **P1** | C++ complete training loop (remaining ~8 modules) |
| **P2** | Lean 4 C FFI integration (reward signal from verifier) |
| **P2** | ACT ponder cost regularisation |
| **P3** | Multi‑timescale synchrony accumulation |
| **P3** | Pre‑LN normalisation for D > 256 stability |
| **P3** | Gradient checkpointing to reduce memory |
| **P4** | C++ `config.h` complete ~15 missing fields |
| **P4** | Legacy `configs/default.yaml` cleanup |

---

## Documentation

| Document | Description |
|----------|-------------|
| `docs/ARCHITECTURE.md` | Full architecture specification (1837 lines, 71 KB) |
| `docs/HANDOVER.md` | Ralph Loop 1→2 handover (server info, known issues, backlog) |
| `docs/REUSE_CATALOG.md` | Glaubenskrieg component reuse analysis |
| `docs/REFERENCE_NOTES.md` | Sakana CTM research + Lean 4 integration notes |
| `docs/REVIEW_R1.md` | Code review findings and resolution |
| `docs/VALIDATION_R1.md` | Integration validation report |
| `docs/RECURRENT_TRANSFORMER_NOTES.md` | Survey: Universal Transformer, RMT, Transformer‑XL, Compressive, PATT, CTM |
| `prover_guide.pdf` | LaTeX project guide (990 lines, actionable plan) |

---

## Architecture at a Glance

```
CTMProverModel / CTMProverModelV2
├── FeatureEncoder / V2FeatureEncoder    →  (B, L, d_attn)  KV features
├── CrossAttentionBridge                 →  Q = action_synch, KV = features → o_t
└── CTMCoreLoop / V2CTMCoreLoop          →  core loop
    ├── SynapseModel                     →  concat(o_t, z_t) → a_t
    ├── NeuronLevelModel                 →  A_t → z_{t+1} (per-neuron private MLP)
    │   └── SuperLinear                  →  einsum("bdi,iOd->bdO")
    ├── SynchronizationMatrix            →  z_t → S_out, S_action (EMA)
    └── conf_head                        →  S_out → sigmoid confidence

Loss → main_loss (two‑tick selection) + LAMBDA_CONF × conf_loss (BCE)
```

### Loss Function

```python
# Two-tick selection loss (Sakana Eq. 11)
t1 = argmin(CE(y^t, target))     # best prediction
t2 = argmax(confidence_t)         # most confident
main_loss = (CE_{t1} + CE_{t2}) / 2

# Confidence loss
conf_loss = BCE(conf_head_logits, correct_mask)

# Total
total_loss = main_loss + 1.0 × conf_loss   # LAMBDA_CONF = 1.0
```

---

## Configuration

| Config | Purpose | vocab | epochs |
|--------|---------|-------|--------|
| `default.yaml` | V1 baseline (legacy) | 500 | 100 |
| `default_v1_continue.yaml` | V1 continued training | 1000 | 200 |
| `v2_default.yaml` | V2 with recurrence + GRU + residual | 1000 | 200 |

**Common hyperparameters:** D=256, d_hidden=64, T_max=64, M=8, d_model=128, lr=1e-4, grad_clip=1.0.
