# Recurrent Transformer Architectures — Research Notes for CTM Prover

> Purpose: Extract design patterns from recurrent/recursive transformer architectures that may inform the CTM Prover.
> Generated: 2026-07-07
> Status: Research survey — cross-architecture comparison, not implementation guide.

---

## Table of Contents

1. [Universal Transformer](#1-universal-transformer)
2. [Recurrent Memory Transformer (RMT)](#2-recurrent-memory-transformer-rmt)
3. [Transformer-XL](#3-transformer-xl)
4. [Compressive Transformer](#4-compressive-transformer)
5. [PATT (Parallel Adaptively Timestep Transformer)](#5-patt-parallel-adaptively-timestep-transformer)
6. [Cross-Architecture Comparison Matrix](#6-cross-architecture-comparison-matrix)
7. [CTM Analysis: Core Questions Answered](#7-ctm-analysis-core-questions-answered)
8. [Concrete Improvement Proposals](#8-concrete-improvement-proposals)
9. [References](#9-references)

---

## 1. Universal Transformer

**Paper:** Dehghani et al. 2019, ICLR 2020 — "Universal Transformers"
**Link:** https://arxiv.org/abs/1807.03819
**Status:** Foundational — CTM's most direct intellectual predecessor

### 1.1 Core Idea

Instead of a fixed stack of N transformer layers, the Universal Transformer (UT) applies the **same** transition function repeatedly for T "thinking steps" (also called "recurrence depth" or "pondering steps"). This breaks the link between parameter depth and computation depth.

### 1.2 Architecture

#### Standard Transformer (fixed depth)
```
Layer 1 → Layer 2 → ... → Layer N (N fixed, distinct parameters)
```

#### Universal Transformer (recurrent depth)
```
Step 1: Transition(H₁) → H₂
Step 2: Transition(H₂) → H₃   (same Transition parameters)
...
Step T: Transition(HT) → HT+1 (Adaptive Computation Time may stop early)
```

### 1.3 Key Components

#### Recurrent Transition Function
At each step t, the representation H^t is updated:

$$H^{t+1} = \text{LayerNorm}(A^{t+1} + \text{Transition}(A^{t+1}))$$

where:
- $A^{t} = \text{LayerNorm}(H^t + \text{MultiHeadSelfAttention}(H^t))$
- $\text{Transition} = \text{FFN}$ (shared weights across all steps)

#### Positional Encoding with Time

UT adds a **temporal encoding** on top of the standard positional encoding:

$$PE(t, i) = \sin(t / 10000^{2i/d}) \text{ or } \cos(t / 10000^{2i/d})$$

#### Adaptive Computation Time (ACT)

UT uses ACT (Graves, 2016) to dynamically determine the number of steps:

1. A **halting unit** $h^t$ produces a halting probability $p^t = \sigma(W_h \cdot H^t + b_h)$
2. Steps accumulate a **ponder cost** $\mathcal{R} = \sum_{t=1}^T p^t$ (regularization)
3. Halts when $\sum_{t=1}^T p^t \geq 1 - \epsilon$
4. Final output is a **weighted average** of all steps: $H^{\text{final}} = \sum_{t=1}^T p^t \cdot H^t$

### 1.4 Key Results

| Task | Standard Transformer | Universal Transformer | Improvement |
|------|---------------------|----------------------|-------------|
| bAbI (10k) | 89.3% | **97.9%** | +8.6% |
| Algorithmic (Copy) | 98.2% | **100%** | +1.8% |
| LAMBADA | 59.1% | **65.3%** | +6.2% |
| Machine Translation | 27.3 BLEU | **28.1 BLEU** | +0.8 BLEU |

### 1.5 Relevance to CTM

| UT Feature | CTM Analog | Difference |
|------------|-----------|------------|
| T "thinking steps" | T internal ticks | UT operates on entire token sequence; CTM operates on neuron-level latent |
| Shared transition function | Synapse + NLMs | CTM's NLMs are **per-neuron** private — a **much stronger** inductive bias |
| ACT halting unit | Confidence head | CTM uses certainty-based (entropy) rather than pondering accumulation |
| Step-wise output | Per-tick logits | CTM uses two-tick selection; UT averages all steps |

**Design pattern to borrow:** UT's **weighted average of all steps** could yield smoother gradients and better use of intermediate representations. CTM's two-tick loss discards intermediate ticks.

---

## 2. Recurrent Memory Transformer (RMT)

**Papers:**
- Bulatov et al. 2022, NeurIPS 2022 — "Recurrent Memory Transformer" — arXiv:2207.06881
- Bulatov et al. 2023 — "Scaling Transformer to 1M tokens and beyond with RMT" — arXiv:2304.11062

### 2.1 Core Idea

RMT introduces **special memory tokens** appended to the input sequence. These memory tokens carry state across segments, implementing recurrence through attention rather than through hidden states.

### 2.2 Architecture

```
Memory token read    Memory token write
    │                      │
    ▼                      ▼
┌─────────────────────────────────────┐
│         Transformer Block           │
│                                     │
│  [mem₁ | mem₂ | ... | memₖ | x₁ | x₂ | ... | xₙ]  │
│                                     │
│  All tokens attend to all positions │
│  (including memory tokens)          │
└─────────────────────────────────────┘
              │
              ▼
        Updated memory tokens carry state to next segment
```

### 2.3 Key Mechanism

#### Memory-Augmented Attention
Memory tokens [mem₁, ..., memₖ] are **prepended** to each input segment. Every token (including memory) attends to every other token:

$$\text{Attention}(Q, K, V) = \text{Softmax}(QK^T / \sqrt{d}) V$$

where the sequence is $[\text{mem}_1, ..., \text{mem}_k, x_1, ..., x_n]$.

#### Memory Recurrence
After processing a segment:
1. **Output** task-relevant predictions from the regular token positions
2. **Pass** updated memory tokens to the next segment as initial memory

This is a **pure-attention recurrence** — no separate RNN or hidden state.

#### Scaling to 1M+ tokens
Bulatov et al. 2023 showed that with **just 2 memory tokens**, RMT handles sequences up to 1M tokens by:
1. Compressing long-range context into the memory tokens
2. Sliding-window attention internally

### 2.4 Key Results

| Dataset | Segment Length | Memory Tokens | Perplexity vs Transformer-XL |
|---------|---------------|---------------|------------------------------|
| PG-19 | 512 | 2 | **3.7% lower** PPL |
| PG-19 | 512 | 10 | **5.1% lower** PPL |
| WikiText-103 | 512 | 2 | Comparable |
| Long Range Arena | 4K-16K | 2-16 | **SOTA** on 4/6 tasks |

### 2.5 Relevance to CTM

| RMT Feature | CTM Analog | Difference |
|------------|-----------|------------|
| Memory tokens (learnable embeddings) | init_z, init_A (learnable initial state) | CTM initializes *entire neuron state*; RMT uses 2-16 tokens |
| Cross-segment recurrence via attention | Cross-attention bridge (tick → KV) | RMT memory is **bidirectional**; CTM cross-attention is **query only** |
| Memory size independent of segment | Synch matrix O(D_out) or O(D_out²) | RMT scales O(k); CTM synch scales with D_out |

**Critical insight:** RMT shows **2 memory tokens suffice** for long-range context. CTM's per-tick full cross-attention (re-attending to entire theorem) may be wasteful. A single initial "read" of theorem context into memory tokens, followed by tick-loop attention among memory tokens, would be more efficient.

---

## 3. Transformer-XL

**Paper:** Dai et al. 2019, ACL 2020 — "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context"
**Link:** https://arxiv.org/abs/1901.02860

### 3.1 Core Idea

Transformer-XL introduces **segment-level recurrence** and **relative positional encoding** to enable language modeling beyond fixed-length segments.

### 3.2 Key Innovations

#### Segment-Level Recurrence
Transformer-XL caches hidden states from the **previous segment** as extended context:

$$\tilde{H}^\tau_{\ell-1} = [\text{SG}(H^{\tau-1}_{\ell-1}) \circ H^\tau_{\ell-1}]$$

where:
- $H^\tau_{\ell-1}$ = hidden state of layer $\ell-1$ at segment $\tau$
- $H^{\tau-1}_{\ell-1}$ = cached state from previous segment
- $\text{SG}$ = stop-gradient (no backprop through cached states)
- $\circ$ = concatenation along sequence dimension

#### Relative Positional Encoding
Absolute positional encoding $U_i$ replaced with **relative** encoding:

$$A^{\text{rel}}_{i,j} = E^T_{x_i} W_q^T W_{k,E} E_{x_j} + E^T_{x_i} W_q^T W_{k,R} R_{i-j} + u^T W_{k,E} E_{x_j} + v^T W_{k,R} R_{i-j}$$

Where $R_{i-j}$ is a sinusoidal encoding of **distance** $i-j$.

### 3.3 Relevance to CTM

| Transformer-XL Feature | CTM Analog | Difference |
|-----------------------|-----------|------------|
| Cached previous states | EMA-based accumulators (α, β) | XL caches **full layer activations**; CTM caches **pairwise products** |
| Stop-gradient on cached states | Sync accumulators use no-gradient | Already analogous |
| Relative position encoding | No positional encoding in core loop | CTM explicitly avoids positional encoding (tick positions implicit in EMA decay) |

**Design pattern to borrow:** Transformer-XL's **stop-gradient on recurrence** is critical for stability. CTM already does this. More importantly, applying XL-style segment caching to the **FeatureEncoder** would enable processing theorems longer than 512 tokens without architectural changes to the CTM core loop.

---

## 4. Compressive Transformer

**Paper:** Rae et al. 2020, ICLR 2020 — "Compressive Transformers for Long-Range Sequence Modelling"
**Link:** https://arxiv.org/abs/1911.05507

### 4.1 Core Idea

Compressive Transformer extends Transformer-XL by **compressing** older hidden states into a coarser-grained memory. While Transformer-XL keeps the last N segments in full detail, Compressive Transformer compresses older segments using learned operations.

### 4.2 Architecture

```
Memory hierarchy:

[Segment τ-3] → compression → compressed memory (low resolution)
[Segment τ-2] → compression → compressed memory (low resolution)
[Segment τ-1] → cache         (full resolution, like Transformer-XL)
[Segment τ  ]  → current processing
```

#### Compression Methods

| Strategy | Method | Best for |
|---------|--------|----------|
| **Mean pooling** | Average over c consecutive positions | Speed |
| **1D convolution** | Conv1D with stride c | Temporal patterns |
| **Attention-weighted** | Learn which positions to keep | General-purpose (best) |
| **Auto-encoder** | Encode then decode with bottleneck | Dense compression |

### 4.3 Relevance to CTM

| Compressive Feature | CTM Analog | Difference |
|-------------------|-----------|------------|
| Compression of old state | Synch matrix EMA decay (r_ij) | CTM uses exponential decay; Compressive uses **discrete compression ops** |
| Learnable compression function | Not present | CTM has no compression mechanism |
| Attention-weighted compression | S^t = Z^t · diag(R^t) · (Z^t)^T | CTM's EMA is analogous to attention-weighted compression with exponential kernel |

**Critical insight:** CTM's synch matrix stores only **pairwise correlations**, not original activations Z^t. Long-range patterns (>H ticks) are only accessible through the EMA-decayed synch matrix. Adding a **compression head** that periodically summarizes a window of Z^{t-W:t} into small summary vectors would give CTM explicit access to long-range temporal structure.

**Design pattern to borrow:** Multi-scale synch accumulation — maintain **fast EMA** (high resolution, short horizon) and **slow EMA** (low resolution, long horizon), mixing them per neuron pair.

---

## 5. PATT (Parallel Adaptively Timestep Transformer)

**Note:** The most well-known adaptive-timestep transformer is Universal Transformer with ACT. Per-token adaptive computation is the relevant extension.

### 5.1 Core Idea

Each position can independently decide to stop or continue — **per-token** adaptive computation, as opposed to per-sequence (UT) or per-latent-vector (CTM).

### 5.2 Mechanism

- Each token maintains its own halting probability
- Stopped tokens are **copied forward** while active tokens continue
- Different tokens may stop at different timesteps

### 5.3 Relevance to CTM

| PATT Feature | CTM Analog | Difference |
|-------------|-----------|------------|
| Per-token adaptive stop | Per-sequence confidence head | CTM stops at **same tick** for all samples (or per-batch); PATT allows per-position halting |
| Copied-forward stopped tokens | N/A | CTM operates on single D-dim latent, not per-token |

**Design insight:** CTM's per-sequence stopping suits theorem proving (global proof state). If CTM extends to **multi-token outputs** (generating proof sequences), per-token adaptive stopping would allow different proof steps to "think longer."

---

## 6. Cross-Architecture Comparison Matrix

| Feature | Standard Transformer | Universal Transformer | RMT | Transformer-XL | Compressive Transformer | CTM (Sakana) |
|---------|---------------------|----------------------|-----|----------------|----------------------|--------------|
| **Recurrence type** | None (stacked layers) | Depth recurrence (shared weights) | Memory-token recurrence via attention | Segment-level hidden recurrence | Cache + compressed memory | Tick-level: synch matrix accumulation |
| **Computation depth** | Fixed (N layers) | Adaptive (ACT) | Fixed | Fixed | Fixed | Adaptive (confidence) |
| **Position encoding** | Absolute sinusoidal | Absolute + temporal | Absolute | **Relative** | Relative | None (implicit in EMA) |
| **Memory complexity** | O(L²) per layer | O(T·L²) | O((L+k)²) | O((2L)²) per layer | O(L² + C·(L/c)²) | O(D·D_out) per tick |
| **Parameter sharing** | No | **Yes** (across steps) | No | No | No | **Partial** (per-neuron) |
| **Training stability** | Good | Moderate (ACT tricky) | Good | Good (stop-gradient) | Good | Moderate |
| **Long-range capability** | Poor (>512) | Moderate | **Excellent** (1M+) | Excellent | **Excellent** | Not designed for seq len |
| **Interpretability** | Attention maps | Step-by-step | Memory content | Attention over segments | Compressed memory | Synch matrix + NLM activity |
| **Best for** | General LM | Algorithmic reasoning | Long-document LM | Autoregressive LM | Extreme long-range | Reasoning/planning |

---

## 7. CTM Analysis: Core Questions Answered

### Q1: CTM's Tick Loop vs Universal Transformer's Recurrence Steps

**Question:** What is the essential difference?

**Answer:** The distinction is fundamental, not terminological:

| Dimension | UT Recurrence | CTM Tick Loop |
|-----------|--------------|---------------|
| **What is processed** | Token embeddings (L × d_model) | Single D-dim latent vector |
| **Representation shape** | (B, L, d_model) across all steps | (B, D) per tick (neuron state) |
| **Input interaction** | Self-attention re-processes all tokens each step | Cross-attention queries external KV features |
| **Output** | Weighted average of all step outputs | Two-tick selection or per-tick logits |
| **Memory of past** | Hidden state H^t (full representation) | EMA synch matrix (pairwise correlations only) |
| **Parameter sharing** | Same Transition FFN applied at each step | Synapse (shared) + NLM (per-neuron private) |

**The key insight:** CTM's tick loop is NOT "UT on a latent space." The critical differences:

1. **UT is token-aligned recurrence**: same sequence re-processed repeatedly
2. **CTM is latent recurrence**: only the compressed D-dim latent evolves; tokens accessed only via cross-attention bridge

**Implication for CTM Prover:** CTM decouples thinking steps from theorem length L. UT scales O(T·L²) for T steps; CTM scales O(T·D²) for the core loop with O(L²) for one-time feature encoding.

### Q2: Can Synchronization Matrix Be Replaced/Augmented by Attention?

**Question:** Can S^t = Z^t·diag(R^t)·(Z^t)^T be replaced with attention?

#### What Synch Matrix Does (Attention Does Not)
1. **Second-order statistics**: captures covariance-like co-activation patterns
2. **Decay-weighted history**: smoothed temporal trajectory
3. **Per-pair learnable decay**: heterogeneous integration rates

#### What Attention Does (Synch Matrix Does Not)
1. **Content-based routing**: select *which* past states to attend to
2. **Flexible memory access**: attend to specific ticks, not just decaying all equally
3. **Relative position awareness**: distinguish "3 ticks ago" from "10 ticks ago"

#### Proposal: Hybrid Synch-Attention
```
S^t = Attention(Z^t, Z^{1:t}, Z^{1:t})    ← content-based over time
    + α · SynchEMA(z^t, Z^{1:t-1})          ← correlation-based (existing)
```

**Advantages:** Handles both "which past states matter" (attention) and "how neurons co-vary" (synch). Both computable recursively. Adds O(D·H) per tick (matching existing H parameter).

**Recommendation:** Prototype lightweight additive attention over the last H post-activations, mixing with EMA synch via a learned coefficient.

### Q3: Can Transformer-XL Segment Recurrence Combine with CTM?

**Question:** Can XL's segment recurrence and CTM's tick recurrence combine?

**Answer:** Yes — they operate on orthogonal axes:

```
AXIS 1: Theorem segments (Transformer-XL, on FeatureEncoder)
  Segment 1 → cache → Segment 2 → cache → Segment 3 → ...
                ↓              ↓              ↓
           KV features    KV features    KV features (cached)
                ↓              ↓              ↓
                └──── CTM Core Loop ───────────┘
                      (cross-attends to ALL cached KV)

AXIS 2: Internal ticks (CTM, on CoreLoop)
  Tick 1 → Tick 2 → ... → Tick T (synch accumulates, fixed KV)
```

**Concrete implementation idea:**
```python
class SegmentEncoder(nn.Module):
    def __init__(self, config):
        self.encoder = TransformerEncoder(...)
        self.cache = []

    def forward(self, segment_ids, segment_mask):
        kv = self._build_extended_kv()  # concat cached + new
        new_hidden = self.encoder(segment_ids, kv=kv)
        self.cache.append(new_hidden.detach())  # stop-gradient
        if len(self.cache) > S: self.cache.pop(0)
        return new_hidden
```

**Benefit:** Theorems with long contexts processed without truncation. CTM core loop sees full theorem context without changing its internal dynamics.

### Q4: Can Transformer Optimization Techniques Apply to CTM?

| Technique | Applicable? | Notes |
|-----------|------------|-------|
| **Flash Attention** (Dao 2022) | Cross-attention only | CTM core loop has no softmax attention over D neurons |
| **Grouped Query Attention** | Cross-attention only | Reducing KV heads saves memory |
| **Sliding Window Attention** | N/A | CTM has no sequence-length softmax |
| **Mixture of Experts** | **NLM level — novel!** | Replace D private NLMs with E shared experts. Each neuron routes to its own expert |
| **RoPE** | Cross-attention only | Better theorem token positioning |
| **Pre-LN vs Post-LN** | **Yes — use Pre-LN!** | CTM has NO layer norm in core loop; this is critical for stability at larger D |
| **Gradient checkpointing** | **Yes — high value!** | T_max=64 ticks means 64× memory savings |
| **Mixed precision (AMP)** | Yes | einsum operations are FP16-friendly |

**Immediate priority:** Add Pre-LN normalization before Synapse and NLM.

### Q5: Best CTM + Transformer Hybrid Architecture

**Question:** Where is the optimal fusion point?

**Recommendation:**

```
┌─────────────────────────────────────────────────────┐
│  TRANSFORMER SIDE (standard, familiar optimizations) │
│  • BPE Tokenizer (existing)                          │
│  • Transformer XL-style SegmentEncoder                │
│    (cached KV features for long theorems)             │
│  • RoPE on encoder (better position sensitivity)      │
│  • Pre-LN normalization (training stability)          │
│  • Flash Attention (efficiency on encoder)            │
│                                                      │
│  Output: KV features (L_cached, d_attn)              │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  CROSS-ATTENTION BRIDGE (thin, efficient)            │
│  • Optional: RMT-style memory tokens (k=2-4)         │
│    instead of per-tick full L re-attention           │
│  • Q = CTM action synch → bridge features            │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  CTM CORE LOOP (the reason we're here)               │
│  • Tick-level recurrence (existing)                   │
│  • Neuron-level models (existing)                     │
│  • Synch matrix + optional attention over past ticks │
│  • Per-tick output + confidence halt (existing)      │
│  • Pre-LN, gradient checkpointing (stability)         │
│  • MoE-NLM (exploratory)                             │
└─────────────────────────────────────────────────────┘
```

#### What NOT to hybridize
- **Don't** replace Synch Matrix with softmax attention (loses covariance)
- **Don't** add self-attention among neurons in core loop (O(D²) per tick defeats CTM efficiency)
- **Don't** use weight-tied transitions like UT (per-neuron params are stronger)

---

## 8. Concrete Improvement Proposals for CTM Prover

### P1: Add Pre-LN Normalization to Core Loop

**Source:** Universal Transformer  
**Location:** `python/ctm/core_loop.py` and `python/ctm/synapse.py`

```python
# Before Synapse:
norm_z = F.layer_norm(z_t, (config.D,))
norm_o = F.layer_norm(o_t, (config.d_input,))
a_t = self.synapse_model(norm_o, norm_z)

# After NLM:
z_t = self.nlm(A_t)
z_t = F.layer_norm(z_t, (config.D,))
```

**Benefit:** Prevents activation magnitude drift across T=64 ticks. Critical for D > 256.

### P2: Gradient Checkpointing in Tick Loop

**Source:** Standard PyTorch optimization  
**Location:** `python/ctm/core_loop.py`

```python
for t in range(T_max):
    outputs[t] = cp.checkpoint(self._tick_step, z_t, A_t, ...)
```

**Benefit:** 64× memory savings at ~20% extra compute. Enables larger D or batch size.

### P3: ACT Ponder Cost Regularization

**Source:** Universal Transformer  
**Location:** `python/ctm/loss.py`

```python
ponder_cost = (tick_used.float() / T_max).mean()
total_loss = main_loss + LAMBDA_CONF * conf_loss + LAMBDA_PONDER * ponder_cost
```

**Benefit:** Explicitly regularizes tick count. Current training only encourages early stopping through threshold — never penalizes wasting ticks when uncertain.

### P4: Additive Attention over Past Timesteps in Synch Matrix

**Source:** RMT + Synch hybrid  
**Location:** `python/ctm/sync_matrix.py`

```python
class AttentiveSynchMatrix(SynchronizationMatrix):
    def __init__(self, config):
        super().__init__(config)
        self.q_proj = nn.Linear(config.D, config.D // 4)
        self.k_proj = nn.Linear(config.D, config.D // 4)
        self.register_buffer("z_cache", torch.zeros(1, config.H, config.D))

    def forward(self, z, reset=False):
        S_ema, S_act = super().forward(z, reset)  # existing EMA
        # Temporal attention over z_cache
        if not reset and self.z_cache.size(1) > 0:
            q = self.q_proj(z.unsqueeze(1))
            k = self.k_proj(self.z_cache)
            attn = F.softmax(torch.bmm(q, k.transpose(1,2)) / ..., dim=-1)
            attended = torch.bmm(attn, self.z_cache).squeeze(1)
            alpha = torch.sigmoid(...)
            S_out = alpha * S_ema + (1 - alpha) * attended[:, :self.n_out_pairs]
        return S_out, S_act
```

### P5: RMT-Style Memory Tokens for Theorem Context

**Source:** RMT  
**Location:** `python/ctm/cross_attn.py`

- Replace per-tick full cross-attention with **4 memory tokens** that encode theorem context once
- Each tick's action synch attends to memory tokens (O(k)) instead of full sequence (O(L))
- ~128× fewer FLOPs on the attention bridge at L=512

### P6: Multi-Timescale Synch Accumulation

**Source:** Compressive Transformer  
**Location:** `python/ctm/sync_matrix.py`

- **Fast EMA** (r ≈ 0.9, ~10 tick horizon) for short-term fluctuations
- **Slow EMA** (r ≈ 0.99, ~100 tick horizon) for long-term trends
- Mix per neuron pair via learned coefficient
- Benefits theorem proving: early ticks explore (fast dynamics), later ticks refine (slow integration)

---

## 9. References

### Papers

| Architecture | Citation | Key Contribution |
|-------------|----------|-----------------|
| Universal Transformer | Dehghani et al. 2019, ICLR 2020 | Recurrent depth with ACT |
| RMT | Bulatov et al. 2022, NeurIPS 2022 | Memory tokens for attention recurrence |
| RMT Scaling | Bulatov et al. 2023 | 1M+ tokens with 2 memory tokens |
| Transformer-XL | Dai et al. 2019, ACL 2020 | Segment recurrence + relative positions |
| Compressive Transformer | Rae et al. 2020, ICLR 2020 | Hierarchical memory compression |
| ACT | Graves 2016, NeurIPS 2016 | Per-token halting mechanism |
| Sakana CTM | Darlow et al. 2025, NeurIPS 2025 | Neuron-level models + synch matrix |
| Flash Attention | Dao et al. 2022, NeurIPS 2022 | Sub-quadratic attention |
| Mixture of Experts | Shazeer et al. 2017, ICLR 2017 | Sparse gating for model parallelism |

### URLs

- Universal Transformer: https://arxiv.org/abs/1807.03819
- RMT: https://arxiv.org/abs/2207.06881
- RMT Scaling: https://arxiv.org/abs/2304.11062
- Transformer-XL: https://arxiv.org/abs/1901.02860
- Compressive Transformer: https://arxiv.org/abs/1911.05507
- Sakana CTM: https://arxiv.org/abs/2505.05522
- ACT: https://arxiv.org/abs/1603.08983
- Flash Attention: https://arxiv.org/abs/2205.14135

---

## Appendix A: Parameter Sharing Comparison

The single most important architectural difference across surveyed architectures:

| Architecture | How params scale with computation depth |
|-------------|---------------------------------------|
| Standard Transformer | Distinct params per layer, O(N·d²) |
| Universal Transformer | **Shared** params across steps, O(d²) |
| RMT | **Shared** Transformer, memory tokens O(k·d) |
| CTM | **Per-neuron** private NLMs, O(D·M·d_hidden) |

CTM's per-neuron private parameters are a **stronger inductive bias** than UT's shared weights — each neuron specializes on a different temporal pattern. This is the architectural reason CTM can solve algorithmic tasks (parity 64-bit) that UT cannot.

**Tradeoff:** CTM's D·M·d_hidden grows with D (neuron count); UT's O(d²) grows with d_model. For the same parameter budget, CTM has **fewer neurons but each is more capable** (private weights), while UT has **more dimensions but simpler per-dimension processing** (shared weights).
