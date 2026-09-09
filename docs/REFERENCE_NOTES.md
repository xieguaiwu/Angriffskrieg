# REFERENCE NOTES — WP0b

> Purpose: Technical reference for Sakana CTM architecture, Lean 4 proof data formats, and Lean 4 C FFI.
> Generated: 2026-07-07

---

## 1. Sakana Continuous Thought Machine (CTM)

### 1.1 Overview

**Repository:** `SakanaAI/continuous-thought-machines` (Apache 2.0)  
**Paper:** arXiv:2505.05522 (NeurIPS 2025) — "Continuous Thought Machines"  
**Authors:** Luke Darlow, Ciaran Regan, Sebastian Risi, Jeffrey Seely, Llion Jones (Sakana AI)  
**Interactive demo:** https://pub.sakana.ai/ctm/

Three core innovations:
1. **Internal temporal dimension** — decoupled from input data, enables neural activity to unfold
2. **Neuron-Level Models (NLMs)** — each neuron has private weight params processing its own pre-activation history
3. **Neural Synchronization as representation** — temporal correlations between neuron activity directly encode information

### 1.2 Architecture Flow

```
Input x
  → FeatureExtractor (ResNet / ShallowWide / etc.) → KV features
  → Cross-Attention (Q=action_synch, KV=data_features)
    → o^t (attention output)
  → concat(o^t, z^t) → Synapse UNET → a^t (pre-activations)
  → Rolling history A^t ∈ R^{D×M}  
  → NLMs (per-neuron private MLP) → z^{t+1} (post-activations)
  → Synchronization Matrix S^t from post-activation histories
    → output y^t = W_out · S^t_out
    → query q^t = W_in · S^t_action  (for next tick's attention)
```

### 1.3 Mathematical Formulation

| Symbol | Meaning | Default / Notes |
|--------|---------|-----------------|
| **T** | Internal ticks | task-dependent (50–75) |
| **D** | Latent dimension (neurons) | task-dependent (e.g. 512–2048) |
| **M** | Memory length (pre-activation history window) | 10–100 |
| **d_hidden** | NLM hidden dimension | N/A (linear or 2-layer) |
| **D_out** | Output synchronization neurons | task-dependent |
| **D_action** | Action synchronization neurons | task-dependent |
| **d_input** | Attention output dimension | task-dependent |
| **n_heads** | Multi-head attention heads | task-dependent |
| **k** | Synapse model depth | 1 (MLP) or deeper (UNET) |

#### Synapse Model (Eq. 1)

$$a^t = f_{\theta_{\text{syn}}}(\text{concat}(z^t, o^t)) \in \mathbb{R}^D$$

#### Pre-activation History (Eq. 2)

$$A^t = [a^{t-M+1} \mid a^{t-M+2} \mid \cdots \mid a^t] \in \mathbb{R}^{D \times M}$$

Initial $A^{t=1}$ and $z^{t=1}$ are learnable parameters.

#### Neuron-Level Models (NLM) (Eq. 3)

Each neuron $d \in \{1,\ldots,D\}$ has a **privately parameterized** NLM $g_{\theta_d}$:

$$z^{t+1}_d = g_{\theta_d}(A^t_d)$$

Implementation: `SuperLinear` module — uses `torch.einsum('BDM,MHD->BDH', x, W)` to apply $D$ independent linear transforms in parallel.

- **Deep NLM:** `SuperLinear(M → 2·d_hidden) → GLU → SuperLinear(d_hidden → 2) → GLU → Squeeze`
- **Shallow NLM:** `SuperLinear(M → 2) → GLU → Squeeze`

#### Post-activation History (Eq. 4)

$$Z^t = [z^1 \mid z^2 \mid \cdots \mid z^t] \in \mathbb{R}^{D \times t}$$

#### Synchronization Matrix (Eq. 5)

$$S^t = Z^t \cdot (Z^t)^\intercal \in \mathbb{R}^{D \times D}$$

Naively $O(D^2)$ — sub-sampled via neuron pairing.

#### Temporal Decay (Eq. 9–10)

Learnable decay $r_{ij} \ge 0$ for each neuron pair:

$$R^t_{ij} = [\exp(-r_{ij}(t-1)), \exp(-r_{ij}(t-2)), \ldots, \exp(0)]^\intercal \in \mathbb{R}^t$$

Rescaled synchronization:

$$S^t_{ij} = \frac{(Z^t_i)^\intercal \cdot \text{diag}(R^t_{ij}) \cdot (Z^t_j)}{\sqrt{\sum_{\tau=1}^{t} R^\tau_{ij}}}$$

Implemented **recursively** (Appendix H) using exponential moving averages to avoid $O(t)$ recomputation:

```
decay_alpha = r * decay_alpha + pairwise_product     (running weighted sum)
decay_beta  = r * decay_beta  + 1                     (running normalization)
synch = decay_alpha / sqrt(decay_beta)
```

#### Outputs (Eq. 6–8)

$$y^t = W_{\text{out}} \cdot S^t_{\text{out}} \quad\text{(predictions)}$$
$$q^t = W_{\text{in}} \cdot S^t_{\text{action}} \quad\text{(attention queries)}$$
$$o^t = \text{Attention}(Q=q^t, KV=\text{FeatureExtractor}(\text{data}))$$

#### Loss Function (Eq. 11)

Per tick compute loss $L_t = \text{CrossEntropy}(y^t, y_{\text{true}})$ and certainty $C_t$ (1 − normalized entropy). Select two ticks dynamically per sample:

1. $t_1 = \arg\min(L)$ — best prediction
2. $t_2 = \arg\max(C)$ — most certain

$$\mathcal{L} = \frac{L_{t_1} + L_{t_2}}{2}$$

### 1.4 Neuron Selection Strategies

| Type | Description | Synch Size |
|------|-------------|------------|
| `first-last` | First D_out for output, last D_action for action | $D_{out/action} \cdot (D_{out/action}+1)/2$ |
| `random` | Random neuron selection, dense pairing | $D_{out/action} \cdot (D_{out/action}+1)/2$ |
| `random-pairing` (default) | Random pairs, one-to-one | $D_{out/action}$ |

### 1.5 Experimental Results

| Task | Configuration | Performance |
|------|--------------|-------------|
| 2D Mazes (39×39) | T=75, no positional embedding | Significantly beats LSTM/FF baselines |
| 2D Mazes → 99×99 | Re-application | Generalizes to larger mazes |
| ImageNet-1K | T=50, ResNet-152 backbone | 72.47% top-1, 89.89% top-5 |
| Parity (64-bit) | T varies | Learns algorithmic solution |

### 1.6 Key Design Decisions

- **No positional encoding** used for maze/ImageNet — CTM builds internal spatial representations through attention dynamics
- **Synapse UNET** (depth > 1) outperforms single-layer MLP for synaptic computation
- **Synchronization > Snapshot**: projecting from $z^t$ directly (snapshot) ties representation to task; synchronization decouples dynamics from output
- **Adaptive compute** emerges naturally from the certainty-based loss

---

## 2. Lean 4 Proof Data Formats

### 2.1 MiniF2F Dataset

**Repository:** https://github.com/facebookresearch/minif2f  
**Paper:** arXiv:2109.00110 — "MiniF2F: a cross-system benchmark for formal Olympiad-level mathematics"  
**Size:** 244 valid + 244 test problems (Lean, Isabelle, Metamath); 165 HOL Light  

**Format (Lean 4):**
```lean
theorem mathd_algebra_17
  (a : ℝ)
  (h₀ : real.sqrt (4 + real.sqrt (16 + 16 * a)) + real.sqrt (1 + real.sqrt (1 + a)) = 6) :
  a = 8 :=
begin
  sorry
end
```

**File structure:**
```
lean/
├── src/
│   ├── test/    — validation set (individual .lean files)
│   └── valid/   — test set (individual .lean files)
```

Each file contains a single `theorem` or `lemma` with:
- Imports (typically `import Mathlib` or targeted imports)
- The statement with all assumptions as explicit arguments
- A `:=` body or `begin ... end` block (filled with `sorry` for the benchmark)

**Problem categories:** AMC, AIME, IMO, high-school algebra, number theory, inequalities

### 2.2 ProofNet Dataset

**Repository:** https://github.com/zhangir-azerbayev/ProofNet  
**Original:** Lean 3 (port to Lean 4 available in DeepSeek-Prover-V1.5)  
**HuggingFace:** https://huggingface.co/datasets/hoskinson-center/proofnet  
**Size:** 371 problems  
**Domains:** Real & complex analysis, linear algebra, abstract algebra, topology  

**Data fields (JSON/HuggingFace):**
```
{
  "id": "prob_001",
  "nl_statement": "Natural language theorem statement (LaTeX)",
  "nl_proof": "Natural language proof (LaTeX, uses amsthm/amsmath/amssymb)",
  "formal_statement": "Formal theorem statement in Lean3 syntax",
  "src_header": "File header (imports, namespaces, locales)"
}
```

**Format (Lean 3, typical):**
```lean
import analysis.calculus.deriv
import analysis.calculus.mean_inequalities
open real
open_locale real

theorem imo_1987_p2
  (x y z : ℝ)
  (h : x^2 + y^2 + z^2 = 1) :
  x*y + y*z + z*x ≥ -1/2 :=
```

### 2.3 Lean 4 Tactic Vocabulary (Core)

From the Lean 4 source at `Lean/Parser/Tactic.lean` and `Init/Tactics.lean`, the core tactic syntax:

| Tactic | Syntax | Description |
|--------|--------|-------------|
| `intro` | `intro x` | Introduces a hypothesis |
| `intros` | `intros` | Repeatedly applies intro |
| `apply` | `apply h` | Applies a hypothesis/theorem to goal |
| `exact` | `exact h` | Closes goal with exact term |
| `refine` | `refine ?_` | Partial application with holes |
| `rw` | `rw [h]` | Rewrite using equality |
| `simp` | `simp [h]` | Simplification |
| `cases` | `cases h` | Case analysis on inductive type |
| `induction` | `induction h` | Induction on inductive type |
| `split` | `split` | Splits conjunction/ exist into subgoals |
| `left` / `right` | `left` | Choose left/right side of disjunction |
| `constructor` | `constructor` | Apply constructor of inductive type |
| `have` | `have h : P := by ...` | Introduces an intermediate fact |
| `let` | `let x := t` | Define a local constant |
| `calc` | `calc ...` | Chain of equational reasoning |
| `by_cases` | `by_cases h : P` | Case split on proposition |
| `by_contra` | `by_contra h` | Proof by contradiction |
| `omega` | `omega` | Linear arithmetic solver |
| `nlinarith` | `nlinarith` | Nonlinear arithmetic |
| `ring` | `ring` | Ring expression normalization |
| `field_simp` | `field_simp` | Field simplification |
| `positivity` | `positivity` | Positivity prover |
| `aesop` | `aesop` | Automated proof search |
| `grind` | `grind` | SAT/SMT-style reasoning |
| `exfalso` | `exfalso` | Replace goal with False |
| `revert` | `revert h` | Move hypothesis into goal |
| `generalize` | `generalize h : x = y` | Generalize over a term |
| `simpa` | `simpa [h]` | Simplify + assumption in one step |
| `dsimp` / `simp` | `dsimp` | Definitional simplification |
| `omega` | `omega` | Presburger arithmetic |
| `rfl` | `rfl` | Reflexivity (definitional equality) |
| `trivial` | `trivial` | Trivial proposition |
| `assumption` | `assumption` | Find matching hypothesis |
| `dec_trivial` | `dec_trivial` | Decidable proposition by computation |
| `native_dec_trivial` | `native_dec_trivial` | Native code decidable check |
| `norm_num` | `norm_num` | Normalize numerical expressions |
| `omega` | `omega` | Linear arithmetic for Nat/Int |

**Tactic notation in grammar:** `tacticSeq` allows sequences separated by `;` or newlines, optionally grouped with `{ ... }` or `·` (bullet).

**Bracketed tactics:** `tacticSeqBracketed` for `match`, `if`, `by` blocks.

### 2.4 Theorem Statement Tokenization

Lean 4 uses a **macro-based** parser — tokens include:

1. **Keywords:** `theorem`, `lemma`, `def`, `example`, `have`, `show`, `by`, `:=`, `:`, `→` (`->`), `∀` (`forall`), `∃` (`exists`), `∧` (`/\`), `∨` (`\/`), `¬` (`not`), `↔` (`<->`), `:=`
2. **Identifiers:** Unicode-aware, include operators (backtick notation for custom syntax)
3. **Literals:** `Nat` (unboxed small ints ≤ 2⁶³−1, big ints with GMP), `String`, `Char`
4. **Brackets:** `( )`, `{ }`, `[ ]`, `⟨ ⟩` (angular brackets for anonymous constructors)
5. **Tactic keywords** (as listed above)

**Tokenization approach (for ML models):**
- Byte-Pair Encoding (BPE) or SentencePiece on concatenated Lean source
- Common approach: train tokenizer on `mathlib` corpus
- Replit et al. use additional tokens for whitespace-sensitive tactic block structure
- Special tokens: `<|begin|>`, `<|end|>`, `<|hole|>` for proof state representation

---

## 3. Lean 4 C FFI

### 3.1 Available Libraries (Lean 4.30.0)

```
/home/.../lib/lean/
├── libleanshared.so        (Lean runtime shared library)
├── libleanshared_1.so      (Lean runtime shared library part 1)
├── libleanshared_2.so      (Lean runtime shared library part 2)
├── libLean.a               (Static Lean library)
├── libLeanc.a              (Static Leanc library)
├── libLeanChecker.a        (Static Lean checker library)
├── libLeanIR.a             (Static Lean IR library)
├── libInit_shared.so        (Lean init shared library)
├── libLake_shared.so       (Lake shared library)
```

### 3.2 `lean.h` API — Key Categories

Located: `/home/.../include/lean/lean.h` (3317 lines)

#### Object System
```c
// Object header: reference counting + tag dispatch
typedef struct {
    int      m_rc;
    unsigned m_cs_sz:16;
    unsigned m_other:8;
    unsigned m_tag:8;
} lean_object;

// Tag values (u8)
#define LeanMaxCtorTag  243   // Constructor objects
#define LeanPromise     244
#define LeanClosure     245
#define LeanArray       246
#define LeanStructArray 247
#define LeanScalarArray 248
#define LeanString      249
#define LeanMPZ         250
#define LeanThunk       251
#define LeanTask        252
#define LeanRef         253
#define LeanExternal    254

// Calling conventions
typedef lean_object * lean_obj_arg;    // Standard (consumes RC)
typedef lean_object * b_lean_obj_arg;  // Borrowed (doesn't consume RC)
typedef lean_object * u_lean_obj_arg;  // Unique (non-shared)
typedef lean_object * lean_obj_res;    // Standard result
typedef lean_object * b_lean_obj_res;  // Borrowed result
```

#### Memory Management
```c
lean_object * lean_alloc_small_object(unsigned sz);
lean_object * lean_alloc_object(size_t sz);
void lean_free_object(lean_object * o);

// Reference counting
void lean_inc_ref(lean_object * o);   // increment RC
void lean_dec_ref(lean_object * o);   // decrement RC (free if 0)
void lean_inc(lean_object * o);       // scalar-safe inc
void lean_dec(lean_object * o);       // scalar-safe dec

// Scalar boxing (tagged pointers)
static inline bool lean_is_scalar(lean_object * o);
static inline lean_object * lean_box(size_t n);      // box a Nat
static inline size_t lean_unbox(lean_object * o);    // unbox a Nat
```

#### Constructor Objects
```c
lean_object * lean_alloc_ctor(unsigned tag, unsigned num_objs, unsigned scalar_sz);
b_lean_obj_res lean_ctor_get(b_lean_obj_arg o, unsigned i);
void lean_ctor_set(b_lean_obj_arg o, unsigned i, lean_obj_arg v);
```

#### Closures
```c
lean_obj_res lean_alloc_closure(void * fun, unsigned arity, unsigned num_fixed);
lean_obj_res lean_apply_1(lean_object* f, lean_object* a1);
lean_obj_res lean_apply_2(lean_object* f, lean_object* a1, lean_object* a2);
// ... up to lean_apply_16
lean_obj_res lean_apply_n(lean_object* f, unsigned n, lean_object** args);
```

#### Arrays
```c
lean_obj_res lean_alloc_array(size_t size, size_t capacity);
size_t lean_array_size(b_lean_obj_arg o);
b_lean_obj_res lean_array_get_core(b_lean_obj_arg o, size_t i);
lean_object * lean_array_push(lean_obj_arg a, lean_obj_arg v);
```

#### Strings
```c
lean_obj_res lean_mk_string(char const * s);
char const * lean_string_cstr(b_lean_obj_arg o);
size_t lean_string_len(b_lean_obj_arg o);
```

#### External Objects (for wrapping C data)
```c
typedef struct {
    lean_external_finalize_proc m_finalize;
    lean_external_foreach_proc  m_foreach;
} lean_external_class;

lean_external_class * lean_register_external_class(
    lean_external_finalize_proc, lean_external_foreach_proc);

lean_object * lean_alloc_external(lean_external_class * cls, void * data);
void * lean_get_external_data(lean_object * o);
```

#### Error Handling
```c
void lean_panic(char const * msg, bool force_stderr);
LEAN_NORETURN void lean_internal_panic(char const * msg);
LEAN_NORETURN void lean_internal_panic_out_of_memory(void);
```

### 3.3 Embedding Lean 4 as a Shared Library

**Linking command (example):**
```bash
gcc -o host_program host.c \
    -L /path/to/lean/lib/lean \
    -lleanshared -lLeanc -lInit_shared \
    -I /path/to/lean/include/lean \
    -Wl,-rpath,/path/to/lean/lib/lean
```

**Initialization sequence:**
```c
#include "lean.h"

int main(int argc, char** argv) {
    // 1. Initialize Lean runtime (optional, auto-initialized by global ctors)
    lean_init_task_manager();
    
    // 2. Load any required shared libraries
    //    (done automatically if linked at compile time)
    
    // 3. Call exported Lean functions (they have C-compatible ABIs)
    //    Each exported Lean function 'foo' generates:
    //    lean_object* l_foo(lean_object* arg1, lean_object* arg2, ...);
    
    // 4. Manage Lean objects
    lean_object* result = l_my_lean_function(lean_box(42));
    // result is a lean_obj_res (standard, caller owns RC)
    
    // 5. Use the result
    if (!lean_is_scalar(result)) {
        // handle boxed result
    }
    size_t val = lean_unbox(result);
    lean_dec(result);  // must decrement RC
    
    // 6. Cleanup
    lean_finalize_task_manager();
    return 0;
}
```

**Key points:**
- `@[extern]` functions in Lean generate C-callable symbols with the `l_` prefix
- `@[export]` functions in Lean generate externally visible C symbols
- All Lean values are `lean_object*` (tagged pointer: odd=small Nat, even=heap pointer)
- The caller is responsible for reference counting of return values
- Arguments follow "standard" convention (consumed) or "borrowed" (not consumed)

### 3.4 Minimal Verification Example

**Lean side** (`check_theorem.lean`):
```lean
@[export verify_add_comm]
def verify_add_comm (n : Nat) : Bool :=
  n + 0 = n
```

**C side** (`host.c`):
```c
#include "lean.h"
#include <stdio.h>

// Declaration of exported Lean function
lean_object* l_verify_add_comm(lean_object* n);

int main() {
    // Test with n=5
    lean_object* n = lean_box(5);
    lean_object* result = l_verify_add_comm(n);
    
    // Result is a Lean Bool (Nat 0 or 1)
    if (lean_unbox(result) == 1) {
        printf("Theorem holds for n=5\n");
    } else {
        printf("Theorem fails for n=5\n");
    }
    
    lean_dec(result);
    return 0;
}
```

**Build:**
```bash
lean --c verify.lean -o verify.c
leanc -c verify.c -o verify.o
gcc -o host host.c verify.o \
    -L /home/.../lean/lib/lean -lleanshared \
    -I /home/.../lean/include/lean \
    -Wl,-rpath,/home/.../lean/lib/lean
```

---

## 4. Reference Links

### CTM
- GitHub: https://github.com/SakanaAI/continuous-thought-machines
- Paper: https://arxiv.org/abs/2505.05522 (arXiv) / https://pub.sakana.ai/ctm/paper (extended)
- Interactive demo: https://pub.sakana.ai/ctm/
- Blog: https://sakana.ai/ctm/

### Lean 4
- GitHub: https://github.com/leanprover/lean4
- Manual: https://lean-lang.org/doc/reference/4.30.0/
- Lean 4.30.0 installed at: ~/.elan/toolchains/leanprover--lean4---v4.30.0/
- Lean C API: ~/.elan/toolchains/leanprover--lean4---v4.30.0/include/lean/lean.h
- Shared library: ~/.elan/toolchains/leanprover--lean4---v4.30.0/lib/lean/libleanshared.so

### Datasets
- MiniF2F: https://github.com/facebookresearch/minif2f (arXiv:2109.00110)
- ProofNet: https://github.com/zhangir-azerbayev/ProofNet (arXiv:2302.12433)
- ProofNet HF: https://huggingface.co/datasets/hoskinson-center/proofnet
- DeepSeek-Prover-V1.5 (Lean 4 port of ProofNet): https://github.com/deepseek-ai/DeepSeek-Prover-V1.5
