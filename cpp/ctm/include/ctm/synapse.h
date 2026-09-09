#pragma once
#include <torch/torch.h>

#include "ctm/config.h"

namespace ctm {

// ---------------------------------------------------------------------------
// SynapseModel — Pre-activation generator for CTM core loop.
//
//   Eq.1: a^t = f_{θ_syn}(concat(z^t, o^t)) ∈ R^D
//
//   Maps concatenation of previous post-activation z^t and cross-attention
//   output o^t to the pre-activation vector a^t that feeds the NLM history.
//
//   For synapse_depth=1:  Linear(concat_dim → D) + GELU
//   For synapse_depth>1:  Linear(concat_dim → 2·D) → GELU → Linear(2·D → D) → GELU
// ---------------------------------------------------------------------------
class SynapseModelImpl : public torch::nn::Module {
 public:
    explicit SynapseModelImpl(const CTMConfig& config);

    /// Generate pre-activation vector from attention output and state.
    /// @param o_t  (B, d_input)  cross-attention output at tick t
    /// @param z_t  (B, D)        post-activations from previous tick
    /// @return a_t (B, D)        pre-activations for current tick
    torch::Tensor forward(const torch::Tensor& o_t, const torch::Tensor& z_t);

 private:
    torch::nn::Sequential mlp_{nullptr};
    int64_t D_;
    int64_t depth_;
};
TORCH_MODULE(SynapseModel);

}  // namespace ctm
