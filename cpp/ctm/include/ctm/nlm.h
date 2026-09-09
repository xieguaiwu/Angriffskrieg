#pragma once
#include <torch/torch.h>

#include "ctm/config.h"

namespace ctm {

// ---------------------------------------------------------------------------
// SuperLinear — D independent linear transformations computed in one batched
//               einsum.  Equivalent to D separate nn::Linear layers, one per
//               neuron.
//
//   Shape flow:  (B, D, in_features)  ──einsum──►  (B, D, out_features)
// ---------------------------------------------------------------------------
class SuperLinearImpl : public torch::nn::Module {
 public:
    SuperLinearImpl(int64_t D,
                    int64_t in_features,
                    int64_t out_features,
                    bool bias = true);

    torch::Tensor forward(const torch::Tensor& x);

 private:
    int64_t D_;
    int64_t in_features_;
    int64_t out_features_;
    torch::Tensor weight_;  // (in_features, out_features, D)
    torch::Tensor bias_;    // (out_features, D), optional
};
TORCH_MODULE(SuperLinear);

// ---------------------------------------------------------------------------
// NeuronLevelModel — Per-neuron private MLP processing pre-activation history.
//
//   Deep NLM (default):
//     SuperLinear(M → 2·d_hidden) → GLU → SuperLinear(d_hidden → 2) → GLU → Squeeze
//
//   Shallow NLM:
//     SuperLinear(M → 2) → GLU → Squeeze
//
//   Input  A: (B, D, M)   pre-activation history
//   Output z: (B, D)       post-activation, one scalar per neuron
// ---------------------------------------------------------------------------
class NeuronLevelModelImpl : public torch::nn::Module {
 public:
    explicit NeuronLevelModelImpl(const CTMConfig& config);

    torch::Tensor forward(const torch::Tensor& A);

 private:
    CTMConfig config_;
    SuperLinear lin1_{nullptr};
    SuperLinear lin2_{nullptr};

    // Portability helper: splits x along last dim, x1 * sigmoid(x2)
    static torch::Tensor glu_impl(const torch::Tensor& x, int64_t dim);
};
TORCH_MODULE(NeuronLevelModel);

}  // namespace ctm
