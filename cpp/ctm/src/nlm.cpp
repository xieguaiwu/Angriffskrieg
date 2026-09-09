#include "ctm/nlm.h"

#include <cmath>

namespace ctm {

// =========================================================================
// SuperLinearImpl
// =========================================================================

SuperLinearImpl::SuperLinearImpl(int64_t D,
                                 int64_t in_features,
                                 int64_t out_features,
                                 bool bias)
    : D_(D),
      in_features_(in_features),
      out_features_(out_features) {
    // Weight: (in_features, out_features, D)
    weight_ = register_parameter(
        "weight",
        torch::empty({in_features, out_features, D}));
    torch::nn::init::kaiming_uniform_(weight_, std::sqrt(5.0));

    if (bias) {
        bias_ = register_parameter("bias",
                                   torch::empty({out_features, D}));
        double bound = 1.0 / std::sqrt(static_cast<double>(in_features));
        torch::nn::init::uniform_(bias_, -bound, bound);
    }
}

torch::Tensor SuperLinearImpl::forward(const torch::Tensor& x) {
    // x:          (B, D, in_features)
    // weight:     (in_features, out_features, D)
    // → result:   (B, D, out_features)   via  einsum("bdi,iOd->bdO")
    auto out = torch::einsum("bdi,iOd->bdO", {x, weight_});

    if (bias_.defined()) {
        // bias is (out_features, D); transpose & unsqueeze to (1, D, out_features)
        // so it broadcasts correctly against (B, D, out_features)
        out = out + bias_.t().unsqueeze(0);
    }
    return out;
}

// =========================================================================
// NeuronLevelModelImpl
// =========================================================================

NeuronLevelModelImpl::NeuronLevelModelImpl(const CTMConfig& config)
    : config_(config) {
    if (config_.nlm_type == "deep") {
        // Layer 1: M → 2*d_hidden  (GLU halves to d_hidden)
        lin1_ = SuperLinear(config_.D, config_.M, 2 * config_.d_hidden, true);
        // Layer 2: d_hidden → 2    (GLU halves to 1, then squeezed)
        lin2_ = SuperLinear(config_.D, config_.d_hidden, 2, true);
        register_module("lin1", lin1_);
        register_module("lin2", lin2_);
    } else {
        // Shallow: M → 2  (GLU halves to 1, then squeezed)
        lin1_ = SuperLinear(config_.D, config_.M, 2, true);
        register_module("lin1", lin1_);
    }
}

torch::Tensor NeuronLevelModelImpl::forward(const torch::Tensor& A) {
    // A: (B, D, M)
    if (config_.nlm_type == "deep") {
        auto h = lin1_->forward(A);            // (B, D, 2*d_hidden)
        h = glu_impl(h, -1);                   // (B, D, d_hidden)
        if (config_.nlm_dropout > 0.0) {
            h = torch::dropout(h, config_.nlm_dropout, is_training());
        }
        h = lin2_->forward(h);                 // (B, D, 2)
        auto z = glu_impl(h, -1);              // (B, D, 1)
        return z.squeeze(-1);                  // (B, D)
    } else {
        auto h = lin1_->forward(A);            // (B, D, 2)
        auto z = glu_impl(h, -1);              // (B, D, 1)
        return z.squeeze(-1);                  // (B, D)
    }
}

// static
torch::Tensor NeuronLevelModelImpl::glu_impl(const torch::Tensor& x,
                                              int64_t dim) {
    // GLU: split x in half along dim, then x1 * sigmoid(x2)
    auto chunks = x.chunk(2, dim);
    return chunks[0] * torch::sigmoid(chunks[1]);
}

}  // namespace ctm
