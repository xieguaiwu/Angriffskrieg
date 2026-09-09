#include "ctm/synapse.h"

namespace ctm {

// =========================================================================
// SynapseModelImpl
// =========================================================================

SynapseModelImpl::SynapseModelImpl(const CTMConfig& config)
    : D_(config.D), depth_(config.synapse_depth) {
    int64_t concat_dim = config.d_input + config.D;  // o^t (d_input) + z^t (D)

    if (depth_ == 1) {
        mlp_ = register_module(
            "mlp",
            torch::nn::Sequential(
                torch::nn::Linear(concat_dim, config.D),
                torch::nn::GELU()));
    } else {
        mlp_ = register_module(
            "mlp",
            torch::nn::Sequential(
                torch::nn::Linear(concat_dim, config.D * 2),
                torch::nn::GELU(),
                torch::nn::Linear(config.D * 2, config.D),
                torch::nn::GELU()));
    }
}

torch::Tensor SynapseModelImpl::forward(const torch::Tensor& o_t,
                                         const torch::Tensor& z_t) {
    // Concatenate external input and post-activation state
    auto x = torch::cat({o_t, z_t}, /*dim=*/-1);  // (B, d_input + D)
    auto a_t = mlp_->forward(x);                    // (B, D)
    return a_t;
}

}  // namespace ctm
