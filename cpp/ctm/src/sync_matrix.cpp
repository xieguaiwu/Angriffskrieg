#include "ctm/sync_matrix.h"

#include <cmath>

namespace ctm {

// =========================================================================
// SynchronizationMatrixImpl
// =========================================================================

SynchronizationMatrixImpl::SynchronizationMatrixImpl(const CTMConfig& config)
    : config_(config) {
    build_pairs();

    int64_t n_out = static_cast<int64_t>(out_pairs_.size());
    int64_t n_act = static_cast<int64_t>(action_pairs_.size());

    // Learnable log-decay per pair (raw → exp(-softplus(raw)) ∈ (0, 1])
    log_decay_out_ = register_parameter(
        "log_decay_out",
        torch::full({n_out}, -std::log(config_.sync_decay_init)));
    log_decay_action_ = register_parameter(
        "log_decay_action",
        torch::full({n_act}, -std::log(config_.sync_decay_init)));

    // Running accumulators — registered as buffers (not parameters)
    alpha_out_ = register_buffer("alpha_out", torch::zeros({1, n_out}));
    beta_out_ = register_buffer("beta_out", torch::zeros({1, n_out}));
    alpha_action_ = register_buffer("alpha_action", torch::zeros({1, n_act}));
    beta_action_ = register_buffer("beta_action", torch::zeros({1, n_act}));
}

void SynchronizationMatrixImpl::build_pairs() {
    int64_t D = config_.D;
    int64_t n_out = config_.D_out;
    int64_t n_act = config_.D_action;

    if (config_.sync_strategy == "random_pairing") {
        // Output pairs: random one-to-one pairing, 2*n_out distinct neurons
        {
            auto perm = torch::randperm(D, torch::TensorOptions().dtype(torch::kLong));
            auto neurons = perm.slice(0, 0, 2 * n_out);
            for (int64_t k = 0; k < n_out; ++k) {
                out_pairs_.emplace_back(
                    neurons[2 * k].item<int64_t>(),
                    neurons[2 * k + 1].item<int64_t>());
            }
        }
        // Action pairs
        {
            auto perm = torch::randperm(D, torch::TensorOptions().dtype(torch::kLong));
            auto neurons = perm.slice(0, 0, 2 * n_act);
            for (int64_t k = 0; k < n_act; ++k) {
                action_pairs_.emplace_back(
                    neurons[2 * k].item<int64_t>(),
                    neurons[2 * k + 1].item<int64_t>());
            }
        }
    } else {
        // Fallback: first n_out neurons for output, last n_act for action
        // (upper-triangle dense pairing for "first_last"/"random")
        for (int64_t i = 0; i < n_out; ++i) {
            for (int64_t j = i; j < n_out; ++j) {
                out_pairs_.emplace_back(i, j);
            }
        }
        int64_t base = D - n_act;
        for (int64_t i = 0; i < n_act; ++i) {
            for (int64_t j = i; j < n_act; ++j) {
                action_pairs_.emplace_back(base + i, base + j);
            }
        }
    }
}

std::pair<torch::Tensor, torch::Tensor>
SynchronizationMatrixImpl::compute_synch(
    const torch::Tensor& z,
    const std::vector<std::pair<int64_t, int64_t>>& pairs,
    const torch::Tensor& log_decay) {
    // r ∈ (0, 1]
    auto r = torch::exp(-torch::softplus(log_decay));  // (n_pairs,)

    // Build index tensors for gather
    auto device = z.device();
    std::vector<int64_t> idx_i, idx_j;
    idx_i.reserve(pairs.size());
    idx_j.reserve(pairs.size());
    for (const auto& p : pairs) {
        idx_i.push_back(p.first);
        idx_j.push_back(p.second);
    }

    auto opts = torch::TensorOptions().dtype(torch::kLong).device(device);
    auto t_i = torch::tensor(idx_i, opts);
    auto t_j = torch::tensor(idx_j, opts);

    using torch::indexing::Slice;
    auto z_i = z.index({Slice(), t_i});  // (B, n_pairs)
    auto z_j = z.index({Slice(), t_j});  // (B, n_pairs)
    auto pairwise = z_i * z_j;            // (B, n_pairs)

    return {pairwise, r};
}

std::pair<torch::Tensor, torch::Tensor>
SynchronizationMatrixImpl::forward(const torch::Tensor& z, bool reset) {
    int64_t B = z.size(0);
    int64_t n_out = static_cast<int64_t>(out_pairs_.size());
    int64_t n_act = static_cast<int64_t>(action_pairs_.size());
    auto device = z.device();

    // Reset accumulators if batch size changed or explicit reset
    if (reset || alpha_out_.size(0) != B) {
        alpha_out_ = torch::zeros({B, n_out}, device);
        beta_out_ = torch::zeros({B, n_out}, device);
        alpha_action_ = torch::zeros({B, n_act}, device);
        beta_action_ = torch::zeros({B, n_act}, device);
    }

    // Compute per-pair products and decay factors
    auto [pairwise_out,  r_out] = compute_synch(z, out_pairs_,   log_decay_out_);
    auto [pairwise_act,  r_act] = compute_synch(z, action_pairs_, log_decay_action_);

    // Recursive EMA update
    alpha_out_    = r_out  * alpha_out_    + (1.0 - r_out)  * pairwise_out;
    beta_out_     = r_out  * beta_out_     + (1.0 - r_out);
    alpha_action_ = r_act  * alpha_action_ + (1.0 - r_act)  * pairwise_act;
    beta_action_  = r_act  * beta_action_  + (1.0 - r_act);

    // Normalize (Pearson-like)
    auto S_out    = alpha_out_    / (beta_out_.sqrt()    + 1e-8);
    auto S_action = alpha_action_ / (beta_action_.sqrt() + 1e-8);

    return {S_out, S_action};
}

}  // namespace ctm
