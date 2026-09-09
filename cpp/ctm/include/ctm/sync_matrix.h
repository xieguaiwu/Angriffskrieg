#pragma once
#include <torch/torch.h>

#include <utility>
#include <vector>

#include "ctm/config.h"

namespace ctm {

// ---------------------------------------------------------------------------
// SynchronizationMatrix — Recursive EMA-decayed pairwise temporal correlation
//   between selected neurons.
//
//   For neuron pair (i, j):
//     α^t  = r · α^{t-1}  + (1-r) · z_i · z_j      (weighted sum)
//     β^t  = r · β^{t-1}  + (1-r)                   (normalization count)
//     S^t  = α^t / √β^t                             (Pearson-like)
//
//   r = exp(-softplus(log_decay)) ∈ (0, 1], learnable per pair.
//
//   Neuron selection strategies supported:
//     "random_pairing" (default) — one-to-one random pairs, size n_out / n_action
// ---------------------------------------------------------------------------
class SynchronizationMatrixImpl : public torch::nn::Module {
 public:
    explicit SynchronizationMatrixImpl(const CTMConfig& config);

    /// Returns (S_out, S_action).  Call with reset=true at the start of each
    /// new batch to reinitialise running accumulators.
    std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& z,
                                                    bool reset = false);

    const std::vector<std::pair<int64_t, int64_t>>& out_pairs() const {
        return out_pairs_;
    }
    const std::vector<std::pair<int64_t, int64_t>>& action_pairs() const {
        return action_pairs_;
    }

    /// Access raw EMA accumulators for external action synch computation
    torch::Tensor alpha_action() const { return alpha_action_; }
    torch::Tensor beta_action() const { return beta_action_; }

 private:
    void build_pairs();

    /// Returns (pairwise, r) where pairwise = z_i * z_j
    std::pair<torch::Tensor, torch::Tensor> compute_synch(
        const torch::Tensor& z,
        const std::vector<std::pair<int64_t, int64_t>>& pairs,
        const torch::Tensor& log_decay);

    CTMConfig config_;

    std::vector<std::pair<int64_t, int64_t>> out_pairs_;
    std::vector<std::pair<int64_t, int64_t>> action_pairs_;

    torch::Tensor log_decay_out_;     // (n_out_pairs,)
    torch::Tensor log_decay_action_;  // (n_action_pairs,)

    // Running EMA accumulators (registered as buffers)
    torch::Tensor alpha_out_;
    torch::Tensor beta_out_;
    torch::Tensor alpha_action_;
    torch::Tensor beta_action_;
};
TORCH_MODULE(SynchronizationMatrix);

}  // namespace ctm
