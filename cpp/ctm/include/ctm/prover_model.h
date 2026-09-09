#pragma once
#include <torch/torch.h>

#include <optional>
#include <string>
#include <unordered_map>

#include "ctm/config.h"
#include "ctm/feature_encoder.h"
#include "ctm/cross_attn.h"
#include "ctm/ctm_core.h"

namespace ctm {

// ---------------------------------------------------------------------------
// CTMProverModel — Top-level CTM Prover architecture.
//
//   Composition:
//     Token IDs → FeatureEncoder → CrossAttentionBridge → CTMCoreLoop
//
//   Produces per-tick tactic logits and confidence scores.
//   Training uses two-tick selection loss (loss.h); inference uses argmax
//   decoding at the highest-confidence tick.
// ---------------------------------------------------------------------------
class CTMProverModelImpl : public torch::nn::Module {
 public:
    explicit CTMProverModelImpl(const CTMConfig& config);

    /// Encode theorem and run CTM core loop.
    /// @param token_ids    (B, L)  BPE token IDs
    /// @param padding_mask (B, L)  True = valid token, or empty tensor
    /// @param max_ticks    optional override for T_max
    /// @return dict with keys:
    ///   tactic_logits: (B, T, vocab_size)
    ///   confidence:    (B, T)
    ///   tick_used:     (B,)
    ///   post_acts:     (B, T, D)
    ///   synch_out:     (B, T, n_out_pairs)
    std::unordered_map<std::string, torch::Tensor> forward(
        const torch::Tensor& token_ids,
        const torch::Tensor& padding_mask = {},
        std::optional<int64_t> max_ticks = std::nullopt);

    /// Generate tactic predictions for inference.
    /// Returns argmax tactic class at the highest-confidence tick.
    torch::Tensor generate(
        const torch::Tensor& token_ids,
        const torch::Tensor& padding_mask = {},
        int64_t max_ticks = 64);

    /// Count trainable parameters per sub-module.
    std::unordered_map<std::string, int64_t> count_parameters() const;

 private:
    /// Compute n_action_pairs for the given strategy
    static int64_t compute_n_action_pairs(const CTMConfig& config);
    /// Compute n_out_pairs for the given strategy
    static int64_t compute_n_out_pairs(const CTMConfig& config);

    CTMConfig config_;

    FeatureEncoder encoder_{nullptr};
    CrossAttentionBridge cross_attn_{nullptr};
    CTMCore core_{nullptr};

    // Output projection: synch_out → next-token logits over vocabulary
    torch::nn::Linear output_projection_{nullptr};
};
TORCH_MODULE(CTMProverModel);

}  // namespace ctm
