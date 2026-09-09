#pragma once
#include <torch/torch.h>

#include <optional>

#include "ctm/config.h"

namespace ctm {

// ---------------------------------------------------------------------------
// CrossAttentionBridge — Multi-head cross-attention from CTM action synch
//   (query) to theorem KV features.
//
//   Eq.8: o^t = Attention(Q = q_proj(S_action), KV = theorem features)
//
//   At each tick, the bridge allows the CTM to dynamically re-attend to
//   different parts of the theorem statement as its internal synchronisation
//   state evolves.
// ---------------------------------------------------------------------------
class CrossAttentionBridgeImpl : public torch::nn::Module {
 public:
    /// @param config          CTM hyperparameters
    /// @param n_action_pairs  number of action synchronisation pairs.
    ///                        If nullopt, derived from config.D_action.
    explicit CrossAttentionBridgeImpl(const CTMConfig& config,
                                      std::optional<int64_t> n_action_pairs = std::nullopt);

    /// Attend to theorem features using action synchronisation as query.
    /// @param kv_features     (B, L, d_attn)  theorem feature sequence
    /// @param S_action        (B, n_action_pairs)  CTM action synchronisation
    /// @param kv_padding_mask (B, L)  True for valid (non-padding) tokens,
    ///                        or empty tensor for no masking
    /// @return o_t (B, d_input)  attention output for synapse model
    torch::Tensor forward(const torch::Tensor& kv_features,
                          const torch::Tensor& S_action,
                          const torch::Tensor& kv_padding_mask = {});

 private:
    int64_t n_heads_;
    int64_t d_attn_;
    int64_t d_input_;

    torch::nn::Linear q_proj_{nullptr};     // n_action_pairs → d_attn
    torch::nn::MultiheadAttention attn_{nullptr};
    torch::nn::Linear out_proj_{nullptr};   // d_attn → d_input
};
TORCH_MODULE(CrossAttentionBridge);

}  // namespace ctm
