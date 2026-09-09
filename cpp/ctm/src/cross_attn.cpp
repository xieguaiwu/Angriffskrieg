#include "ctm/cross_attn.h"

namespace ctm {

// =========================================================================
// CrossAttentionBridgeImpl
//
// Note: LibTorch C++ MultiheadAttention uses (L, N, E) format by default
// (no batch_first option). We transpose inputs accordingly.
// =========================================================================

CrossAttentionBridgeImpl::CrossAttentionBridgeImpl(
    const CTMConfig& config,
    std::optional<int64_t> n_action_pairs)
    : n_heads_(config.n_heads),
      d_attn_(config.d_attn),
      d_input_(config.d_input) {
    int64_t n_pairs = n_action_pairs.value_or(config.D_action);

    // Query projection: action synch → attention dimension
    q_proj_ = register_module("q_proj", torch::nn::Linear(n_pairs, config.d_attn));

    // Multi-head cross-attention (no batch_first in C++ API — uses (L,N,E))
    attn_ = register_module(
        "attn",
        torch::nn::MultiheadAttention(
            torch::nn::MultiheadAttentionOptions(config.d_attn, config.n_heads)
                .dropout(config.attn_dropout)));

    // Output projection: attention output → d_input (for synapse)
    out_proj_ = register_module("out_proj", torch::nn::Linear(config.d_attn, config.d_input));
}

torch::Tensor CrossAttentionBridgeImpl::forward(
    const torch::Tensor& kv_features,
    const torch::Tensor& S_action,
    const torch::Tensor& kv_padding_mask) {
    // Project action synch → single-query token (B, 1, d_attn)
    auto q = q_proj_->forward(S_action).unsqueeze(1);  // (B, 1, d_attn)

    // Transpose to (L, N, E) format for MultiheadAttention:
    // query: (B, 1, d_attn) → (1, B, d_attn)
    // kv:    (B, L, d_attn) → (L, B, d_attn)
    auto q_t = q.transpose(0, 1);                      // (1, B, d_attn)
    auto k_t = kv_features.transpose(0, 1);            // (L, B, d_attn)
    auto v_t = kv_features.transpose(0, 1);            // (L, B, d_attn)

    // Prepare key_padding_mask: invert (True=valid → True=pad)
    torch::Tensor src_key_padding_mask;
    if (kv_padding_mask.defined() && kv_padding_mask.numel() > 0) {
        src_key_padding_mask = ~kv_padding_mask;  // (B, L), True = pad
    }

    // MHA forward: (query, key, value, key_padding_mask, need_weights, attn_mask, average_attn_weights)
    auto attn_tuple = attn_->forward(
        q_t, k_t, v_t,
        src_key_padding_mask,  // key_padding_mask
        /*need_weights=*/false,
        /*attn_mask=*/torch::Tensor(),
        /*average_attn_weights=*/true);

    // attn_output: (1, B, d_attn) → transpose back → (B, 1, d_attn)
    auto attn_out = std::get<0>(attn_tuple).transpose(0, 1);  // (B, 1, d_attn)

    // Project to d_input
    auto o_t = out_proj_->forward(attn_out.squeeze(1));  // (B, d_input)
    return o_t;
}

}  // namespace ctm
