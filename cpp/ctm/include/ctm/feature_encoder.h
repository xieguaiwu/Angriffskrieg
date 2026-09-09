#pragma once
#include <torch/torch.h>

#include <tuple>

#include "ctm/config.h"

namespace ctm {

// ---------------------------------------------------------------------------
// FeatureEncoder — Lightweight theorem token → KV feature extractor.
//
//   Pipeline:
//     token IDs → Embedding + Positional → TransformerEncoder → Linear → KV features
//
//   The encoder is intentionally lightweight (default 2 layers, d_model=128)
//   for the small-scale prototype.
// ---------------------------------------------------------------------------
class FeatureEncoderImpl : public torch::nn::Module {
 public:
    explicit FeatureEncoderImpl(const CTMConfig& config);

    /// Encode tokenised theorem statement.
    /// @param token_ids    (B, L)  BPE token IDs
    /// @param padding_mask (B, L)  True for valid (non-padding) tokens, or empty tensor
    /// @return tuple of:
    ///   kv_features     (B, L, d_attn)  KV features for cross-attention bridge
    ///   kv_padding_mask (B, L)          pass-through of input mask
    std::tuple<torch::Tensor, torch::Tensor> forward(
        const torch::Tensor& token_ids,
        const torch::Tensor& padding_mask = {});

 private:
    CTMConfig config_;

    torch::nn::Embedding embedding_{nullptr};
    torch::Tensor pos_encoding_;                           // (1, max_seq_len, d_model)
    torch::nn::TransformerEncoder encoder_{nullptr};
    torch::nn::Linear proj_{nullptr};                      // d_model → d_attn
};
TORCH_MODULE(FeatureEncoder);

}  // namespace ctm
