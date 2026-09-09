#include "ctm/feature_encoder.h"

namespace ctm {

// =========================================================================
// FeatureEncoderImpl
//
// Note: LibTorch C++ TransformerEncoder uses (L, N, E) format by default
// (no batch_first option). We transpose inputs accordingly.
// =========================================================================

FeatureEncoderImpl::FeatureEncoderImpl(const CTMConfig& config)
    : config_(config) {
    // Token embedding
    embedding_ = register_module(
        "embedding",
        torch::nn::Embedding(config.vocab_size, config.d_model));

    // Learnable positional encoding
    pos_encoding_ = register_parameter(
        "pos_encoding",
        torch::randn({1, config.max_seq_len, config.d_model}) * 0.02);

    // Transformer encoder layer (no batch_first in C++ API — uses (L,N,E))
    auto encoder_layer = torch::nn::TransformerEncoderLayer(
        torch::nn::TransformerEncoderLayerOptions(config.d_model, config.n_heads)
            .dim_feedforward(config.d_model * 4)
            .dropout(config.attn_dropout)
            .activation(torch::kGELU));

    // Full encoder (stacked layers)
    encoder_ = register_module(
        "encoder",
        torch::nn::TransformerEncoder(encoder_layer, config.encoder_layers));

    // Projection: d_model → d_attn
    proj_ = register_module(
        "proj",
        torch::nn::Linear(config.d_model, config.d_attn));
}

std::tuple<torch::Tensor, torch::Tensor>
FeatureEncoderImpl::forward(const torch::Tensor& token_ids,
                            const torch::Tensor& padding_mask) {
    int64_t B = token_ids.size(0);
    int64_t L = token_ids.size(1);

    // Embedding + positional encoding → (B, L, d_model)
    auto x = embedding_->forward(token_ids);  // (B, L, d_model)
    x = x + pos_encoding_.slice(1, 0, L);     // add positional encoding

    // Transpose to (L, B, d_model) for TransformerEncoder
    x = x.transpose(0, 1);  // (L, B, d_model)

    // Prepare key padding mask for TransformerEncoder
    // TransformerEncoder expects True = masked token
    torch::Tensor src_key_padding_mask;
    if (padding_mask.defined() && padding_mask.numel() > 0) {
        src_key_padding_mask = ~padding_mask;  // (B, L), True = pad
    }

    // Transformer encoder (src, src_mask, src_key_padding_mask)
    x = encoder_->forward(x, {}, src_key_padding_mask);  // (L, B, d_model)

    // Transpose back to (B, L, d_model)
    x = x.transpose(0, 1);  // (B, L, d_model)

    // Project to attention dimension
    auto kv_features = proj_->forward(x);  // (B, L, d_attn)

    // Pass through padding mask (or create one if none provided)
    torch::Tensor kv_mask;
    if (padding_mask.defined() && padding_mask.numel() > 0) {
        kv_mask = padding_mask;
    }

    return {kv_features, kv_mask};
}

}  // namespace ctm
