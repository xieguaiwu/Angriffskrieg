#include "ctm/prover_model.h"

namespace ctm {

// =========================================================================
// CTMProverModelImpl
// =========================================================================

CTMProverModelImpl::CTMProverModelImpl(const CTMConfig& config)
    : config_(config) {
    // Build sub-modules
    encoder_ = register_module("encoder", FeatureEncoder(config));

    int64_t n_act_pairs = compute_n_action_pairs(config);
    cross_attn_ = register_module(
        "cross_attn", CrossAttentionBridge(config, n_act_pairs));

    core_ = register_module("core", CTMCore(config));

    // Output projection: synch_out → next-token logits over vocabulary
    int64_t n_out_pairs = compute_n_out_pairs(config);
    output_projection_ = register_module(
        "output_projection",
        torch::nn::Linear(n_out_pairs, config.vocab_size));
}

// ---------------------------------------------------------------------------
// compute_n_action_pairs
// ---------------------------------------------------------------------------
int64_t CTMProverModelImpl::compute_n_action_pairs(const CTMConfig& config) {
    if (config.sync_strategy == "random_pairing") {
        return config.D_action;  // one-to-one pairs
    } else {
        // dense upper-triangle: n*(n+1)/2
        return config.D_action * (config.D_action + 1) / 2;
    }
}

// ---------------------------------------------------------------------------
// compute_n_out_pairs
// ---------------------------------------------------------------------------
int64_t CTMProverModelImpl::compute_n_out_pairs(const CTMConfig& config) {
    if (config.sync_strategy == "random_pairing") {
        return config.D_out;  // one-to-one pairs
    } else {
        // dense upper-triangle: n*(n+1)/2
        return config.D_out * (config.D_out + 1) / 2;
    }
}

// ---------------------------------------------------------------------------
// forward
// ---------------------------------------------------------------------------
std::unordered_map<std::string, torch::Tensor>
CTMProverModelImpl::forward(const torch::Tensor& token_ids,
                            const torch::Tensor& padding_mask,
                            std::optional<int64_t> max_ticks) {
    // 1. Feature encoding
    auto [kv_features, kv_mask] = encoder_->forward(token_ids, padding_mask);

    // 2. CTM core loop (with cross-attention integration)
    auto core_output = core_->forward(kv_features, cross_attn_, kv_mask, max_ticks);

    // core_output: (y_seq, conf_seq, tick_used, all_z, all_S_out)
    auto& y_seq = std::get<0>(core_output);
    auto& conf_seq = std::get<1>(core_output);
    auto& tick_used = std::get<2>(core_output);
    auto& all_z = std::get<3>(core_output);
    auto& synch_out = std::get<4>(core_output);

    // 3. Project synch_out to next-token logits over vocabulary
    //    synch_out: (B, T, n_out_pairs) → (B, T, vocab_size)
    int64_t B = synch_out.size(0);
    int64_t T = synch_out.size(1);
    int64_t n_pairs = synch_out.size(2);

    auto flat = synch_out.reshape({B * T, n_pairs});
    auto flat_logits = output_projection_->forward(flat);  // (B*T, vocab_size)
    auto tactic_logits = flat_logits.reshape({B, T, config_.vocab_size});

    // Build return dict
    std::unordered_map<std::string, torch::Tensor> result;
    result["tactic_logits"] = tactic_logits;
    result["confidence"] = conf_seq;
    result["tick_used"] = tick_used;
    result["post_acts"] = all_z;
    result["synch_out"] = synch_out;

    return result;
}

// ---------------------------------------------------------------------------
// generate
// ---------------------------------------------------------------------------
torch::Tensor CTMProverModelImpl::generate(
    const torch::Tensor& token_ids,
    const torch::Tensor& padding_mask,
    int64_t max_ticks) {
    // Ensure batch dimension
    bool single = token_ids.dim() == 1;
    auto tok = single ? token_ids.unsqueeze(0) : token_ids;
    auto mask = single && padding_mask.defined() && padding_mask.dim() == 1
                    ? padding_mask.unsqueeze(0)
                    : padding_mask;

    auto output = forward(tok, mask, max_ticks);

    auto logits = output["tactic_logits"];      // (B, T, V)
    auto confidence = output["confidence"];      // (B, T)

    // Select best tick per sample (highest confidence)
    auto best_tick = confidence.argmax(/*dim=*/1);  // (B,)
    auto batch_idx = torch::arange(logits.size(0), logits.device());
    auto best_logits = logits.index({batch_idx, best_tick});  // (B, V)

    auto predictions = best_logits.argmax(/*dim=*/-1);  // (B,)

    if (single) {
        predictions = predictions.squeeze(0);
    }

    return predictions;
}

// ---------------------------------------------------------------------------
// count_parameters
// ---------------------------------------------------------------------------
std::unordered_map<std::string, int64_t>
CTMProverModelImpl::count_parameters() const {
    std::unordered_map<std::string, int64_t> counts;
    int64_t total = 0;

    for (const auto& p : encoder_->named_parameters()) {
        if (p.value().requires_grad()) {
            counts["encoder"] += p.value().numel();
        }
    }
    for (const auto& p : cross_attn_->named_parameters()) {
        if (p.value().requires_grad()) {
            counts["cross_attn"] += p.value().numel();
        }
    }
    for (const auto& p : core_->named_parameters()) {
        if (p.value().requires_grad()) {
            counts["core"] += p.value().numel();
        }
    }
    for (const auto& p : output_projection_->named_parameters()) {
        if (p.value().requires_grad()) {
            counts["output_projection"] += p.value().numel();
        }
    }

    for (const auto& [_, v] : counts) {
        total += v;
    }
    counts["total"] = total;

    return counts;
}

}  // namespace ctm
