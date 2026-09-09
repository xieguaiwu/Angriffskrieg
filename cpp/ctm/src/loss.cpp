#include "ctm/loss.h"

#include <cmath>

namespace ctm {

namespace {
constexpr double kLambdaConf = 0.1;
}  // namespace

std::unordered_map<std::string, torch::Tensor> ctm_prover_loss(
    const torch::Tensor& logits,
    const torch::Tensor& confidence,
    const torch::Tensor& labels,
    int64_t ignore_index) {
    int64_t B = logits.size(0);
    int64_t T = logits.size(1);
    int64_t V = logits.size(2);

    // --- Per-position cross-entropy loss ---
    auto per_tick_ce = torch::cross_entropy_loss(
        logits.reshape({B * T, V}),
        labels.reshape({B * T}),
        /*weight=*/{},
        torch::Reduction::None,
        ignore_index);
    per_tick_ce = per_tick_ce.reshape({B, T});  // (B, T)

    // Mean over batch per tick → (T,)
    auto valid_mask = (labels != ignore_index).to(torch::kFloat32);  // (B, T)
    auto valid_count = valid_mask.sum(/*dim=*/0).clamp_min(1);       // (T,)
    auto per_tick_loss = (per_tick_ce * valid_mask).sum(/*dim=*/0) / valid_count;  // (T,)

    // --- Per-tick confidence from entropy ---
    auto probs = torch::softmax(logits, /*dim=*/-1);  // (B, T, V)
    auto entropy = -(probs * (probs + 1e-8).log()).sum(/*dim=*/-1);  // (B, T)
    double max_entropy = V > 1 ? std::log(static_cast<double>(V)) : 1.0;
    auto entropy_confidence = 1.0 - entropy / max_entropy;  // (B, T)

    // --- Two-tick selection ---
    auto t1 = per_tick_loss.argmin(/*dim=*/0);  // scalar (best prediction)
    auto mean_conf = (entropy_confidence * valid_mask).sum(/*dim=*/0) / valid_count;  // (T,)
    auto t2 = mean_conf.argmax(/*dim=*/0);  // scalar (most certain)

    auto main_loss = (per_tick_loss[t1] + per_tick_loss[t2]) / 2.0;

    // --- Confidence head BCE ---
    auto pred_tokens = logits.argmax(/*dim=*/-1);             // (B, T)
    auto correct = (pred_tokens == labels).to(torch::kFloat32);  // (B, T)
    correct = correct * valid_mask;  // mask ignored positions

    auto valid_count_bce = valid_mask.sum().clamp_min(1);
    auto conf_clamped = confidence.clamp(1e-7, 1.0 - 1e-7);
    auto conf_loss_raw = torch::binary_cross_entropy(
        conf_clamped, correct, {}, torch::Reduction::None);
    auto conf_loss = (conf_loss_raw * valid_mask).sum() / valid_count_bce;

    // --- Total loss ---
    auto total_loss = main_loss + kLambdaConf * conf_loss;

    // Build return dict
    std::unordered_map<std::string, torch::Tensor> result;
    result["loss"] = total_loss;
    result["main_loss"] = main_loss;
    result["conf_loss"] = conf_loss;
    result["conf_loss_lambda"] = torch::tensor(kLambdaConf, logits.device());

    return result;
}

}  // namespace ctm
