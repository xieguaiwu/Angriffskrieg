#pragma once
#include <torch/torch.h>

#include <unordered_map>
#include <string>

namespace ctm {

// Two-tick selection loss with confidence head BCE (Eq.11).
//
// Computes per-tick cross-entropy, selects best and most-confident ticks,
// and trains the confidence head via BCE.
//
// @param logits     (B, T, V)  per-tick tactic logits over vocab
// @param confidence (B, T)     per-tick confidence from conf_head
// @param labels     (B, T)     next-token target labels
// @param ignore_index  label value to ignore in CE and BCE (default -100)
// @return dict with keys: loss, main_loss, conf_loss, conf_loss_lambda
std::unordered_map<std::string, torch::Tensor> ctm_prover_loss(
    const torch::Tensor& logits,
    const torch::Tensor& confidence,
    const torch::Tensor& labels,
    int64_t ignore_index = -100);

}  // namespace ctm
