#pragma once
#include <torch/torch.h>

#include <optional>
#include <tuple>

#include "ctm/config.h"
#include "ctm/nlm.h"
#include "ctm/synapse.h"
#include "ctm/sync_matrix.h"
#include "ctm/cross_attn.h"

namespace ctm {

// ---------------------------------------------------------------------------
// CTMCore — Core iterative loop orchestrating synapse → NLM → synch → output
//   at each tick with optional adaptive stopping.
//
//   Internal components:
//     synapse_model — SynapseModel  (Eq.1)
//     nlm           — NeuronLevelModel  (Eq.3)
//     sync_matrix   — SynchronizationMatrix  (Eq.5, 9-10)
//     W_out         — Linear(n_out_pairs → D_out·2)  tactic logits (Eq.6)
//     conf_head     — 2-layer MLP → sigmoid  confidence scorer
//     init_z        — learnable initial post-activation  (D,)
//     init_A        — learnable initial pre-act history  (D, M)
//
//   Forward:
//     kv_features, cross_attn → per-tick logits, confidence, synch
// ---------------------------------------------------------------------------
class CTMCoreImpl : public torch::nn::Module {
 public:
    explicit CTMCoreImpl(const CTMConfig& config);

    /// Run the CTM core loop for T_max ticks.
    /// @param kv_features  (B, L, d_attn)  theorem features (fixed KV)
    /// @param cross_attn   CrossAttentionBridge instance
    /// @param kv_padding_mask (B, L)  True = valid token, or empty tensor
    /// @param max_ticks    override T_max (nullopt = use config)
    /// @return   tuple of (y_seq, conf_seq, tick_used, all_z, all_S_out)
    std::tuple<torch::Tensor,   // y_seq      (B, T, D_out*2)
               torch::Tensor,   // conf_seq   (B, T)
               torch::Tensor,   // tick_used  (B,)
               torch::Tensor,   // all_z      (B, T, D)
               torch::Tensor>   // all_S_out  (B, T, n_out_pairs)
    forward(const torch::Tensor& kv_features,
            CrossAttentionBridge& cross_attn,
            const torch::Tensor& kv_padding_mask = {},
            std::optional<int64_t> max_ticks = std::nullopt);

    /// Access sync_matrix for external inspection.
    SynchronizationMatrix& sync_matrix() { return sync_matrix_; }

 private:
    /// Compute action synchronisation query from sync matrix.
    torch::Tensor get_action_synch();

    CTMConfig config_;

    SynapseModel synapse_model_{nullptr};
    NeuronLevelModel nlm_{nullptr};
    SynchronizationMatrix sync_matrix_{nullptr};
    torch::nn::Linear W_out_{nullptr};              // n_out_pairs → D_out*2
    torch::nn::Sequential conf_head_{nullptr};

    // Learnable initial state
    torch::Tensor init_z_;   // (D,)
    torch::Tensor init_A_;   // (D, M)

    int64_t n_out_pairs_;
    int64_t n_action_pairs_;
};
TORCH_MODULE(CTMCore);

}  // namespace ctm
