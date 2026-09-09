#include "ctm/ctm_core.h"

#include "ctm/cross_attn.h"

namespace ctm {

// =========================================================================
// CTMCoreImpl
// =========================================================================

CTMCoreImpl::CTMCoreImpl(const CTMConfig& config)
    : config_(config) {
    // Sub-modules
    synapse_model_ = register_module("synapse_model", SynapseModel(config));

    nlm_ = register_module("nlm", NeuronLevelModel(config));

    sync_matrix_ = register_module("sync_matrix", SynchronizationMatrix(config));

    n_out_pairs_ = static_cast<int64_t>(sync_matrix_->out_pairs().size());
    n_action_pairs_ = static_cast<int64_t>(sync_matrix_->action_pairs().size());

    // W_out: output synch → per-tick tactic logits (Eq.6)
    W_out_ = register_module(
        "W_out",
        torch::nn::Linear(n_out_pairs_, config_.D_out * 2));

    // Confidence head (adaptive stop)
    if (config_.use_adaptive_stop) {
        conf_head_ = register_module(
            "conf_head",
            torch::nn::Sequential(
                torch::nn::Linear(n_out_pairs_, config_.D_out),
                torch::nn::GELU(),
                torch::nn::Linear(config_.D_out, 1),
                torch::nn::Sigmoid()));
    }

    // Learnable initial state
    init_z_ = register_parameter(
        "init_z",
        torch::randn({config_.D}) * config_.init_z_scale);
    init_A_ = register_parameter(
        "init_A",
        torch::randn({config_.D, config_.M}) * config_.init_z_scale);
}

// ---------------------------------------------------------------------------
// get_action_synch — Eq.8: raw action synch → attention query
// ---------------------------------------------------------------------------
torch::Tensor CTMCoreImpl::get_action_synch() {
    auto alpha = sync_matrix_->alpha_action();
    auto beta = sync_matrix_->beta_action();
    // Normalize: S = α / √β  (Eq.10)
    auto S_action_raw = alpha / (beta.sqrt().clamp_min(1e-8));
    return S_action_raw;  // (B, n_action_pairs)
}

// ---------------------------------------------------------------------------
// forward — Core tick loop with cross-attention integration
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
CTMCoreImpl::forward(const torch::Tensor& kv_features,
                     CrossAttentionBridge& cross_attn,
                     const torch::Tensor& kv_padding_mask,
                     std::optional<int64_t> max_ticks) {
    int64_t T_max = max_ticks.value_or(config_.T_max);
    int64_t B = kv_features.size(0);
    auto device = kv_features.device();

    // Expand learnable initial states to batch
    auto z_t = init_z_.unsqueeze(0).expand({B, -1}).clone();        // (B, D)  z^1
    auto A_t = init_A_.unsqueeze(0).expand({B, -1, -1}).clone();    // (B, D, M)  A^1

    // Initialise synch matrix accumulators from init_z
    sync_matrix_->forward(z_t, /*reset=*/true);

    // Output accumulators
    std::vector<torch::Tensor> y_seq;
    std::vector<torch::Tensor> conf_seq;
    std::vector<torch::Tensor> all_z;
    std::vector<torch::Tensor> all_S_out;

    auto tick_used = torch::full({B}, T_max,
                                 torch::TensorOptions().dtype(torch::kLong).device(device));
    auto stopped = torch::zeros({B}, torch::TensorOptions().dtype(torch::kBool).device(device));

    for (int64_t t = 0; t < T_max; ++t) {
        // 1. Cross-attention: Q from action synch, KV = theorem features (Eq.8)
        auto S_action = get_action_synch();  // (B, n_action_pairs)
        auto o_t = cross_attn->forward(kv_features, S_action, kv_padding_mask);  // (B, d_input)

        // 2. Synapse: concat(o^t, z^t) → a^t (Eq.1)
        auto a_t = synapse_model_->forward(o_t, z_t);  // (B, D)

        // 3. Update pre-activation history: shift left, insert a_t (Eq.2)
        A_t = torch::cat({A_t.slice(/*dim=*/2, 1, config_.M),   // drop oldest
                          a_t.unsqueeze(-1)},                    // insert new
                         /*dim=*/2);                             // (B, D, M)

        // 4. NLM: each neuron processes its history → z^{t+1} (Eq.3)
        z_t = nlm_->forward(A_t);  // (B, D)

        // 5. Synchronisation matrix update (Eq.5, 9-10)
        auto [S_out, S_action_t] = sync_matrix_->forward(z_t, /*reset=*/false);

        // 6. Output projection: y^t = W_out · S^t_out (Eq.6)
        auto y_t = W_out_->forward(S_out);  // (B, D_out*2)

        y_seq.push_back(y_t);
        all_z.push_back(z_t);
        all_S_out.push_back(S_out);

        // 7. Confidence (adaptive stop)
        if (config_.use_adaptive_stop && !conf_head_.is_empty()) {
            auto c_t = conf_head_->forward(S_out).squeeze(-1);  // (B,)
            conf_seq.push_back(c_t);

            // Mark newly stopped samples
            auto newly_stopped = (c_t > config_.conf_threshold) & ~stopped;
            tick_used.masked_fill_(newly_stopped, t + 1);
            stopped = stopped | newly_stopped;

            if (stopped.all().item<bool>()) {
                break;
            }
        } else {
            conf_seq.push_back(torch::zeros({B}, device));
        }
    }

    // Stack accumulated sequences along tick axis
    auto y_seq_t    = torch::stack(y_seq,    /*dim=*/1);  // (B, T_actual, D_out*2)
    auto conf_seq_t = torch::stack(conf_seq, /*dim=*/1);  // (B, T_actual)
    auto all_z_t    = torch::stack(all_z,    /*dim=*/1);  // (B, T_actual, D)
    auto all_S_t    = torch::stack(all_S_out,/*dim=*/1);  // (B, T_actual, n_out_pairs)

    return {y_seq_t, conf_seq_t, tick_used, all_z_t, all_S_t};
}

}  // namespace ctm
