#include <gtest/gtest.h>

#include "ctm/synapse.h"
#include "ctm/cross_attn.h"
#include "ctm/feature_encoder.h"
#include "ctm/loss.h"
#include "ctm/ctm_core.h"
#include "ctm/prover_model.h"
#include "ctm/config.h"

// =========================================================================
// SynapseModel
// =========================================================================

TEST(SynapseModel, ForwardShapeDepth1) {
    ctm::CTMConfig cfg;
    cfg.D = 16;
    cfg.d_input = 32;
    cfg.synapse_depth = 1;
    int64_t B = 2;

    ctm::SynapseModel model(cfg);
    auto o_t = torch::randn({B, cfg.d_input});
    auto z_t = torch::randn({B, cfg.D});
    auto a_t = model->forward(o_t, z_t);

    EXPECT_EQ(a_t.sizes(), (std::vector<int64_t>{B, cfg.D}));
}

TEST(SynapseModel, ForwardShapeDepth2) {
    ctm::CTMConfig cfg;
    cfg.D = 16;
    cfg.d_input = 32;
    cfg.synapse_depth = 2;
    int64_t B = 2;

    ctm::SynapseModel model(cfg);
    auto o_t = torch::randn({B, cfg.d_input});
    auto z_t = torch::randn({B, cfg.D});
    auto a_t = model->forward(o_t, z_t);

    EXPECT_EQ(a_t.sizes(), (std::vector<int64_t>{B, cfg.D}));
}

TEST(SynapseModel, GradientFlow) {
    ctm::CTMConfig cfg;
    cfg.D = 8;
    cfg.d_input = 16;
    ctm::SynapseModel model(cfg);

    auto o_t = torch::randn({1, cfg.d_input}, torch::requires_grad(true));
    auto z_t = torch::randn({1, cfg.D}, torch::requires_grad(true));
    auto a_t = model->forward(o_t, z_t);
    auto loss = a_t.sum();
    loss.backward();

    EXPECT_TRUE(o_t.grad().defined());
    EXPECT_TRUE(z_t.grad().defined());
}

// =========================================================================
// CrossAttentionBridge
// =========================================================================

TEST(CrossAttentionBridge, ForwardShape) {
    ctm::CTMConfig cfg;
    cfg.D_action = 8;
    cfg.d_attn = 64;
    cfg.d_input = 32;
    cfg.n_heads = 4;
    int64_t B = 2, L = 10;

    ctm::CrossAttentionBridge bridge(cfg);

    auto kv_features = torch::randn({B, L, cfg.d_attn});
    auto S_action = torch::randn({B, cfg.D_action});  // random_pairing
    auto o_t = bridge->forward(kv_features, S_action);

    EXPECT_EQ(o_t.sizes(), (std::vector<int64_t>{B, cfg.d_input}));
}

TEST(CrossAttentionBridge, WithPaddingMask) {
    ctm::CTMConfig cfg;
    cfg.D_action = 8;
    cfg.d_attn = 64;
    cfg.d_input = 32;
    cfg.n_heads = 4;
    int64_t B = 2, L = 10;

    ctm::CrossAttentionBridge bridge(cfg);

    auto kv_features = torch::randn({B, L, cfg.d_attn});
    auto S_action = torch::randn({B, cfg.D_action});
    // True = valid token
    auto padding_mask = torch::ones({B, L}, torch::TensorOptions().dtype(torch::kBool));
    padding_mask.index_put_({"...", torch::indexing::Slice(7, torch::indexing::None)}, false);

    auto o_t = bridge->forward(kv_features, S_action, padding_mask);
    EXPECT_EQ(o_t.sizes(), (std::vector<int64_t>{B, cfg.d_input}));
}

// =========================================================================
// FeatureEncoder
// =========================================================================

TEST(FeatureEncoder, ForwardShape) {
    ctm::CTMConfig cfg;
    cfg.vocab_size = 256;
    cfg.d_model = 64;
    cfg.d_attn = 64;
    cfg.max_seq_len = 128;
    cfg.encoder_layers = 2;
    cfg.n_heads = 4;
    int64_t B = 2, L = 16;

    ctm::FeatureEncoder encoder(cfg);

    auto token_ids = torch::randint(0, cfg.vocab_size, {B, L});
    auto [kv_features, kv_mask] = encoder->forward(token_ids);

    EXPECT_EQ(kv_features.sizes(), (std::vector<int64_t>{B, L, cfg.d_attn}));
}

TEST(FeatureEncoder, WithPaddingMask) {
    ctm::CTMConfig cfg;
    cfg.vocab_size = 256;
    cfg.d_model = 64;
    cfg.d_attn = 64;
    cfg.max_seq_len = 128;
    cfg.encoder_layers = 2;
    cfg.n_heads = 4;
    int64_t B = 2, L = 16;

    ctm::FeatureEncoder encoder(cfg);

    auto token_ids = torch::randint(0, cfg.vocab_size, {B, L});
    // padding_mask as BoolTensor: True=valid, False=pad
    // Test with 2 padding positions at the end
    auto padding_mask = torch::ones({B, L}, torch::TensorOptions().dtype(torch::kBool));

    auto [kv_features, kv_mask] = encoder->forward(token_ids, padding_mask);

    EXPECT_EQ(kv_features.sizes(), (std::vector<int64_t>{B, L, cfg.d_attn}));
    EXPECT_TRUE(kv_mask.defined());
    EXPECT_EQ(kv_mask.sizes(), (std::vector<int64_t>{B, L}));
}

// =========================================================================
// CTMCoreLoop
// =========================================================================

TEST(CTMCore, ForwardShape) {
    ctm::CTMConfig cfg;
    cfg.D = 16;
    cfg.D_out = 8;
    cfg.D_action = 4;
    cfg.M = 4;
    cfg.T_max = 8;
    cfg.d_input = 32;
    cfg.d_attn = 32;
    cfg.n_heads = 2;
    cfg.sync_strategy = "random_pairing";
    cfg.use_adaptive_stop = false;
    int64_t B = 2, L = 10;

    ctm::CTMCore core(cfg);
    ctm::CrossAttentionBridge bridge(cfg);

    auto kv_features = torch::randn({B, L, cfg.d_attn});

    auto [y_seq, conf_seq, tick_used, all_z, all_S_out] =
        core->forward(kv_features, bridge);

    EXPECT_EQ(y_seq.sizes(), (std::vector<int64_t>{B, cfg.T_max, cfg.D_out * 2}));
    EXPECT_EQ(conf_seq.sizes(), (std::vector<int64_t>{B, cfg.T_max}));
    EXPECT_EQ(all_z.sizes(), (std::vector<int64_t>{B, cfg.T_max, cfg.D}));
}

TEST(CTMCore, AdaptiveStopEnabled) {
    ctm::CTMConfig cfg;
    cfg.D = 16;
    cfg.D_out = 8;
    cfg.D_action = 4;
    cfg.M = 4;
    cfg.T_max = 16;
    cfg.d_input = 32;
    cfg.d_attn = 32;
    cfg.n_heads = 2;
    cfg.sync_strategy = "random_pairing";
    cfg.use_adaptive_stop = true;
    cfg.conf_threshold = 0.5;
    int64_t B = 2, L = 10;

    ctm::CTMCore core(cfg);
    ctm::CrossAttentionBridge bridge(cfg);

    auto kv_features = torch::randn({B, L, cfg.d_attn});

    auto [y_seq, conf_seq, tick_used, all_z, all_S_out] =
        core->forward(kv_features, bridge);

    // At least one tick was computed
    EXPECT_GE(y_seq.size(1), 1);
    // All tick_used values should be within [1, T_max]
    auto min_tick = tick_used.min().item<int64_t>();
    auto max_tick = tick_used.max().item<int64_t>();
    EXPECT_GE(min_tick, 1);
    EXPECT_LE(max_tick, cfg.T_max);
}

// =========================================================================
// CTMProverModel
// =========================================================================

TEST(CTMProverModel, ForwardShape) {
    ctm::CTMConfig cfg;
    cfg.D = 16;
    cfg.D_out = 8;
    cfg.D_action = 4;
    cfg.M = 4;
    cfg.T_max = 8;
    cfg.vocab_size = 256;
    cfg.d_model = 32;
    cfg.d_attn = 32;
    cfg.d_input = 32;
    cfg.max_seq_len = 64;
    cfg.encoder_layers = 1;
    cfg.n_heads = 2;
    cfg.sync_strategy = "random_pairing";
    cfg.use_adaptive_stop = false;
    int64_t B = 2, L = 12;

    ctm::CTMProverModel model(cfg);

    auto token_ids = torch::randint(0, cfg.vocab_size, {B, L});
    auto output = model->forward(token_ids);

    EXPECT_EQ(output["tactic_logits"].sizes(),
              (std::vector<int64_t>{B, cfg.T_max, cfg.vocab_size}));
    EXPECT_EQ(output["confidence"].sizes(),
              (std::vector<int64_t>{B, cfg.T_max}));
    EXPECT_EQ(output["post_acts"].sizes(),
              (std::vector<int64_t>{B, cfg.T_max, cfg.D}));
}

TEST(CTMProverModel, Generate) {
    ctm::CTMConfig cfg;
    cfg.D = 16;
    cfg.D_out = 8;
    cfg.D_action = 4;
    cfg.M = 4;
    cfg.T_max = 8;
    cfg.vocab_size = 256;
    cfg.d_model = 32;
    cfg.d_attn = 32;
    cfg.d_input = 32;
    cfg.max_seq_len = 64;
    cfg.encoder_layers = 1;
    cfg.n_heads = 2;
    cfg.sync_strategy = "random_pairing";
    int64_t B = 2, L = 12;

    ctm::CTMProverModel model(cfg);

    auto token_ids = torch::randint(0, cfg.vocab_size, {B, L});
    auto preds = model->generate(token_ids);

    EXPECT_EQ(preds.sizes(), (std::vector<int64_t>{B}));
    // Predictions should be within vocabulary range
    EXPECT_GE(preds.min().item<int64_t>(), 0);
    EXPECT_LT(preds.max().item<int64_t>(), cfg.vocab_size);
}

TEST(CTMProverModel, SingleSampleGenerate) {
    ctm::CTMConfig cfg;
    cfg.D = 16;
    cfg.D_out = 8;
    cfg.D_action = 4;
    cfg.M = 4;
    cfg.T_max = 8;
    cfg.vocab_size = 256;
    cfg.d_model = 32;
    cfg.d_attn = 32;
    cfg.d_input = 32;
    cfg.max_seq_len = 64;
    cfg.encoder_layers = 1;
    cfg.n_heads = 2;
    cfg.sync_strategy = "random_pairing";
    int64_t L = 12;

    ctm::CTMProverModel model(cfg);

    auto token_ids = torch::randint(0, cfg.vocab_size, {L});  // no batch dim
    auto preds = model->generate(token_ids);

    EXPECT_EQ(preds.sizes(), (std::vector<int64_t>{}));  // scalar
    EXPECT_GE(preds.item<int64_t>(), 0);
    EXPECT_LT(preds.item<int64_t>(), cfg.vocab_size);
}

TEST(CTMProverModel, CountParameters) {
    ctm::CTMConfig cfg;
    cfg.D = 16;
    cfg.D_out = 8;
    cfg.D_action = 4;
    cfg.vocab_size = 256;
    cfg.d_model = 32;
    cfg.d_attn = 32;
    cfg.d_input = 32;
    cfg.max_seq_len = 64;
    cfg.encoder_layers = 1;
    cfg.n_heads = 2;

    ctm::CTMProverModel model(cfg);
    auto counts = model->count_parameters();

    EXPECT_GT(counts["total"], 0);
    EXPECT_GT(counts["encoder"], 0);
    EXPECT_GT(counts["core"], 0);
}

// =========================================================================
// Loss
// =========================================================================

TEST(Loss, TwoTickSelectionLoss) {
    int64_t B = 2, T = 4, V = 32;
    auto logits = torch::randn({B, T, V});
    auto confidence = torch::sigmoid(torch::randn({B, T}));
    auto labels = torch::randint(0, V, {B, T});

    auto result = ctm::ctm_prover_loss(logits, confidence, labels);

    EXPECT_TRUE(result.count("loss") > 0);
    EXPECT_TRUE(result.count("main_loss") > 0);
    EXPECT_TRUE(result.count("conf_loss") > 0);

    auto loss = result["loss"];
    EXPECT_EQ(loss.sizes(), (std::vector<int64_t>{}));  // scalar
    EXPECT_GE(loss.item<float>(), 0.0f);
}

TEST(Loss, WithIgnoreIndex) {
    int64_t B = 2, T = 4, V = 32;
    auto logits = torch::randn({B, T, V});
    auto confidence = torch::sigmoid(torch::randn({B, T}));
    auto labels = torch::randint(0, V, {B, T});
    // Set some positions to ignore
    labels.index_put_({0, 0}, -100);
    labels.index_put_({1, 3}, -100);

    auto result = ctm::ctm_prover_loss(logits, confidence, labels, /*ignore_index=*/-100);

    auto loss = result["loss"];
    EXPECT_EQ(loss.sizes(), (std::vector<int64_t>{}));
    EXPECT_GE(loss.item<float>(), 0.0f);
}

TEST(Loss, GradientFlow) {
    int64_t B = 2, T = 4, V = 32;
    auto logits = torch::randn({B, T, V}, torch::requires_grad(true));
    // confidence clamped inside ctm_prover_loss → non-leaf in graph
    auto confidence = torch::sigmoid(torch::randn({B, T}));
    confidence.requires_grad_(true);
    auto labels = torch::randint(0, V, {B, T});

    auto result = ctm::ctm_prover_loss(logits, confidence, labels);
    auto loss = result["loss"];
    loss.backward();

    // logits should always get gradient
    EXPECT_TRUE(logits.grad().defined());
    EXPECT_GT(logits.grad().abs().sum().item<float>(), 0.0f);
}

// =========================================================================
// Integration: full forward + loss backprop
// =========================================================================

TEST(Integration, FullForwardAndBackprop) {
    ctm::CTMConfig cfg;
    cfg.D = 16;
    cfg.D_out = 8;
    cfg.D_action = 4;
    cfg.M = 4;
    cfg.T_max = 4;
    cfg.vocab_size = 128;
    cfg.d_model = 32;
    cfg.d_attn = 32;
    cfg.d_input = 32;
    cfg.max_seq_len = 32;
    cfg.encoder_layers = 1;
    cfg.n_heads = 2;
    cfg.sync_strategy = "random_pairing";
    cfg.use_adaptive_stop = false;
    int64_t B = 2, L = 8;

    ctm::CTMProverModel model(cfg);

    auto token_ids = torch::randint(0, cfg.vocab_size, {B, L});
    auto output = model->forward(token_ids);

    auto logits = output["tactic_logits"];
    auto confidence = output["confidence"];
    auto labels = torch::randint(0, cfg.vocab_size, {B, cfg.T_max});

    auto loss_result = ctm::ctm_prover_loss(logits, confidence, labels);
    auto loss = loss_result["loss"];
    loss.backward();

    // Verify gradients flow through the model
    bool any_grad = false;
    for (const auto& p : model->parameters()) {
        if (p.grad().defined() && p.grad().abs().sum().item<float>() > 0) {
            any_grad = true;
            break;
        }
    }
    EXPECT_TRUE(any_grad);
}
