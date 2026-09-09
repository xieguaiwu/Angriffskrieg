#include <gtest/gtest.h>

#include "ctm/nlm.h"
#include "ctm/config.h"

// =========================================================================
// SuperLinear
// =========================================================================

TEST(SuperLinear, ForwardShape) {
    int64_t D = 8, M_in = 4, M_out = 6, B = 2;
    ctm::SuperLinear sl(D, M_in, M_out, /*bias=*/true);

    auto x = torch::randn({B, D, M_in});
    auto y = sl->forward(x);

    EXPECT_EQ(y.sizes(), (std::vector<int64_t>{B, D, M_out}));
}

TEST(SuperLinear, NoBiasForwardShape) {
    int64_t D = 4, M_in = 3, M_out = 5, B = 1;
    ctm::SuperLinear sl(D, M_in, M_out, /*bias=*/false);

    auto x = torch::randn({B, D, M_in});
    auto y = sl->forward(x);

    EXPECT_EQ(y.sizes(), (std::vector<int64_t>{B, D, M_out}));
}

TEST(SuperLinear, GradientFlow) {
    ctm::SuperLinear sl(4, 3, 2, true);
    auto x = torch::randn({1, 4, 3}, torch::requires_grad(true));
    auto y = sl->forward(x);
    auto loss = y.sum();
    loss.backward();

    // All parameters should receive gradients
    for (const auto& p : sl->parameters()) {
        EXPECT_TRUE(p.grad().defined());
    }
}

TEST(SuperLinear, BiasAddition) {
    // With bias enabled and zero input, output should be non-zero
    // (the bias term).
    ctm::SuperLinear sl_with_bias(4, 3, 2, true);
    ctm::SuperLinear sl_no_bias(4, 3, 2, false);

    auto x = torch::zeros({1, 4, 3});
    auto y_bias = sl_with_bias->forward(x);
    auto y_nobias = sl_no_bias->forward(x);

    // No-bias version should produce all zeros
    EXPECT_TRUE(torch::allclose(y_nobias, torch::zeros_like(y_nobias),
                                /*rtol=*/1e-5, /*atol=*/1e-5));
    // With-bias version should NOT be all zeros
    EXPECT_FALSE(torch::allclose(y_bias, torch::zeros_like(y_bias),
                                 /*rtol=*/1e-5, /*atol=*/1e-5));
}

// =========================================================================
// NeuronLevelModel
// =========================================================================

TEST(NeuronLevelModel, DeepForwardShape) {
    ctm::CTMConfig cfg;
    cfg.D = 16;
    cfg.d_hidden = 8;
    cfg.M = 4;
    cfg.nlm_type = "deep";

    ctm::NeuronLevelModel nlm(cfg);
    // Pre-activation history A: (B=2, D=16, M=4)
    auto A = torch::randn({2, cfg.D, cfg.M});
    auto z = nlm->forward(A);

    EXPECT_EQ(z.sizes(), (std::vector<int64_t>{2, cfg.D}));
}

TEST(NeuronLevelModel, ShallowForwardShape) {
    ctm::CTMConfig cfg;
    cfg.D = 8;
    cfg.M = 4;
    cfg.nlm_type = "shallow";

    ctm::NeuronLevelModel nlm(cfg);
    auto A = torch::randn({3, cfg.D, cfg.M});
    auto z = nlm->forward(A);

    EXPECT_EQ(z.sizes(), (std::vector<int64_t>{3, cfg.D}));
}

TEST(NeuronLevelModel, GradientFlow) {
    ctm::CTMConfig cfg;
    cfg.D = 8;
    cfg.d_hidden = 4;
    cfg.M = 3;
    cfg.nlm_type = "deep";

    ctm::NeuronLevelModel nlm(cfg);
    auto A = torch::randn({2, cfg.D, cfg.M}, torch::requires_grad(true));
    auto z = nlm->forward(A);
    auto loss = z.sum();
    loss.backward();

    EXPECT_TRUE(A.grad().defined());
}

TEST(NeuronLevelModel, DeterministicForward) {
    ctm::CTMConfig cfg;
    cfg.D = 8;
    cfg.d_hidden = 4;
    cfg.M = 3;
    cfg.nlm_type = "deep";

    ctm::NeuronLevelModel nlm(cfg);
    nlm->eval();  // disable dropout

    auto A = torch::randn({1, cfg.D, cfg.M});
    auto z1 = nlm->forward(A);
    auto z2 = nlm->forward(A);

    EXPECT_TRUE(torch::allclose(z1, z2, /*rtol=*/1e-5, /*atol=*/1e-5));
}

TEST(NeuronLevelModel, DiverseNeuronOutputs) {
    // Each neuron has its own parameters; outputs should differ across neurons
    ctm::CTMConfig cfg;
    cfg.D = 32;
    cfg.d_hidden = 16;
    cfg.M = 4;
    cfg.nlm_type = "deep";

    ctm::NeuronLevelModel nlm(cfg);
    auto A = torch::randn({1, cfg.D, cfg.M});
    auto z = nlm->forward(A);  // (1, 32)

    auto var = z.var(/*dim=*/1, /*unbiased=*/false).item<float>();
    EXPECT_GT(var, 0.0f) << "Neuron outputs should have variance > 0";
}
