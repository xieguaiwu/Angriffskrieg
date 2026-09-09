#pragma once
#include <torch/torch.h>

#include <string>

namespace ctm {

struct CTMConfig {
    // --- Architecture ---
    int D = 256;                  // Number of latent neurons
    int d_hidden = 64;            // NLM hidden dimension
    int M = 8;                    // Pre-activation history window size
    int T_max = 64;               // Maximum internal ticks
    int D_out = 64;               // Output synch neuron count (was n_out)
    int D_action = 32;            // Action synch neuron count (was n_action)

    // --- NLM ---
    std::string nlm_type = "deep";  // "deep" | "shallow" (was deep_nlm bool)
    double nlm_dropout = 0.0;       // NLM dropout rate

    // --- Synapse ---
    int synapse_depth = 1;        // 1 = MLP, >1 = UNET-style
    int d_input = 128;            // Cross-attention output dimension

    // --- Attention ---
    int n_heads = 4;              // Cross-attention heads
    int d_attn = 128;             // Attention dimension (must be divisible by n_heads)
    double attn_dropout = 0.1;    // Attention dropout rate

    // --- Feature Encoder ---
    int d_model = 128;            // Token embedding dimension
    int vocab_size = 8192;        // BPE vocabulary size
    int max_seq_len = 1024;       // Maximum theorem token length
    int encoder_layers = 2;       // Number of transformer encoder layers

    // --- Synch Matrix ---
    double sync_decay_init = 0.9; // Initial EMA decay for synch matrix
    std::string sync_strategy = "random_pairing";  // "random_pairing" | "first_last" | "random"
    int random_seed_out = 42;     // Seed for output neuron pairing
    int random_seed_action = 137; // Seed for action neuron pairing

    // --- Adaptive Stop ---
    bool use_adaptive_stop = true;
    double conf_threshold = 0.9;  // Early-stop confidence threshold

    // --- Training ---
    double lr = 1e-4;
    int batch_size = 8;
    double weight_decay = 1e-5;
    double grad_clip = 1.0;

    // --- Initial state ---
    double init_z_scale = 0.02;   // Std for initial post-activation
};

}  // namespace ctm
