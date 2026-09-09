# Graph Report - Angriffskrieg  (2026-07-29)

## Corpus Check
- 67 files · ~69,232 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1357 nodes · 1930 edges · 84 communities (77 shown, 7 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 169 edges (avg confidence: 0.68)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- MiniF2FDataset
- HANDOVER — Angriffskrieg CTM Prover
- main
- CrossAttentionBridge
- ProofDataset
- MiniF2F 数据集接入调研
- LeandojoDataset
- train.py
- main
- CTMConfig
- WP7 集成验证报告 (VALIDATION_R1)
- 🟡 WARNING — 重要
- SynchronizationMatrix
- train_v2.py
- PreTokenizedLeandojo
- CTMConfig
- Angriffskrieg CTM Prover
- SynchronizationMatrixImpl
- 🟡 非阻塞建议 (Warning)
- CTMCoreImpl
- CTMProverModelImpl
- CTMProofTokenizer
- SuperLinearImpl
- CTMProverModelV2
- Angriffskrieg CTM Prover — 资产文档 v1.0
- Angriffskrieg CTM Prover — 资产文档 v1.0
- test_dataset.py
- TEST
- SuperLinear
- CONTEXT_FOR_NEXT_AGENT — Angriffskrieg CTM Prover
- CTMProverModel
- Angriffskrieg — 专精形式化推理证明模型项目上下文
- ctm_prover_loss
- generate_simple_theorems
- SynapseModel
- FeatureEncoderImpl
- 6. Remote Server Deployment
- FeatureEncoder
- NeuronLevelModel
- train_remote.sh
- CrossAttentionBridgeImpl
- 2. Class Hierarchy Design — Python (PyTorch)
- Glaubenskrieg 代码复用目录
- .__init__
- .encode
- 1. Universal Transformer
- TEST
- 4.2 Message Protocol
- CONTEXT_FOR_NEXT_AGENT — Angriffskrieg CTM Prover
- 7. CTM Analysis: Core Questions Answered
- V2CTMCoreLoop
- TestIntegration
- Angriffskrieg CTM Prover — Architecture Design
- 3. Class Hierarchy Design — C++ (LibTorch)
- 2. Recurrent Memory Transformer (RMT)
- test_ctm_core.py
- prep_goedel_full.py
- D=512 Goedel 500K Training — Results (2026-07-24)
- SynapseModelImpl
- Recurrent Transformer Architectures — Research Notes for CTM Prover
- ._forward_with_cache
- .__init__
- 8. Concrete Improvement Proposals for CTM Prover
- .__init__
- CrossAttentionBridgeImpl::CrossAttentionBridgeImpl
- FeatureEncoderImpl::forward
- ._load
- 3. Transformer-XL
- synapse.cpp
- 4. Compressive Transformer
- .forward
- FALSIFICATION_SUMMARY
- 1. CTM Prover Architecture Overview
- 5. Hyperparameter Defaults
- 5. PATT (Parallel Adaptively Timestep Transformer)
- prep_goedel.py
- .forward
- .__init__
- .count_parameters
- .get_raw
- .get_theorem_names
- .num_total
- angriffskrieg-ctm-prover

## God Nodes (most connected - your core abstractions)
1. `CTMProofTokenizer` - 69 edges
2. `LeandojoDataset` - 47 edges
3. `MiniF2FDataset` - 42 edges
4. `CTMConfig` - 42 edges
5. `ProofDataset` - 39 edges
6. `CTMProverModel` - 36 edges
7. `CrossAttentionBridge` - 33 edges
8. `CTMConfig` - 30 edges
9. `SynchronizationMatrix` - 27 edges
10. `PreTokenizedLeandojo` - 26 edges

## Surprising Connections (you probably didn't know these)
- `TestCTMProofTokenizer` --uses--> `ProofDataset`  [INFERRED]
  tests/test_dataset.py → data/dataset.py
- `TestLeandojoDataset` --uses--> `ProofDataset`  [INFERRED]
  tests/test_dataset.py → data/dataset.py
- `TestMiniF2FDataset` --uses--> `ProofDataset`  [INFERRED]
  tests/test_dataset.py → data/dataset.py
- `TestPreTokenizedLeandojo` --uses--> `ProofDataset`  [INFERRED]
  tests/test_dataset.py → data/dataset.py
- `TestSyntheticProofs` --uses--> `ProofDataset`  [INFERRED]
  tests/test_dataset.py → data/dataset.py

## Import Cycles
- None detected.

## Communities (84 total, 7 thin omitted)

### Community 0 - "MiniF2FDataset"
Cohesion: 0.06
Nodes (17): MiniF2FDataset, Dataset, Tensor, Total number of samples loaded., Return the raw (un-tokenized) HuggingFace record for inspection., Return all problem IDs., Load raw MiniF2F records from HuggingFace or local JSONL., Load from HuggingFace ``datasets`` hub. Returns a list of dicts with keys… (+9 more)

### Community 1 - "HANDOVER — Angriffskrieg CTM Prover"
Cohesion: 0.05
Nodes (38): 10. 关键命令速查, 1. 项目概要, 2.1 测试覆盖, 2.2 训练运行状态 (实测), 2.3 GPU / 资源 (实测), 2.4 检查点, 2. 当前状态 (2026-07-12, 实测), 3. 项目结构 (+30 more)

### Community 2 - "main"
Cohesion: 0.08
Nodes (24): get_device(), main(), PreTokenizedGoedelDataset, CTMConfig, DataLoader, Dataset, device, Logger (+16 more)

### Community 3 - "CrossAttentionBridge"
Cohesion: 0.09
Nodes (19): CTMCoreLoop, Tensor, Run the CTM core loop over T internal ticks. Args: kv_features: (B, L, d_attn)…, Retrieve and project the latest action synchronisation for cross-attention…, CTM internal tick loop. Components: - synapse_model: SynapseModel (Eq.1) - nlm:…, CrossAttentionBridge, Multi-head cross-attention from CTM action synch (query) to theorem KV…, Theorem features ↔ CTM state attention (Eq.8). (+11 more)

### Community 4 - "ProofDataset"
Cohesion: 0.08
Nodes (13): ProofDataset, Dataset, Tensor, Generate synthetic theorem-proof pairs and split them. Fixed splits (for…, Tokenize one theorem-proof pair into model inputs. Returns ------- dict with…, PyTorch Dataset for Lean 4 proof data. Each sample contains the tokenized…, Check if a JSON/JSONL file for the given split exists., Load theorem-proof pairs from JSON (list of objects) or JSONL. (+5 more)

### Community 5 - "MiniF2F 数据集接入调研"
Cohesion: 0.06
Nodes (34): 1. 数据集概述, 2. 下载方式, 3.1 原始 Lean 3 格式 (facebookresearch/minif2f/lean/src/valid.lean), 3.2 Lean 4 转换后格式 (cat-searcher/minif2f-lean4), 3.3 DeepSeek-Prover-V1.5 格式, 3. Lean 4 证明文件格式, 4.1 Tokenizer (`data/tokenizer.py`), 4.2 Dataset (`data/dataset.py`) (+26 more)

### Community 6 - "LeandojoDataset"
Cohesion: 0.09
Nodes (12): LeandojoDataset, PyTorch Dataset for Leandojo tactic-state pairs. Loads proof states and tactics…, Tests for the Leandojo tactic-state data loader., Train split should have ~250K samples., Val split should have ~4.3K samples., Test split should have ~4.5K samples., Labels should be the tactic tokens shifted right by 1., Each sample should have a meaningful proof state. (+4 more)

### Community 7 - "train.py"
Cohesion: 0.10
Nodes (27): build_leandojo_loaders(), build_minif2f_loaders(), build_synthetic_loaders(), get_device(), load_config(), main(), merge_cli_args(), DataLoader (+19 more)

### Community 8 - "main"
Cohesion: 0.09
Nodes (23): get_device(), main(), pretokenize_and_save(), PreTokenizedLeandojoDataset, CTMConfig, DataLoader, Dataset, device (+15 more)

### Community 9 - "CTMConfig"
Cohesion: 0.06
Nodes (30): CTMConfig, attn_dropout, batch_size, conf_threshold, D, D_action, d_attn, d_hidden (+22 more)

### Community 10 - "WP7 集成验证报告 (VALIDATION_R1)"
Cohesion: 0.06
Nodes (32): 1. Python CTM 前向验证 — ✅ PASS, 2. 同步矩阵验证 — ⚠️ PARTIAL, 2a. 对称性 — ✅ PASS, 2b. 正半定性 (PSD) — ⚠️ 需要澄清, 2c. 递归更新 == 直接计算 — ✅ PASS, 2d. ⚠️ BUG: 衰减初始化公式错误, 3. 自适应停止验证 — ✅ PASS, 4. C++ 编译验证 — ✅ PASS (+24 more)

### Community 11 - "🟡 WARNING — 重要"
Cohesion: 0.06
Nodes (31): 0. 一句话结论, 1.1 训练状态, 1.2 GPU / 资源, 1.3 数据状态, 1.4 代码完整性, 1.5 文档一致性, 1. 当前状态评估 (实测, 非文档声称), 2. 发现的问题 (+23 more)

### Community 12 - "SynchronizationMatrix"
Cohesion: 0.09
Nodes (15): CTMConfig, Tensor, Compute output and action synchronisation values from post-activations.…, Compute zi·zj products and per-pair decay factors. Args: z: (B, D) post-…, Manually reset running accumulators to zero., Decayed pairwise temporal synchronisation between selected neurons. Maintains…, Build neuron pair indices based on the selected strategy., SynchronizationMatrix (+7 more)

### Community 13 - "train_v2.py"
Cohesion: 0.11
Nodes (24): build_leandojo_loaders(), build_synthetic_loaders(), get_device(), load_config(), main(), merge_cli_args(), DataLoader, device (+16 more)

### Community 14 - "PreTokenizedLeandojo"
Cohesion: 0.09
Nodes (17): PreTokenizedLeandojo, Dataset, Pre-tokenized Leandojo dataset loaded from a ``.pt`` cache file. Wraps a pre-…, Load a pre-tokenized Leandojo cache. Args: path: Path to the ``.pt`` cache…, Fixed sequence length of every sample., skipif, Tests for the pre-tokenized Leandojo cache loader., PreTokenizedLeandojo should load 10K samples. (+9 more)

### Community 15 - "CTMConfig"
Cohesion: 0.16
Nodes (16): CTMConfig, CTM configuration dataclass. Defines all hyperparameters for a CTM Prover…, All hyperparameters for a CTM Prover instance. Attributes: D: Latent neuron…, Validate configuration invariants., CTM Core Loop — orchestrates synapse → NLM → synch across T internal ticks.…, Cross-Attention Bridge — theorem features ↔ CTM internal state. Reference:…, Feature Encoder — lightweight theorem token → KV feature extractor. Reference:…, CTM Prover — Continuous Thought Machine for Lean 4 Theorem Proving. Core… (+8 more)

### Community 16 - "Angriffskrieg CTM Prover"
Cohesion: 0.07
Nodes (28): Angriffskrieg CTM Prover, Architecture at a Glance, Architecture Overview, Backlog, C++ Build, Configuration, CTM Core (Sakana AI, NeurIPS 2025, arXiv:2505.05522), Data Sources (+20 more)

### Community 17 - "SynchronizationMatrixImpl"
Cohesion: 0.09
Nodes (23): CTMConfig, nn::Module, pair, Tensor, vector, SynchronizationMatrixImpl, action_pairs_, alpha_out_ (+15 more)

### Community 18 - "🟡 非阻塞建议 (Warning)"
Cohesion: 0.07
Nodes (27): ❌ ARCH 定义但未实现 / 偏离, B1. 自适应停止头 `conf_head` 完全未被训练（死参数）, B2. `ProofDataset` ↔ 模型/损失 接口不匹配（无法端到端训练）, B3. C++ `CTMCore` 接口与 ARCH §3.5 不符 + 缺失大量 ARCH 定义的 C++ 模块, B4. 项目级文档漂移：README/pyproject/CMakeLists/configs 描述的是错误项目, W10. CTMConfig 默认 max_seq_len=1024 vs ARCH §5.1 原型 YAML=512, W11. tokenizer 词汇表重复条目 + 对长标识符退化为 unk, W12. C++ CTMCore 不 clone expand 视图（与 Python 不一致） (+19 more)

### Community 19 - "CTMCoreImpl"
Cohesion: 0.08
Nodes (25): CTMCoreImpl, conf_head_, config_, forward, get_action_synch, init_A_, init_z_, n_action_pairs_ (+17 more)

### Community 20 - "CTMProverModelImpl"
Cohesion: 0.09
Nodes (26): CTMProverModelImpl, compute_n_action_pairs, compute_n_out_pairs, config_, core_, count_parameters, cross_attn_, encoder_ (+18 more)

### Community 21 - "CTMProofTokenizer"
Cohesion: 0.12
Nodes (7): CTMProofTokenizer, BPE tokenizer for Lean 4 theorem proving. Works in two modes: 1. **Built-in…, Train a BPE tokenizer from a corpus of ``.lean`` files or text. After training…, Train a BPE tokenizer from an in-memory list of text strings. Writes texts to a…, Persist the tokenizer to a JSON file. For the built-in vocabulary this saves a…, main(), TestCTMProofTokenizer

### Community 22 - "SuperLinearImpl"
Cohesion: 0.09
Nodes (22): CTMConfig, nn::Module, Tensor, NeuronLevelModelImpl, config_, forward, glu_impl, lin1_ (+14 more)

### Community 23 - "CTMProverModelV2"
Cohesion: 0.11
Nodes (15): CTMConfig, Extended CTM configuration with V2 architectural improvements. Inherits all V1…, Validate V2 configuration invariants and delegate to V1., V2Config, Transformer-XL segment-recurrent theorem encoder. Pipeline (segment level):…, Clear all segment caches (call between epochs / independent sequences)., V2FeatureEncoder, CTMProverModelV2 (+7 more)

### Community 24 - "Angriffskrieg CTM Prover — 资产文档 v1.0"
Cohesion: 0.09
Nodes (22): 1. `angriff_leandojo_backup.tar.gz` (63 MB) — 🔥 最重要, 2. `angriff_full_backup.tar.gz` (27 MB) — 模型 + 日志, 3. `angriff_local_source.tar.gz` (6.5 MB) — 本地源码, 4. `D512_TRAINING_RESULTS.md` (2.8 KB) — D=512 训练记录, Angriffskrieg CTM Prover — 资产文档 v1.0, D=256 基线系列, D=512 Goedel 500K — 🏆 当前最佳, GPU 就绪后 (+14 more)

### Community 25 - "Angriffskrieg CTM Prover — 资产文档 v1.0"
Cohesion: 0.09
Nodes (22): 1. `angriff_leandojo_backup.tar.gz` (63 MB) — 🔥 最重要, 2. `angriff_full_backup.tar.gz` (27 MB) — 模型 + 日志, 3. `angriff_local_source.tar.gz` (6.5 MB) — 本地源码, 4. `D512_TRAINING_RESULTS.md` (2.8 KB) — D=512 训练记录, Angriffskrieg CTM Prover — 资产文档 v1.0, D=256 基线系列, D=512 Goedel 500K — 🏆 当前最佳, GPU 就绪后 (+14 more)

### Community 26 - "test_dataset.py"
Cohesion: 0.14
Nodes (16): PyTorch Dataset for CTM Prover proof data. Wraps synthetic (and later real)…, CTM Prover data processing module. Synthetic proof generation, tokenization,…, Leandojo tactic-state dataset loader for CTM Prover. Loads the ``cat-…, Train a BPE tokenizer on the Leandojo proof state + tactic corpus. Downloads…, train_leandojo_tokenizer(), convert_minif2f_to_jsonl(), download_minif2f(), MiniF2F data loader for CTM Prover. Downloads MiniF2F (Lean 4) from HuggingFace… (+8 more)

### Community 27 - "TEST"
Cohesion: 0.10
Nodes (20): AdaptiveStopEnabled, CountParameters, string, Tensor, unordered_map, ctm_prover_loss(), CTMCore, ForwardShape (+12 more)

### Community 28 - "SuperLinear"
Cohesion: 0.12
Nodes (11): CTMConfig, Tensor, Process pre-activation history for every neuron. Args: A: (B, D, M) pre-…, Applies D independent linear transformations in parallel. Equivalent to D…, Parallel D-dimensional linear transform. Args: x: (B, n_neurons, in_features)…, SuperLinear, NaN input should raise ValueError., Gradients should flow through SuperLinear. (+3 more)

### Community 29 - "CONTEXT_FOR_NEXT_AGENT — Angriffskrieg CTM Prover"
Cohesion: 0.10
Nodes (19): 10. 教训和注意事项, 1. 服务器信息, 1M Goedel 完整损失曲线, 200K vs 1M 对比, 2. 项目当前方向, 3. 训练结果详细, 4. 代码修改记录, 5. 已解决的历史问题（来自 Momus REVIEW_R2） (+11 more)

### Community 30 - "CTMProverModel"
Cohesion: 0.16
Nodes (9): CTMProverModel, Top-level CTM Prover model. Forward pass: theorem tokens → per-tick tactic…, Full forward pass and parameter counting., Verify total parameter count matches architectural estimate (~1.85M for proto)., Proto-scale (D=256) should have ~1.85M parameters., Gradients should flow through the full model using two-tick loss., CTMProverModel should accept a dict config., Test with default config (no custom args). (+1 more)

### Community 31 - "Angriffskrieg — 专精形式化推理证明模型项目上下文"
Cohesion: 0.11
Nodes (17): Angriffskrieg — 专精形式化推理证明模型项目上下文, CTM (Continuous Thought Machine), NL 预训练必要性分析, 关键研究缺口, 初始构想, 同步正则化（CTM 专属）, 层级结构, 当前文件结构 (+9 more)

### Community 32 - "ctm_prover_loss"
Cohesion: 0.15
Nodes (11): ctm_prover_loss(), ctm_prover_loss_detailed(), Tensor, CTM Prover loss function — two-tick selection loss with conf_head BCE.…, Two-tick selection loss with detailed metrics for monitoring. Returns a dict…, CTM two-tick selection loss with confidence head BCE (Eq.11). Args:…, Two-tick selection loss (Eq.11) with conf_head BCE., Training should reduce loss on the same batch (B5: fixed flakiness). (+3 more)

### Community 33 - "generate_simple_theorems"
Cohesion: 0.20
Nodes (7): generate_simple_theorems(), Format theorem-proof pairs as a single Lean 4 source string. Each theorem body…, Generate *n* simple Lean 4 theorem-proof pairs. Each pair is…, theorems_to_lean_source(), With n ≥ 10 and round-robin cycling, all 5 templates should appear., Reflexivity proofs should contain 'rfl' as the only tactic., TestSyntheticProofs

### Community 34 - "SynapseModel"
Cohesion: 0.15
Nodes (8): CTMConfig, CTMConfig, Tensor, Generates pre-activations from attention output and post-activation state. For…, Generate pre-activation vector from attention output and state. Args: o_t: (B,…, SynapseModel, Pre-activation generator (Eq.1)., TestSynapseModel

### Community 35 - "FeatureEncoderImpl"
Cohesion: 0.14
Nodes (13): FeatureEncoderImpl, config_, embedding_, encoder_, forward, pos_encoding_, proj_, CTMConfig (+5 more)

### Community 36 - "6. Remote Server Deployment"
Cohesion: 0.15
Nodes (13): 6.1 Path Conventions, 6.2 Environment Variables, 6.3.1 One-Time Setup, 6.3.2 Build C++ CTM Core, 6.3.3 Build with Lean 4 FFI (Advanced), 6.3 Build Commands, 6.4.1 C++ Training Core (with Python Reward Scorer), 6.4.2 Single-Process Python Prototype (for debugging) (+5 more)

### Community 37 - "FeatureEncoder"
Cohesion: 0.18
Nodes (7): FeatureEncoder, CTMConfig, Tensor, Encodes theorem tokens into KV features for cross-attention. Pipeline: token…, Encode tokenised theorem statement. Args: token_ids: (B, L) BPE token IDs…, Lightweight theorem encoder., TestFeatureEncoder

### Community 38 - "NeuronLevelModel"
Cohesion: 0.23
Nodes (5): NeuronLevelModel, Per-neuron private MLP processing pre-activation history A^t_d. Two variants…, Per-neuron private MLP., Deep NLM must use lin1 and lin2 (not skip)., TestNLM

### Community 39 - "train_remote.sh"
Cohesion: 0.41
Nodes (12): cmd_gpu(), cmd_status(), cmd_sync(), cmd_test(), cmd_train(), cmd_train_v2(), cmd_watch(), cmd_watch_v2() (+4 more)

### Community 40 - "CrossAttentionBridgeImpl"
Cohesion: 0.17
Nodes (11): CrossAttentionBridgeImpl, attn_, d_attn_, d_input_, forward, n_heads_, out_proj_, q_proj_ (+3 more)

### Community 41 - "2. Class Hierarchy Design — Python (PyTorch)"
Cohesion: 0.17
Nodes (12): 2.10 CTMProofTokenizer, 2.11 Loss Function, 2.1 Configuration Dataclass, 2.2 SuperLinear, 2.3 NeuronLevelModel, 2.4 SynchronizationMatrix, 2.5 SynapseModel, 2.6 CrossAttentionBridge (+4 more)

### Community 42 - "Glaubenskrieg 代码复用目录"
Cohesion: 0.17
Nodes (12): 10. YAML 配置结构, 1. RMSNorm, 2. CausalConv1d, 3. RecurrentCTM._encode_loop 循环模式, 4. CrossAssetAttention, 5. FusedMultiHeadCrossAttention (GBDT+CTM 交叉注意力融合), 6. Losses (composite_loss / sharpe_loss / directional_loss), 7. WalkForwardTrainer / WalkForwardTrainerAdvanced 训练循环 (+4 more)

### Community 43 - ".__init__"
Cohesion: 0.22
Nodes (5): Detect whether a tokenizer JSON file is HuggingFace BPE format. Reads up to 64…, Build the static ~530-token vocabulary., Load a HuggingFace ``tokenizers`` BPE model from a JSON file., Load from our built-in JSON format., Load a previously saved tokenizer (auto-detects format).

### Community 44 - ".encode"
Cohesion: 0.22
Nodes (7): Tensor, Encode a Lean 4 source string into token IDs and attention mask. Args: text:…, Character/word-level encoding using the built-in vocabulary., Encode using the HuggingFace BPE tokenizer., Decode a tensor of token IDs back into Lean 4 source text. Args: token_ids: 1-D…, Split a word into known substrings using a simple left-to-right match., _split_and_append()

### Community 45 - "1. Universal Transformer"
Cohesion: 0.18
Nodes (11): 1.1 Core Idea, 1.2 Architecture, 1.3 Key Components, 1.4 Key Results, 1.5 Relevance to CTM, 1. Universal Transformer, Adaptive Computation Time (ACT), Positional Encoding with Time (+3 more)

### Community 46 - "TEST"
Cohesion: 0.20
Nodes (9): BiasAddition, ForwardShape, GradientFlow, TEST(), DeepForwardShape, DeterministicForward, DiverseNeuronOutputs, NoBiasForwardShape (+1 more)

### Community 47 - "4.2 Message Protocol"
Cohesion: 0.20
Nodes (10): 4.1 Architecture Diagram, 4.2.1 Theorem Distribution (Python → C++), 4.2.2 Proof Candidate Submission (C++ → Python), 4.2.3 Verification Reward (Python → C++), 4.2.4 Training Metrics (C++ → Python), 4.2.5 Control Messages, 4.2 Message Protocol, 4.3 Protocol State Machine (+2 more)

### Community 48 - "CONTEXT_FOR_NEXT_AGENT — Angriffskrieg CTM Prover"
Cohesion: 0.20
Nodes (9): 0. 一句话现状, 1. 服务器, 2. 训练状态, 3. 关键文档索引, 4. 下次连接服务器后, 5. 未完成工作, CONTEXT_FOR_NEXT_AGENT — Angriffskrieg CTM Prover, 当前训练（ctm-train-goedel） (+1 more)

### Community 49 - "7. CTM Analysis: Core Questions Answered"
Cohesion: 0.20
Nodes (10): 7. CTM Analysis: Core Questions Answered, Proposal: Hybrid Synch-Attention, Q1: CTM's Tick Loop vs Universal Transformer's Recurrence Steps, Q2: Can Synchronization Matrix Be Replaced/Augmented by Attention?, Q3: Can Transformer-XL Segment Recurrence Combine with CTM?, Q4: Can Transformer Optimization Techniques Apply to CTM?, Q5: Best CTM + Transformer Hybrid Architecture, What Attention Does (Synch Matrix Does Not) (+2 more)

### Community 50 - "V2CTMCoreLoop"
Cohesion: 0.24
Nodes (6): CTMConfig, Tensor, Run the V2 CTM core loop over T internal ticks. Args: kv_features: (B, L,…, Retrieve and project the latest action synchronisation for cross-attention…, V2 CTM internal tick loop with residual/gated temporal skip connections.…, V2CTMCoreLoop

### Community 51 - "TestIntegration"
Cohesion: 0.20
Nodes (6): End-to-end integration tests., Full forward pass at proto scale (D=256)., All sync strategies should run without error., Both NLM types should train., Invalid configs should raise AssertionError., TestIntegration

### Community 52 - "Angriffskrieg CTM Prover — Architecture Design"
Cohesion: 0.22
Nodes (7): Angriffskrieg CTM Prover — Architecture Design, Appendix A: Reused Components from Glaubenskrieg, Appendix B: Key Differences from Sakana Reference Implementation, Appendix C: Residual Risks, Appendix D: Data Pipeline (Ralph Loop 1/25), Appendix E: V2 Architecture Improvements (Ralph Loop 1/25), Table of Contents

### Community 53 - "3. Class Hierarchy Design — C++ (LibTorch)"
Cohesion: 0.22
Nodes (9): 3.1 CTMConfig (C++ struct), 3.2 SuperLinear (C++), 3.3 NeuronLevelModel (C++), 3.4 SynchronizationMatrix (C++), 3.5 CTMCore (C++), 3.6 CrossAttentionBridge (C++), 3.7 CTMProverModel (C++ top-level), 3.8 Build System (+1 more)

### Community 54 - "2. Recurrent Memory Transformer (RMT)"
Cohesion: 0.22
Nodes (9): 2.1 Core Idea, 2.2 Architecture, 2.3 Key Mechanism, 2.4 Key Results, 2.5 Relevance to CTM, 2. Recurrent Memory Transformer (RMT), Memory-Augmented Attention, Memory Recurrence (+1 more)

### Community 55 - "test_ctm_core.py"
Cohesion: 0.31
Nodes (8): fixture, batch_size(), config(), config_no_stop(), Unit tests for the CTM Prover Python prototype. Covers all six required…, Small prototype configuration for fast tests., Config with adaptive stop disabled., seq_len()

### Community 56 - "prep_goedel_full.py"
Cohesion: 0.31
Nodes (8): get_last_assistant_content(), main(), parse_args(), Namespace, Tensor, Extract the content of the last assistant message. For 2-message samples:…, Save one shard to disk and return its path., save_shard()

### Community 57 - "D=512 Goedel 500K Training — Results (2026-07-24)"
Cohesion: 0.25
Nodes (7): Comparison: D=256 vs D=512, Configuration, D=512 Goedel 500K Training — Results (2026-07-24), Key Findings, Loss Curve, Recovery Path, Status: ✅ COMPLETED (checkpoints LOST on 20840)

### Community 58 - "SynapseModelImpl"
Cohesion: 0.25
Nodes (7): nn::Module, Sequential, SynapseModelImpl, D_, depth_, forward, mlp_

### Community 59 - "Recurrent Transformer Architectures — Research Notes for CTM Prover"
Cohesion: 0.25
Nodes (7): 6. Cross-Architecture Comparison Matrix, 9. References, Appendix A: Parameter Sharing Comparison, Papers, Recurrent Transformer Architectures — Research Notes for CTM Prover, Table of Contents, URLs

### Community 60 - "._forward_with_cache"
Cohesion: 0.29
Nodes (5): CTMConfig, Tensor, Process one layer with segment cache injection. Strategy: 1. If cache for this…, Encode tokenised theorem statement with optional segment recurrence. Args:…, TransformerEncoderLayer

### Community 61 - ".__init__"
Cohesion: 0.33
Nodes (3): Tensor, Tokenize one Leandojo tactic-state pair into model-compatible tensors. The…, Initialise a Leandojo dataset. Args: split: ``"train"`` (250K), ``"val"``…

### Community 62 - "8. Concrete Improvement Proposals for CTM Prover"
Cohesion: 0.29
Nodes (7): 8. Concrete Improvement Proposals for CTM Prover, P1: Add Pre-LN Normalization to Core Loop, P2: Gradient Checkpointing in Tick Loop, P3: ACT Ponder Cost Regularization, P4: Additive Attention over Past Timesteps in Synch Matrix, P5: RMT-Style Memory Tokens for Theorem Context, P6: Multi-Timescale Synch Accumulation

### Community 63 - ".__init__"
Cohesion: 0.38
Nodes (4): CTMConfig, Initialise the full CTM Prover model. Args: config: CTMConfig dataclass or dict…, Compute n_action_pairs for the given sync_strategy., Compute n_out_pairs for the given sync_strategy.

### Community 64 - "CrossAttentionBridgeImpl::CrossAttentionBridgeImpl"
Cohesion: 0.33
Nodes (5): CTMConfig, optional, Tensor, CrossAttentionBridgeImpl::CrossAttentionBridgeImpl(), CrossAttentionBridgeImpl::forward()

### Community 65 - "FeatureEncoderImpl::forward"
Cohesion: 0.33
Nodes (5): CTMConfig, Tensor, tuple, FeatureEncoderImpl::FeatureEncoderImpl(), FeatureEncoderImpl::forward()

### Community 66 - "._load"
Cohesion: 0.33
Nodes (3): Load raw records from HuggingFace or local JSONL., Load from HuggingFace ``datasets`` hub., Load from a local JSONL file. Expected fields per line match the Leandojo…

### Community 67 - "3. Transformer-XL"
Cohesion: 0.33
Nodes (6): 3.1 Core Idea, 3.2 Key Innovations, 3.3 Relevance to CTM, 3. Transformer-XL, Relative Positional Encoding, Segment-Level Recurrence

### Community 68 - "synapse.cpp"
Cohesion: 0.40
Nodes (4): CTMConfig, Tensor, SynapseModelImpl::forward(), SynapseModelImpl::SynapseModelImpl()

### Community 69 - "4. Compressive Transformer"
Cohesion: 0.40
Nodes (5): 4.1 Core Idea, 4.2 Architecture, 4.3 Relevance to CTM, 4. Compressive Transformer, Compression Methods

### Community 70 - ".forward"
Cohesion: 0.50
Nodes (3): Tensor, Generate tactic predictions for inference. Returns the argmax tactic class at…, Encode theorem and run CTM core loop. Args: token_ids: (B, L) BPE token IDs…

### Community 71 - "FALSIFICATION_SUMMARY"
Cohesion: 0.50
Nodes (3): Disproven, FALSIFICATION_SUMMARY, Pending

### Community 72 - "1. CTM Prover Architecture Overview"
Cohesion: 0.50
Nodes (4): 1.1 System Dataflow, 1.2 Component Summary, 1.3 Key Design Decisions, 1. CTM Prover Architecture Overview

### Community 73 - "5. Hyperparameter Defaults"
Cohesion: 0.50
Nodes (4): 5.1 Iteration 1 Small-Scale Prototype, 5.2 Parameter Count Estimation, 5.3 Scaling Path, 5. Hyperparameter Defaults

### Community 74 - "5. PATT (Parallel Adaptively Timestep Transformer)"
Cohesion: 0.50
Nodes (4): 5.1 Core Idea, 5.2 Mechanism, 5.3 Relevance to CTM, 5. PATT (Parallel Adaptively Timestep Transformer)

### Community 75 - "prep_goedel.py"
Cohesion: 0.67
Nodes (3): get_last_assistant_content(), main(), Extract the content of the last assistant message. For 2-message samples:…

## Knowledge Gaps
- **412 isolated node(s):** `D`, `d_hidden`, `M`, `T_max`, `D_out` (+407 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **7 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `CTMProofTokenizer` connect `CTMProofTokenizer` to `MiniF2FDataset`, `generate_simple_theorems`, `main`, `ProofDataset`, `LeandojoDataset`, `train.py`, `main`, `.__init__`, `.encode`, `prep_goedel.py`, `PreTokenizedLeandojo`, `train_v2.py`, `prep_goedel_full.py`, `test_dataset.py`, `.__init__`?**
  _High betweenness centrality (0.075) - this node is a cross-community bridge._
- **Why does `CTMProverModel` connect `CTMProverModel` to `ctm_prover_loss`, `main`, `CrossAttentionBridge`, `FeatureEncoder`, `.forward`, `train.py`, `main`, `.count_parameters`, `CTMConfig`, `TestIntegration`, `.__init__`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **Why does `SynchronizationMatrix` connect `SynchronizationMatrix` to `SynapseModel`, `CrossAttentionBridge`, `V2CTMCoreLoop`, `CTMConfig`?**
  _High betweenness centrality (0.033) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `CTMProofTokenizer` (e.g. with `ProofDataset` and `LeandojoDataset`) actually correct?**
  _`CTMProofTokenizer` has 10 INFERRED edges - model-reasoned connections that need verification._
- **Are the 7 inferred relationships involving `LeandojoDataset` (e.g. with `CTMProofTokenizer` and `TestCTMProofTokenizer`) actually correct?**
  _`LeandojoDataset` has 7 INFERRED edges - model-reasoned connections that need verification._
- **Are the 7 inferred relationships involving `MiniF2FDataset` (e.g. with `CTMProofTokenizer` and `TestCTMProofTokenizer`) actually correct?**
  _`MiniF2FDataset` has 7 INFERRED edges - model-reasoned connections that need verification._
- **Are the 27 inferred relationships involving `CTMConfig` (e.g. with `CTMCoreLoop` and `CrossAttentionBridge`) actually correct?**
  _`CTMConfig` has 27 INFERRED edges - model-reasoned connections that need verification._