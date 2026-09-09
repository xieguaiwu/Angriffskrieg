# Glaubenskrieg 代码复用目录

> 生成日期: 2026-07-06
> 源仓库: `/home/xieguiawu/Desktop/ML/Glaubenskrieg/`
> 目标项目: Angriffskrieg (NLM / CTM 相关模块)

---

## 1. RMSNorm

| 字段 | 内容 |
|------|------|
| **源文件** | `/home/xieguiawu/Desktop/ML/Glaubenskrieg/src/model/ctm_model.py` (L56–L66) |
| **类签名** | `class RMSNorm(nn.Module)` |
| **构造函数** | `RMSNorm(d_model: int, eps: float = 1e-6)` |
| **前向接口** | `forward(x: torch.Tensor) → torch.Tensor` — 输入 `(B, T, C)` 或 `(B, C)`，输出同形 |
| **核心逻辑** | `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight` |

**可复用性评估: 直接复用**

直接复制整个类即可。无外部依赖，纯 PyTorch 原生 ops (`pow`, `rsqrt`, `mean`)。可与 `nn.LayerNorm` 互换，参数数量更少（仅 `weight`，无 `bias`）。

**修改建议**: 无需修改。适配到 NLM 时直接导入或内联。

---

## 2. CausalConv1d

| 字段 | 内容 |
|------|------|
| **源文件** | `/home/xieguiawu/Desktop/ML/Glaubenskrieg/src/model/ctm_model.py` (L16–L44) |
| **类签名** | `class CausalConv1d(nn.Module)` |
| **构造函数** | `CausalConv1d(channels: int, kernel_size: int = 3)` |
| **前向接口** | `forward(x: torch.Tensor) → torch.Tensor` — `(B, T, C) → (B, T, C)` |
| **核心逻辑** | 深度分离因果卷积（`F.conv1d` + `groups=channels`），左 padd `(kernel_size - 1, 0)` |
| **参数** | `weight`: `(C, K)`, `bias`: `(C,)`, xavier_uniform 初始化 |

**可复用性评估: 直接复用 / 需修改**

- **直接复用场景**: CTM 编码器前端时序特征提取，输入 `(B, T, C)`，通道级因果卷积
- **NLM 场景**: 如有 history 编码需求，可直接复用。但 NLM 的 history 若使用不同维度布局（如 `(B, C, T)`），需调整 transpose 方向

**修改建议**:
- 若 NLM 已有 causal conv，此实现可作为参考
- 若要支持 `(B, C, T)` 输入格式，添加一个 `channel_last: bool = True` 参数来控制 transpose

---

## 3. RecurrentCTM._encode_loop 循环模式

| 字段 | 内容 |
|------|------|
| **源文件** | `/home/xieguiawu/Desktop/ML/Glaubenskrieg/src/model/loop_ctm.py` |
| **关键类** | `class RecurrentCTM(CTMStockModel)` (L49–L175) |
| **核心循环** | `encode()` (L120–L170) 和 `forward()` (L183–L245) |
| **循环结构** | 固定迭代 `n_loop_iters` (默认 3)，LayerNorm 残差连接 |
| **实现细节** | 第 0 次使用完整 `_encode_core(input_proj→conv→Mamba→bidir)`，后续仅 `_encode_blocks` (无 input_proj) |
| **可插拔融合** | `in_loop_fusion` + `set_cross_attn()` 允许交叉注意力注入到循环中间 |

**可复用性评估: 需修改**

核心模式（固定迭代编码 → LayerNorm 残差 → dropout）是通用的。但当前实现紧耦合于 `CTMStockModel._encode_blocks`。

**修改建议**:
- 提取为独立 mixin 或 wrapper，接受任意 `encode_fn: Callable[[Tensor], Tensor]`
- 从 NLM 角度: 循环的 `LayerNorm(h + x)` 残差可以复用为 NLM history encoder 的迭代精化

```python
# 提取后的通用接口
class IterativeRefiner(nn.Module):
    def __init__(self, d_model: int, n_iters: int = 3, loop_dropout: float = 0.1):
        ...
    def forward(self, x: Tensor, encode_fn: Callable) -> Tensor:
        for i in range(self.n_iters):
            h = encode_fn(x)
            x = self.dropout(self.norm(h + x)) if i < self.n_iters - 1 else h
        return x
```

---

## 4. CrossAssetAttention

| 字段 | 内容 |
|------|------|
| **源文件** | `/home/xieguiawu/Desktop/ML/Glaubenskrieg/src/model/multiasset_ctm.py` (L20–L62) |
| **类签名** | `class CrossAssetAttention(nn.Module)` |
| **构造函数** | `CrossAssetAttention(n_assets: int, d_model: int, attn_dropout: float = 0.1)` |
| **前向接口** | `forward(x: torch.Tensor) → torch.Tensor` — `(B, N, T, D) → (B, N, T, D)` |
| **核心逻辑** | QKV 注意力 + 低秩学习邻接偏置 `adj_U @ adj_V.T` (rank=min(4,N)) |
| **参数量** | 4个线性层 + 2个低秩矩阵 |

**可复用性评估: 直接复用**

CTM 的 cross-asset bridge 可以直接拿来做 NLM 资产间注意力。低秩邻接矩阵设计精良，参数量 `2*N*min(4,N)`，对大资产池友好。

**修改建议**: 
- 若 NLM 需要多资产间信息传播，直接复用
- 可考虑作为 `FusedMultiHeadCrossAttention` 的轻量替代（更少参数，无 GBDT bias）

---

## 5. FusedMultiHeadCrossAttention (GBDT+CTM 交叉注意力融合)

| 字段 | 内容 |
|------|------|
| **源文件** | `/home/xieguiawu/Desktop/ML/Glaubenskrieg/src/model/fused_attention.py` |
| **类签名** | `class FusedMultiHeadCrossAttention(nn.Module)` (L103–L247) |
| **构造函数** | `FusedMultiHeadCrossAttention(n_assets, d_model, n_heads=4, dropout=0.1, use_gbdt_bias=True, modulator_hidden=64, use_time_amp=False)` |
| **核心模块** | `GBDTModulator` (L15–L94) — MLP 将 GBDT 预测差值映射为 pairwise bias |
| **前向接口** | `forward(x) → (B,N,T,D)` 或 `(B*T,N,D) → 同形` |

**可复用性评估: 需修改**

多头部 + 可学习邻接偏置 + GBDT modulator + 时间放大。架构设计可直接复用，但 GBDT 部分需要适配到 NLM 的信号。

**修改建议**:
- `GBDTModulator`: 输入为 per-asset 标量预测，输出 pairwise bias。NLM 可以替换为其他辅助信号（GBDT 之外的先验）
- `use_gbdt_bias` → `use_aux_bias`，类型提示改为通用
- `set_gbdt_predictions` 接口可保留，但改名为 `set_aux_predictions`
- 时间放大 `use_time_amp` 在 NLM context 中可能不需要

---

## 6. Losses (composite_loss / sharpe_loss / directional_loss)

| 字段 | 内容 |
|------|------|
| **源文件** | `/home/xieguiawu/Desktop/ML/Glaubenskrieg/src/model/losses.py` |
| **核心函数** | `composite_loss()` (L110–L187), `sharpe_loss()` (L20–L61), `directional_loss()` (L63–L74) |
| **辅助类** | `LossConfig` (dataclass), `LearnableWeights` (uncertainty weighting) |
| **梯度流** | MSE: 直接梯度; Sharpe: 通过 `tanh(positions)*actual_returns` 梯度; Directional: cross-entropy; Pinball: 分位数梯度; L2: weight decay |

**可复用性评估: 直接复用**

`composite_loss` 已经通用化: 接收 `predictions`, `regression_target`, `class_targets`, `model_parameters`。支持多资产场景 (`num_regression` 参数)。`LearnableWeights` 独立可用。

**修改建议**:
- `sharpe_loss` 需要 `actual_returns` 作为第二个参数，NLM 需要确保 ground-truth returns 可用
- `LossConfig` dataclass 可以直接 import
- `directional_loss` 的 3 类方向分类对任何方向预测任务通用

---

## 7. WalkForwardTrainer / WalkForwardTrainerAdvanced 训练循环

| 字段 | 内容 |
|------|------|
| **源文件** | `/home/xieguiawu/Desktop/ML/Glaubenskrieg/src/train/trainer.py` (L95–L175) 和 `src/train/advanced_trainer.py` (L80–L298) |
| **类签名** | `class WalkForwardTrainer` 和 `class WalkForwardTrainerAdvanced` |
| **核心骨架** | `walk_forward_windows()` → per-window: 创建模型 → 训练epoch → validate → early stopping |
| **Advanced 特性** | `LossWrapper`, `LossWarmupScheduler`, `lr_warmup_cosine`, `train_epoch_advanced`, `validate_advanced` |
| **工具函数** | `train_epoch()` (L10–L33), `validate()` (L40–L130) |

**可复用性评估: 需修改**

训练循环骨架是通用的 walk-forward 模式。但:
- `validate()` 中布局假设强（`pred[:, -1, 0]` 取最后一时间步第 0 通道）
- `LossWrapper` 紧耦合于 `composite_loss` 的接口

**修改建议**:
- 提取 walk-forward 窗口迭代逻辑（`_walk_forward_utils.py` 已有），共享窗口划分
- `validate` 指标计算函数替换为 NLM 自己的评分函数
- `LossWrapper` 保持接口兼容，但 `class_targets_fn` 可替换
- `LossWarmupScheduler` 和 `lr_warmup_cosine` 直接复用

---

## 8. Hoffnung CMake 构建配置

| 字段 | 内容 |
|------|------|
| **源文件** | `/home/xieguiawu/Desktop/ML/Glaubenskrieg/Hoffnung/CMakeLists.txt` |
| **CMake 版本** | `cmake_minimum_required(VERSION 3.18)` |
| **C++ 标准** | `CXX_STANDARD 17` |
| **依赖** | `LibTorch` (find_package Torch), `pybind11`, `OpenMP` |
| **项目结构** | 3 个构建目标: (1) `gbdt_objects` 对象库 (2) `gbdt_core` 共享库 (3) `gbdt_python` pybind11 模块 |
| **源文件** | `src/tree.cpp`, `builder.cpp`, `gbdt.cpp`, `inference_engine.cpp`, `python_bindings.cpp` |
| **头文件** | `include/gbdt/{config, tree, builder, gbdt, inference_engine, json_utils}.h` |
| **测试** | `tests/test_tree.cpp` |
| **发布安装** | install TARGETS + HEADERS + Python package |

**可复用性评估: 直接复用**

CMakeLists.txt 是成熟的 LibTorch+pybind11+OpenMP 模板。直接复制到 Angriffskrieg 即可。

**修改建议**:
- 替换 `project(gbdt-core)` → `project(angriffskrieg-core)` 或类似
- 替换源文件列表为 NLM 自己的 C++ 核心
- 注意: 需要 CMake 3.18+, PyTorch C++ API 需与 Python 版本对齐

---

## 9. 序列化 (save/load model + ensemble)

| 字段 | 内容 |
|------|------|
| **源文件** | `/home/xieguiawu/Desktop/ML/Glaubenskrieg/src/utils/serialization.py` |
| **核心函数** | `save_ctm_model()`, `load_ctm_model()`, `save_gbdt_model()`, `load_gbdt_model()`, `save_ensemble()`, `save_ensemble_trainer_state()`, `load_ensemble_trainer_state()` |
| **保存格式** | CTM: PyTorch `.pt` (state_dict) + YAML 配置; GBDT: `.json` (to_json); 组合: `.pt` 打包 |
| **特殊设计** | `save_ensemble_trainer_state()` 打包全部状态+配置进一个 `.pt` 文件，含 `loss_config`, `gbdt_config`, `feature_importance` |

**可复用性评估: 需修改**

序列化模式（state_dict + config + JSON）通用。但:
- `save_gbdt_model` 依赖 `to_json()` 接口
- `save_ensemble_trainer_state` 对 CTM+GBDT 耦合

**修改建议**:
- 保留 `save_model`/`load_model` 的 PyTorch state_dict + config 模式
- 替换 `gbdt_json` 为 NLM 自己的序列化格式
- `save_ensemble_trainer_state` 的"全状态打包"模式值得复用（打包所有子模型状态+配置+优化器状态）

---

## 10. YAML 配置结构

| 字段 | 内容 |
|------|------|
| **源文件** | `/home/xieguiawu/Desktop/ML/Glaubenskrieg/configs/default.yaml` |
| **顶层键** | `scale`, `model`, `scaling`, `data`, `loss`, `trainer`, `device`, `output` |
| **模型配置** | `input_dim`, `model_dim`, `state_dim`, `conv_kernel`, `n_layers`, `output_dim`, `dropout`, `use_decomp`, `bidirectional`, `seq_len`, `parallel_scan` |
| **Trainer 配置** | `n_epochs`, `batch_size`, `lr`, `weight_decay`, `grad_clip`, `patience`, `step_size`, `train_window`, `val_window`, `purge_period`, `warmup_steps`, `ramp_steps`, `lr_warmup_epochs` |
| **Loss 配置** | `lambda_mse`, `lambda_sharpe`, `lambda_directional`, `lambda_pinball`, `lambda_reg`, `pinball_tau` |
| **额外配置** | `configs/scale_large.yaml`, `scale_loop.yaml`, `scale_loop_large.yaml`, `scale_portfolio.yaml`, `execution_default.yaml` |

**可复用性评估: 直接复用**

配置结构设计清晰，层次分明。可直接作为 Angriffskrieg YAML 配置的模板。

**修改建议**:
- 替换 `model.input_dim` 等 CTM-specific 参数为 NLM 模型参数
- 保留 `trainer` 段和 `loss` 段的结构
- 可添加 NLM-specific 段如 `tokenizer`, `embedding`, `transformer` 等

---

## 汇总

| # | 组件 | 可复用性 | 工作量 |
|---|------|----------|--------|
| 1 | RMSNorm | **直接复用** | 1 分钟 |
| 2 | CausalConv1d | **直接复用** | 1 分钟 |
| 3 | RecurrentCTM loop | **需修改**（提取为通用 IterativeRefiner） | 30 分钟 |
| 4 | CrossAssetAttention | **直接复用** | 5 分钟 |
| 5 | FusedMultiHeadCrossAttention | **需修改**（泛化 GBDT 信号） | 30 分钟 |
| 6 | Losses (composite_loss) | **直接复用** | 5 分钟 |
| 7 | WalkForwardTrainer 骨架 | **需修改**（验证指标/损失桥接） | 1 小时 |
| 8 | Hoffnung CMake | **直接复用**（模板） | 15 分钟 |
| 9 | 序列化 | **需修改**（替换 GBDT 部分） | 30 分钟 |
| 10 | YAML 配置 | **直接复用**（模板） | 10 分钟 |

**总估计: 约 3 小时**（含测试适配）
