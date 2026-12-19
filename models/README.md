# Quant Toy — 模型资产说明 (Models & Model Card)

[简体中文](README.md) | [English](README_EN.md)

本系统采用 **「表格树校准模型（主选股）+ 微调小参数 LLM（动态仓位缩放）」** 双模型协同架构。各模型资产的获取与部署方式如下：

---

## 1. 模型资产总览

| 模型名称 | 作用 | 格式与体积 | 获取状态 / 托管位置 |
| :--- | :--- | :--- | :--- |
| **Tree Calibrator** | 主选股信号引擎（仅取 Grade A） | `joblib` (`1.0 MB`) | **已内置于本仓库**：[data/calibration/tree_calibrator.joblib](../data/calibration/tree_calibrator.joblib) |
| **Qwen3-4B LoRA Adapter** | 微调适配器（用于复现/续训/自定义量化） | `safetensors` (`~132 MB`) | 可通过 [colab_sft_and_infer.ipynb](../notebooks/colab_sft_and_infer.ipynb) 复现（后续亦可同步上传 Hugging Face） |
| **Qwen3-4B Quantized GGUF** | 线上 CPU 推理部署权重（合并 LoRA 后量化） | `Q4_K_M GGUF` (`~2.4 GB`) | **[Google Drive 直接下载](https://drive.google.com/file/d/1s3xmodEWFQrYR3odaGY0ETzMi8uDfboR/view?usp=sharing)**（文件 ID：`1s3xmodEWFQrYR3odaGY0ETzMi8uDfboR`） |

> **说明**：由于 GitHub 单文件硬上限为 `100 MB`（Release 单文件上限 `2 GB`），`2.4 GB` 的量化 GGUF 模型托管在 Google Drive（见上表链接），代码仓库同步保留完整训练 Notebook（[colab_sft_and_infer.ipynb](../notebooks/colab_sft_and_infer.ipynb)）与微调数据（[datasets/sft/](../datasets/sft/)），任何人均可直接下载部署或从零复现。

---

## 2. Tree Calibrator（已内置）

- **文件路径**：`data/calibration/tree_calibrator.joblib`
- **模型结构**：`70% LightGBM`（3-class `SL / TO / TP`）+ `30% LogisticRegression` + `IsotonicRegression` 概率校准。
- **训练口径**：严格仅在 `Train` 切分（`2023-12` → `2025-12`）使用 5-fold Purged OOF + 3 天 Embargo 拟合，输入共 42 维特征（35 维数值 + 1 维 `is_rth` + 6 维有序分类）。
- **一致性校验**：经 [scripts/export_tree_calibrator.py](../scripts/export_tree_calibrator.py) 验证，导出模型在全量 `Test` 集上与离线校准输出完全一致（无差异复现）。
- **评级阈值**：`expected_r_A = -0.08094`、`expected_r_B = -0.13083`、`expected_r_C = -0.20796`、`p_hat_floor_B = 0.2702`（见 [grade_kelly_map.json](../data/calibration/grade_kelly_map.json)）。

---

## 3. Fine-Tuned LLM：`Qwen3-4B-Instruct-2507` LoRA

### 3.1 训练配置与超参数

| 配置项 | 参数值 |
| :--- | :--- |
| 底座模型 | `Qwen/Qwen3-4B-Instruct-2507`（Apache-2.0，纯非思考指令版，无 `<think>` 冗余） |
| 微调方法 | LoRA（`r=16`, `alpha=32`, `dropout=0.05`, `bias="none"`） |
| 注入模块 | 全量 Attention + MLP：`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| 可训练参数 | `33,030,144`（占全参 `0.8145%`） |
| 损失计算 | **Completion-Only Loss**（System + User Prompt 全部 mask 为 `-100`，仅对 Assistant JSON 计算 Loss） |
| 训练环境 | Google Colab A100 (40GB)，`bf16 + SDPA + gradient_checkpointing=True` |
| 实际收敛步数 | `1 Epoch`（`559` steps，Effective Batch Size `32`，`lr=2e-4` cosine，`warmup_steps=80`） |
| 训练 / 验证 Loss | Step 200: `0.0287 / 0.0208` → Step 400: `0.0191 / 0.0155` → Step 559: `0.0172 / 0.0131`（同步平稳收敛，未见明显过拟合迹象） |

### 3.2 样本外评估结果

- **`test_messages.jsonl`（`n = 2,400` 独立测试集）**：
  - `JSON Valid Rate`: **`100.00%`**
  - `Exact Key Order Rate` (`analysis → setup_grade → action`): **`100.00%`**
  - `Action Accuracy`: `74.79%`（`BUY Precision 49.59%` / `BUY Recall 50.67%`）
  - `Grade Accuracy`: `66.71%`
- **连续测试流回测（Test 集前 `15,000` 根连续 K 线，扣除 5 bps 双边滑点）**：
  - 单独使用 LLM 选股的表现弱于纯树模型；但采用 **`Tree(A)` 主选股 + `Qwen3-4B` 动态仓位（`BUY → 5%` / `SKIP → 3%`）** 时，在以小幅让渡绝对收益（`+1.61% → +1.40%`）为代价的前提下，最大回撤降低 **35%**（`-0.20% → -0.13%`），年化夏普比率升至 **`+6.202`**，盈亏因子（Profit Factor）升至 **`1.150`**（注：年化值基于短周期连续测试样本折算，用于同口径横向对比）。

---

## 4. 下载与本地启动推理（`llama.cpp`）

可直接通过 **Google Drive** 下载量化版 `qwen3-4b-quant-q4_k_m.gguf`，然后启动本地 OpenAI 兼容推理服务：

```bash
# 方式 A：浏览器打开 Google Drive 下载并放到 ./models/qwen3-4b-quant-q4_k_m.gguf
# https://drive.google.com/file/d/1s3xmodEWFQrYR3odaGY0ETzMi8uDfboR/view?usp=sharing

# 方式 B：使用 gdown 命令行下载
pip install -U gdown
gdown 1s3xmodEWFQrYR3odaGY0ETzMi8uDfboR -O ./models/qwen3-4b-quant-q4_k_m.gguf

# 启动 llama.cpp 本地推理服务（供 collect_live_data.py 与 paper_trader.py 调用）
llama-server \
  -m ./models/qwen3-4b-quant-q4_k_m.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 2048 \
  --threads 4
```

---

## 5. 作者后续上传权重到 Hugging Face 速查（供维护用）

> 现成的 Hugging Face 仓库首页文档已准备好，见 [models/HF_MODEL_CARD.md](HF_MODEL_CARD.md)。

从 Google Drive 下载 `best_lora/` 和 `qwen3-4b-quant-q4_k_m.gguf` 到本地 `models/` 目录后，执行：

```bash
pip install -U huggingface_hub
huggingface-cli login

# 1. 创建公开模型仓库（若尚未创建）
huggingface-cli repo create quant-toy-qwen3-4b --type model

# 2. 上传 Model Card、LoRA 权重与量化版 GGUF
huggingface-cli upload finnianryan/quant-toy-qwen3-4b models/HF_MODEL_CARD.md README.md
huggingface-cli upload finnianryan/quant-toy-qwen3-4b models/qwen3-4b-quant-q4_k_m.gguf qwen3-4b-quant-q4_k_m.gguf
huggingface-cli upload finnianryan/quant-toy-qwen3-4b models/best_lora best_lora
```
