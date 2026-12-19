# Quant Toy — Model Assets & Serving Guide

[简体中文](README.md) | [English](README_EN.md)

This system uses a **Tabular Tree Calibrator (Primary Signal Selection) + Fine-Tuned Small-Parameter LLM (Dynamic Position Sizing)** dual-model architecture. Details for obtaining, reproducing, and serving each asset are listed below.

---

## 1. Model Asset Summary

| Model | Role | Format & Size | Availability / Hosting |
| :--- | :--- | :--- | :--- |
| **Tree Calibrator** | Primary signal backbone (Grade A only) | `joblib` (`1.0 MB`) | **Included in repository**: [data/calibration/tree_calibrator.joblib](../data/calibration/tree_calibrator.joblib) |
| **Qwen3-4B LoRA Adapter** | Fine-tuned adapter (reproduction / continued SFT / custom quant) | `safetensors` (~`132 MB`) | Reproducible via [colab_sft_and_infer.ipynb](../notebooks/colab_sft_and_infer.ipynb) (can also be mirrored to Hugging Face) |
| **Qwen3-4B Quantized GGUF** | Merged & quantized weights for local CPU serving | `Q4_K_M GGUF` (~`2.4 GB`) | **[Google Drive Direct Download](https://drive.google.com/file/d/1s3xmodEWFQrYR3odaGY0ETzMi8uDfboR/view?usp=sharing)** (File ID: `1s3xmodEWFQrYR3odaGY0ETzMi8uDfboR`) |

> **Hosting Note**: Because GitHub enforces a `100 MB` per-file limit (`2 GB` per Release asset), the `2.4 GB` quantized GGUF is hosted on Google Drive while the full training notebook ([colab_sft_and_infer.ipynb](../notebooks/colab_sft_and_infer.ipynb)) and SFT datasets ([datasets/sft/](../datasets/sft/)) are included directly in this repository for full reproducibility.

---

## 2. Tree Calibrator (Built-In)

- **File Path**: `data/calibration/tree_calibrator.joblib`
- **Architecture**: `70% LightGBM` (3-class `SL / TO / TP`) + `30% LogisticRegression` + `IsotonicRegression` probability calibration.
- **Training Protocol**: Fit strictly on the `Train` split (`2023-12` → `2025-12`) using 5-fold Purged OOF with 3-day Embargo across 42 features (35 numerical + 1 `is_rth` + 6 ordinal categorical).
- **Parity Verification**: Verified via [scripts/export_tree_calibrator.py](../scripts/export_tree_calibrator.py) to match offline calibration outputs identically across the entire `Test` split.
- **Grade Thresholds**: `expected_r_A = -0.08094`, `expected_r_B = -0.13083`, `expected_r_C = -0.20796`, `p_hat_floor_B = 0.2702` (see [grade_kelly_map.json](../data/calibration/grade_kelly_map.json)).

---

## 3. Fine-Tuned LLM: `Qwen3-4B-Instruct-2507` LoRA

### 3.1 Training Configuration & Hyperparameters

| Setting | Value |
| :--- | :--- |
| Base Model | `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, native non-thinking instruct variant without `<think>` overhead) |
| Fine-Tuning Method | LoRA (`r=16`, `alpha=32`, `dropout=0.05`, `bias="none"`) |
| Target Modules | All Attention + MLP projections: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Trainable Parameters | `33,030,144` (`0.8145%` of total parameters) |
| Loss Function | **Completion-Only Loss** (System + User prompts masked to `-100`; loss computed strictly on Assistant JSON) |
| Hardware & Precision | Google Colab A100 (40GB), `bf16 + SDPA + gradient_checkpointing=True` |
| Convergence Schedule | `1 Epoch` (`559` steps, Effective Batch Size `32`, `lr=2e-4` cosine, `warmup_steps=80`) |
| Train / Val Loss | Step 200: `0.0287 / 0.0208` → Step 400: `0.0191 / 0.0155` → Step 559: `0.0172 / 0.0131` (smooth joint convergence without obvious overfitting) |

### 3.2 Out-of-Sample Evaluation

- **`test_messages.jsonl` (`n = 2,400` held-out test set)**:
  - `JSON Valid Rate`: **`100.00%`**
  - `Exact Key Order Rate` (`analysis → setup_grade → action`): **`100.00%`**
  - `Action Accuracy`: `74.79%` (`BUY Precision 49.59%` / `BUY Recall 50.67%`)
  - `Grade Accuracy`: `66.71%`
- **Sequential Test Stream Backtest (first `15,000` consecutive Test bars, 5 bps round-trip slippage)**:
  - Standalone LLM selection underperforms the pure tree baseline; however, pairing **`Tree(A)` selection with `Qwen3-4B` dynamic sizing (`BUY → 5%` / `SKIP → 3%`)** trades a modest portion of absolute return (`+1.61% → +1.40%`) to reduce maximum drawdown by **35%** (`-0.20% → -0.13%`), lifting annualized Sharpe to **`+6.202`** and Profit Factor to **`1.150`** *(short-horizon annualized figures shown for apples-to-apples comparison)*.

---

## 4. Download & Local Serving (`llama.cpp`)

Download `qwen3-4b-quant-q4_k_m.gguf` from Google Drive and launch a local OpenAI-compatible inference server:

```bash
# Option A: Download manually via browser to ./models/qwen3-4b-quant-q4_k_m.gguf
# https://drive.google.com/file/d/1s3xmodEWFQrYR3odaGY0ETzMi8uDfboR/view?usp=sharing

# Option B: Download via gdown CLI
pip install -U gdown
gdown 1s3xmodEWFQrYR3odaGY0ETzMi8uDfboR -O ./models/qwen3-4b-quant-q4_k_m.gguf

# Launch llama.cpp server (consumed by collect_live_data.py and paper_trader.py)
llama-server \
  -m ./models/qwen3-4b-quant-q4_k_m.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 2048 \
  --threads 4
```

---

## 5. Maintainer Reference: Uploading Weights to Hugging Face

> A ready-to-use Hugging Face Model Card is provided in [models/HF_MODEL_CARD.md](HF_MODEL_CARD.md).

After placing `best_lora/` and `qwen3-4b-quant-q4_k_m.gguf` under `models/`, run:

```bash
pip install -U huggingface_hub
huggingface-cli login

# 1. Create public model repo (if not yet created)
huggingface-cli repo create quant-toy-qwen3-4b --type model

# 2. Upload Model Card, quantized GGUF, and LoRA adapter
huggingface-cli upload finnianryan/quant-toy-qwen3-4b models/HF_MODEL_CARD.md README.md
huggingface-cli upload finnianryan/quant-toy-qwen3-4b models/qwen3-4b-quant-q4_k_m.gguf qwen3-4b-quant-q4_k_m.gguf
huggingface-cli upload finnianryan/quant-toy-qwen3-4b models/best_lora best_lora
```
