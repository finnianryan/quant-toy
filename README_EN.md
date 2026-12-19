# Quant Toy

[简体中文](README.md) | [English](README_EN.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-green.svg)](requirements.txt)
[![Base Model](https://img.shields.io/badge/Base_Model-Qwen3--4B--Instruct--2507-purple.svg)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[![Trading Mode](https://img.shields.io/badge/Execution-Alpaca_Paper_Trading-orange.svg)](scripts/paper_trader.py)

An end-to-end **Long-Only US Equity `15m` intraday quantitative research, LLM fine-tuning co-decision, and Alpaca Paper Trading automated execution system**.

Core philosophy: **Do not rely on a small-parameter LLM to independently determine position sizing or manage risk.** Instead, decompose the workflow into a four-layer collaborative architecture—**Tabular Tree Model (Signal Selection) + Locally Fine-Tuned `Qwen3-4B` (Dynamic Position Sizing) + External Event Intelligence Guard (Event Risk Control) + Deterministic Python Risk Engine (Hard Guardrails & Execution)**—running automatically on a cloud server synced to US equity market hours for continuous paper trading and data-flywheel collection.

> **Ongoing Updates**: This system is deployed and continuously running on Alpaca Paper Trading. **Latest trading logs and phase performance metrics will be continuously updated in [reports/LIVE_PERFORMANCE_REPORT_EN.md](reports/LIVE_PERFORMANCE_REPORT_EN.md).** The quantized `Qwen3-4B` model (`qwen3-4b-quant-q4_k_m.gguf`) is available via **[Google Drive Direct Download](https://drive.google.com/file/d/1s3xmodEWFQrYR3odaGY0ETzMi8uDfboR/view?usp=sharing)** (and can also be mirrored to Hugging Face).

---

## Documentation Navigation

| Module | Description | Direct Links |
| :--- | :--- | :--- |
| **1. System Architecture** | Layered decision pipeline, mathematical formulation, Tree+LLM synergy, risk guardrails, and cloud deployment loop | [docs/en/ARCHITECTURE.md](docs/en/ARCHITECTURE.md) (Technical Deep Dive)<br>[docs/en/TECHNICAL_OVERVIEW.md](docs/en/TECHNICAL_OVERVIEW.md) (Accessible Overview) |
| **2. Data Pipeline & Scripts** | 3-year SIP market data ingestion, historical earnings/macro calendars, 42 leak-free features, Triple Barrier labeling, Purged OOF calibration, and full reproduction scripts | [docs/en/DATA_PIPELINE.md](docs/en/DATA_PIPELINE.md)<br>[scripts/](scripts/) · [notebooks/colab_sft_and_infer.ipynb](notebooks/colab_sft_and_infer.ipynb) |
| **3. SFT Fine-Tuning Dataset** | Complete `22,682` SFT instruction-tuning samples (`train/val/test`) + `15,000` out-of-sample sequential predictions (gzip-compressed, ~`4.9 MB` total) | [datasets/README_EN.md](datasets/README_EN.md)<br>[datasets/sft/](datasets/sft/) |
| **4. Trained Model Assets** | Built-in `tree_calibrator.joblib` (~`1.0 MB`); fine-tuned `Qwen3-4B` quantized `Q4_K_M GGUF` via **[Google Drive Download](https://drive.google.com/file/d/1s3xmodEWFQrYR3odaGY0ETzMi8uDfboR/view?usp=sharing)** & local serving guide | [models/README_EN.md](models/README_EN.md)<br>[data/calibration/tree_calibrator.joblib](data/calibration/tree_calibrator.joblib) |
| **5. Evaluation & Paper Trading Report** | Out-of-sample backtest benchmarks + live Alpaca Paper Trading results and trade-by-trade logs (**Continuously Updated**) | [reports/LIVE_PERFORMANCE_REPORT_EN.md](reports/LIVE_PERFORMANCE_REPORT_EN.md) |

---

## Architecture Overview

```text
Alpaca SIP 15m/1d Market Data + Live Bid/Ask Quotes (15 Liquid US Large-Caps + SPY/QQQ Benchmarks)
        │
        ▼
  Leak-Free Multi-Timeframe Feature Engineering (15m + 1h + 1d + Dual-Benchmark CAPM Alpha + ToD RVOL + Candle Microstructure + Earnings/Macro Calendars)
        │
        ├──► 1. Tree Calibrator (70% LightGBM + 30% Logistic + Isotonic, Train-only Purged OOF)
        │        └─ Primary Signal Backbone: selects only top-expectancy Grade A entry candidates
        │
        ├──► 2. Fine-Tuned Local LLM (`Qwen3-4B-Instruct-2507` LoRA Q4_K_M @ llama-server)
        │        └─ Dynamic Position Sizing: LLM=BUY → 5.0% equity; LLM=SKIP / fallback → 3.0% equity
        │
        ├──► 3. External Event Intel Guard (Scheduled pre-market news risk feed, 6h TTL auto-expiry)
        │        └─ BLOCK_BUY hard veto; HALVE_SIZE position halving (0.5x)
        │
        ▼
  4. Deterministic Python Risk & Execution Engine (Alpaca Native Bracket Order: +2.0 ATR TP / -1.0 ATR SL / 4.5h Timeout / 15:45 ET RTH Flatten & Half-Day Adaptation)
```

---

## Performance Highlights

### 1. Out-of-Sample Sequential Backtest Comparison (Stage 6, First `15,000` Consecutive Test Bars, 5 bps Round-Trip Slippage)

| Strategy Configuration | Trades | TP Hit Rate | Positive-Return Rate | Compounded Return | Max Drawdown | Annualized Sharpe | Profit Factor (PF) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tree Baseline (Grade A) | 649 | 29.89% | 41.91% | +1.61% | -0.20% | +5.393 | 1.142 |
| Qwen3-4B Standalone (A-only) | 265 | 26.79% | 35.85% | -0.70% | -0.99% | -1.982 | 0.858 |
| **Tree(A) + Qwen3-4B Dynamic Sizing (5%/3%)** | **649** | **29.89%** | **41.91%** | **+1.40%** | **-0.13%** | **+6.202** | **1.150** |
| **Tree(A) & LLM(A) Consensus** | 92 | **33.70%** | 40.22% | +0.27% | -0.24% | +2.216 | **1.187** |

> Compared with the pure Tree(A) baseline, introducing fine-tuned `Qwen3-4B` dynamic position sizing preserves trade count and win rate while trading a modest portion of absolute return (`+1.61% → +1.40%`) to **reduce maximum drawdown by 35%** (`-0.20% → -0.13%`), lifting the annualized Sharpe ratio from `+5.393` to **`+6.202`** *(Note: annualized figures are extrapolated from the short-horizon first 15,000 consecutive Test bars and are intended strictly for apples-to-apples comparison across strategies).*

### 2. Live Paper Trading Summary (Alpaca Paper Trading, Continuously Updated)

- **Cumulative Performance (`2026-12-16` to `2026-12-18`, 3 trading days)**: Account equity grew from `$100,000.00` to `$100,360.30` (`+0.36%`), with a maximum intraday drawdown of **`-0.081%`**; `33` closed round-trip trades (`22` wins / `11` losses, **`66.7%`** win rate, realized payoff ratio **`2.90 : 1`**, flat at period close).
- *Statistical Note: The live paper-trading sample currently spans only 3 trading days and includes 7 profitable overnight open-liquidation exits caused by an early-version after-hours flatten bug; results are not yet statistically significant. The defect was patched and deployed on `2026-12-19`.*
- Full trade-by-trade execution logs, risk reviews, and ongoing updates are available in **[Evaluation & Paper Trading Report](reports/LIVE_PERFORMANCE_REPORT_EN.md)** and **[Dec 17–18 Phase Report](reports/daily_report_2026-12-18_EN.md)**.

---

## Repository Structure

```text
quant-toy/
├── README.md                            # Chinese README
├── README_EN.md                         # English README (this file)
├── LICENSE                              # Apache-2.0 License
├── .env.example                         # Environment variable template (copy to .env)
├── config.py                            # Central config: universe, sessions, Triple Barrier, risk limits
├── requirements.txt                     # Python dependencies
├── docs/
│   ├── ARCHITECTURE.md                  # System architecture deep dive (ZH)
│   ├── TECHNICAL_OVERVIEW.md            # Accessible system overview (ZH)
│   ├── DATA_PIPELINE.md                 # Data pipeline & full reproduction guide (ZH)
│   ├── intel_schedule_prompt.md         # External event intel schedule prompt & JSON Schema (ZH)
│   ├── drive_backup_apps_script.md      # Incremental Google Drive backup guide (ZH)
│   └── en/                              # Full English documentation counterparts
├── datasets/
│   ├── README.md / README_EN.md         # SFT Dataset Card & loading examples (ZH / EN)
│   └── sft/                             # Complete SFT splits (*.jsonl.gz) + OOS predictions + QA report
├── models/
│   ├── README.md / README_EN.md         # Model assets, training hyperparams & serving guide (ZH / EN)
│   └── HF_MODEL_CARD.md                 # Hugging Face Model Hub card
├── reports/
│   ├── LIVE_PERFORMANCE_REPORT.md       # Offline backtest + paper trading master report (ZH)
│   ├── LIVE_PERFORMANCE_REPORT_EN.md    # Offline backtest + paper trading master report (EN)
│   ├── daily_report_2026-12-16[_EN].md  # Initial 24h trade-by-trade review (ZH / EN)
│   └── daily_report_2026-12-18[_EN].md  # Dec 17–18 phase review covering all 33 closed trades (ZH / EN)
├── notebooks/
│   └── colab_sft_and_infer.ipynb        # Colab A100/L4 LoRA SFT, merge & vLLM batch inference notebook
├── scripts/
│   ├── test_alpaca.py                   # Alpaca API connectivity & account verification
│   ├── fetch_history.py                 # Stage 1: Fetch 3-year Alpaca SIP 15m + 1d historical bars
│   ├── build_events.py                  # Stage 2: Build 15-symbol earnings (AMC/BMO) + FOMC/CPI/NFP calendars
│   ├── build_features.py                # Stage 3: Leak-free multi-timeframe features & 5 bps Triple Barrier labels
│   ├── calibrate_signals.py             # Stage 4: Train-only 5-fold Purged OOF calibration & tree backtest
│   ├── build_dataset.py                 # Stage 4b: Calibration-guided SFT JSONL & sequential stream export
│   ├── eval_llm_backtest.py             # Stage 6: Apples-to-apples sequential backtest (LLM vs Tree Baseline)
│   ├── export_tree_calibrator.py        # Stage 7b: Export production tree_calibrator.joblib
│   ├── collect_live_data.py             # Stage 7a: Live 15m market/intel/LLM collector & Triple Barrier auto-labeler
│   ├── paper_trader.py                  # Stage 7c: Alpaca Paper Trading automated execution engine
│   └── sync_live_to_drive.py            # Incremental backup of live logs & Alpaca fills to Google Drive
└── data/
    ├── events/                          # Built-in 3-year earnings & macro event calendars
    └── calibration/                     # Built-in tree_calibrator.joblib, Kelly maps & eval reports
```

---

## Quick Start

### 1. Environment Setup & API Keys

Python 3.11+ is recommended:

```bash
git clone https://github.com/finnianryan/quant-toy.git
cd quant-toy

python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
```

Fill in your Alpaca Paper Trading API credentials in `.env` (`APCA_PAPER=true` is locked by default), then verify connectivity:

```bash
python scripts/test_alpaca.py
```

### 2. Full Offline Reproduction (Stage 1–6)

> To reproduce only the LLM fine-tuning step, extract `datasets/sft/*.jsonl.gz` and jump directly to Stage 5. See [datasets/README_EN.md](datasets/README_EN.md).

```bash
# Stage 1: Fetch 3-year Alpaca SIP 15m + 1d historical bars
python scripts/fetch_history.py

# Stage 2: Build historical earnings and macro event calendars
python scripts/build_events.py

# Stage 3: Multi-timeframe feature engineering & 5 bps slippage Triple Barrier labeling
python scripts/build_features.py

# Stage 4: Train-only 5-fold Purged OOF calibration + tree baseline backtest
python scripts/calibrate_signals.py

# Stage 4b: Generate SFT fine-tuning splits and sequential backtest streams
python scripts/build_dataset.py

# Stage 5: Run notebooks/colab_sft_and_infer.ipynb for Qwen3-4B LoRA SFT and inference

# Stage 6: Apples-to-apples sequential evaluation & export production tree calibrator
python scripts/eval_llm_backtest.py
python scripts/export_tree_calibrator.py
```

### 3. Local / Cloud Paper Trading Execution (Stage 7)

Start the local `llama-server` first (see [models/README_EN.md](models/README_EN.md)), or test with `--tree-only` mode:

```bash
# 1. Single dry-run cycle (default --dry-run, no orders submitted)
python scripts/paper_trader.py --once --dry-run

# 2. Start live data collection & auto-labeling flywheel
python scripts/collect_live_data.py --loop

# 3. Start Alpaca Paper Trading automated execution loop
python scripts/paper_trader.py --loop --live-paper
```

---

## Safety Lock, License & Disclaimer

- **Paper Trading Hard Lock**: [scripts/paper_trader.py](scripts/paper_trader.py) hard-enforces `config.APCA_PAPER is True` at startup and defaults to `--dry-run`. Orders are sent to the Alpaca Paper account only when `--live-paper` is explicitly passed.
- **License**: All source code, documentation, and fine-tuned model weights are released under the **[Apache-2.0 License](LICENSE)** (matching the base model `Qwen/Qwen3-4B-Instruct-2507`).
- **Disclaimer**: This repository is provided strictly for quantitative trading research, small-parameter LLM fine-tuning experiments, and paper-trading engineering validation. **Nothing herein constitutes financial or investment advice.** Historical backtests and paper-trading results do not guarantee future live trading performance. Users assume full responsibility for any real-capital trading decisions.
