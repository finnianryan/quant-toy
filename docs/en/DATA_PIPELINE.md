# Quant Toy — Data Pipeline & End-to-End Reproduction Guide

[简体中文](../DATA_PIPELINE.md) | [English](DATA_PIPELINE.md)

This document details the project's **data sources, anti-leakage engineering rules, 42-dimensional feature set, Triple Barrier labeling, SFT dataset curation**, and the role and execution order of every pipeline script.

---

## 1. Pipeline Script Overview

| Stage | Script / File | Core Responsibility | Key Artifacts |
| :---: | :--- | :--- | :--- |
| **Stage 0** | [scripts/test_alpaca.py](../../scripts/test_alpaca.py) | Verify `.env`, Alpaca API connectivity, account equity, and permissions | Terminal status report |
| **Stage 1** | [scripts/fetch_history.py](../../scripts/fetch_history.py) | Fetch 3 years of `15m` + `1d` Alpaca SIP bars for 17 tickers (2 benchmarks + 15 stocks) | `data/raw/{SYM}_15m.parquet`<br>`data/raw/{SYM}_1d.parquet` |
| **Stage 2** | [scripts/build_events.py](../../scripts/build_events.py) | Build historical earnings (exact `AMC/BMO` timing) and `FOMC/CPI/NFP` macro calendars | `data/events/earnings_calendar.parquet`<br>`data/events/macro_calendar.parquet` |
| **Stage 3** | [scripts/build_features.py](../../scripts/build_features.py) | Standard 15m grid alignment, multi-timeframe features, event-risk mapping, 5 bps Triple Barrier labeling | `data/features/all_bars_labeled.parquet` |
| **Stage 4** | [scripts/calibrate_signals.py](../../scripts/calibrate_signals.py) | Train-only 5-fold Purged OOF 3-class calibration, grade thresholds, and tree sequential backtest | `data/features/all_bars_calibrated.parquet`<br>`data/calibration/grade_kelly_map.json`<br>`data/calibration/calibration_report.json` |
| **Stage 4b** | [scripts/build_dataset.py](../../scripts/build_dataset.py) | Calibration-guided cleaning to export 25%/75% SFT JSONL splits and unsampled sequential streams | `data/processed/{train,val,test}_messages.jsonl`<br>`data/processed/{val,test}_stream.*` |
| **Stage 5** | [notebooks/colab_sft_and_infer.ipynb](../../notebooks/colab_sft_and_infer.ipynb) | Colab GPU LoRA SFT on `Qwen3-4B-Instruct-2507`, weight merge, and vLLM batch inference | `best_lora/`, `test_predictions.jsonl` |
| **Stage 6** | [scripts/eval_llm_backtest.py](../../scripts/eval_llm_backtest.py) | Apples-to-apples non-overlapping sequential backtest comparing LLM vs. Tree Baseline | `data/calibration/llm_eval_report.json` |
| **Stage 7a** | [scripts/collect_live_data.py](../../scripts/collect_live_data.py) | Live 15m market/spread/intel/LLM collection with automatic 18-bar Triple Barrier backfilling | `data/live_collection/*_{signals,labeled}.jsonl` |
| **Stage 7b** | [scripts/export_tree_calibrator.py](../../scripts/export_tree_calibrator.py) | Export lightweight `tree_calibrator.joblib` and verify exact parity on Test split | `data/calibration/tree_calibrator.joblib` |
| **Stage 7c** | [scripts/paper_trader.py](../../scripts/paper_trader.py) | Alpaca Paper Trading automated execution and hard risk-management daemon | `data/live_collection/*_trades.jsonl` |
| **Backup** | [scripts/sync_live_to_drive.py](../../scripts/sync_live_to_drive.py) | Fetch Alpaca paper fills `*_fills.jsonl` and perform SHA-256 incremental backup to Google Drive | `data/live_collection/*_fills.jsonl` |

---

## 2. Five Anti-Leakage Engineering Rules for Financial Time Series

The primary failure mode in quantitative modeling is look-ahead bias and data leakage. The pipeline enforces five strict code-level constraints:

1. **Half-Day Filtering**:
   - In `build_features.py`, shortened trading days (e.g., day after Thanksgiving, Christmas Eve) are filtered out by checking `SPY` RTH bar count (`>= 20`) and `13:00–16:00 ET` volume share (`>= 5%`), preventing Triple Barrier holding windows from distorting across day boundaries.
   - Live intraday calls pass `include_today=True` so the still-forming current trading day is never erroneously excluded.
2. **Strict `bar_close_time` Multi-Timeframe Alignment**:
   - Daily features (`1d EMA20/50`, `PDH/PDL/PDC`, `20d Beta`) strictly use the **prior completed trading day (T-1)**, never referencing the current day's close;
   - Hourly (`1h`) bars are aggregated on a `09:30 ET` offset and aligned via `merge_asof(..., direction="backward")` strictly to the **last fully closed 1h bar** (`h1_bar_close_time <= m15_bar_close_time`).
3. **Intraday-Only Forward Fill (No Overnight Carry)**:
   - Each valid trading day uses a canonical `64`-slot `15m` grid (`04:00–19:45 ET`). Thin pre/post-market gaps are forward-filled strictly within the same trading day via `groupby("date_et").ffill()` with volume forced to `0`, never carrying yesterday's close into synthetic pre-market bars.
4. **Strict Chronological Split + 3-Day Embargo Gaps**:
   - All `344,022` entry-window rows are split chronologically into: `Train` (`67%`, ~24 months, `229,555` rows) → `3d Embargo` → `Val` (`16%`, ~6 months, `54,214` rows) → `3d Embargo` → `Test` (`17%`, ~6 months, `57,471` rows) *(the remaining `2,782` rows fall inside the two 3-day Embargo gaps and are excluded from training and evaluation)*.
5. **Train-Only 5-Fold Purged OOF Calibration**:
   - Tree parameters, `StandardScaler`, `IsotonicRegression` calibrators, and Grade `A/B/C/NONE` thresholds are **fit strictly on the `Train` split**. Each cross-validation fold purges `embargo_days = 3` days on both sides of the validation block to prevent serial momentum leakage.

---

## 3. 42-Dimensional Feature Engineering (`build_features.py`)

Features fed into the Tree Calibrator and formatted into LLM prompts span 6 dimensions:

1. **Higher-Timeframe Trend**:
   - `1d`: `d1_ema20_dist`, `d1_ema50_dist`, `d1_trend` (`bullish / neutral / bearish`)
   - `1h`: `h1_ema20_dist`, `h1_rsi14`, `h1_trend`
2. **Dual-Benchmark CAPM Relative Strength**:
   - Rolling 20-day `beta_spy_20d`, `beta_qqq_20d`;
   - 4-hour (16-bar) and 2-hour (8-bar) excess returns relative to market and sector benchmarks: `alpha_spy_16bar`, `alpha_qqq_16bar`, `sector_alpha_16bar`, `sector_alpha_8bar`.
3. **Key Intraday Price Anchors**:
   - Rolling intraday `vwap_dist`;
   - Dynamically updated pre-market high/low distances `pm_high_dist`, `pm_low_dist` (causal, no look-ahead);
   - Prior-day high/low and overnight gap: `pd_high_dist`, `pd_low_dist`, `ret_from_pd_close`.
4. **15m Technicals, Time-of-Day Relative Volume & Volatility**:
   - Momentum & mean-reversion: `ema9_dist`, `ema20_dist`, `rsi14`, `macd_hist_pct`, `macd_rising`, `bb_pos`;
   - **Time-of-Day RVOL (`tod_rvol_20` / `tod_rvol_3bar_mean`)**: Compares current volume against the trailing 20-day median/mean at the **exact same 15-minute slot**, effectively removing the U-shaped intraday volume seasonality of US equities;
   - Volatility & intraday risk-return: `atr14_pct` (RTH-calibrated to avoid pre-market noise), `atr_pct_rank`, `vol_regime`, `rolling_sharpe_20` (intraday-only, excluding overnight gaps), `bar_of_day`, `is_rth`.
5. **Candle Microstructure & Trailing 10-Bar Sequence**:
   - Single-bar features: `bar_ret_pct`, `body_ratio`, `upper_wick_ratio`, `lower_wick_ratio`, `close_pos`, `lower_wick_3bar_max`, `upper_wick_3bar_max`;
   - Compact LLM-readable sequence `recent_10_bars` formatted as `[+0.36%,1.4x,b0.68,lw0.21,uw0.11]` to surface upper-wick rejection and lower-wick absorption.
6. **Market Regime & Real Event Calendars (`build_events.py`)**:
   - `spy_regime`, `qqq_regime`, `market_regime`;
   - `event_risk` (`low / high`) and `event_detail`: integrates 3 years of **193 historical earnings announcements** (BMO/AMC) and **99 macro releases** (37 NFP + 37 CPI + 25 FOMC). Any bar whose 4.5-hour forward holding window overlaps a high-risk event is tagged `event_risk = "high"`.

---

## 4. Friction-Adjusted Triple Barrier Labeling

For every sample within the entry window (`08:00–15:30 ET`):
- Entry price `entry = close`, take-profit barrier `tp = entry + 2.0 * ATR14`, stop-loss barrier `sl = entry - 1.0 * ATR14`;
- Scans highs/lows across the next `18` fifteen-minute bars (`4.5 hours`, capped at `20:00 ET` same day):
  - If both TP and SL are touched within the same bar, **conservatively labels as SL (`-1`)**;
  - TP hit first → `+1`; SL hit first → `-1`; neither hit within 18 bars → timeout `0` closed at bar 18's close;
- **5 bps Round-Trip Slippage**: All returns compute `net_ret = gross_ret - 0.0005`, with `passes_min_atr = (atr14_pct >= 0.12%)`.

---

## 5. SFT Dataset Curation (`build_dataset.py`)

To prevent the LLM from over-trading or mistaking random rebounds for valid setups, the pipeline applies **calibration-guided cleaning + stratified hard-negative sampling**:
- **Discard Lucky Noise (`is_lucky_noise`)**: `27,839` samples with poor tree priors that hit TP by chance are dropped rather than used as positive examples.
- **Positive Samples `BUY` (~25%)**: Retains only high-prior (`Grade A/B`) setups that genuinely hit TP (`label == +1`).
- **Negative Samples `SKIP` (~75%)**: Stratified across 4 high-value risk buckets:
  1. `hard_negative` (~45% of SKIP): Strong-looking setups that subsequently hit SL (bull-trap false breakouts);
  2. `event_risk` (~19%): Earnings or FOMC/CPI/NFP windows;
  3. `regime_or_vol_guard` (~15%): Bearish regime or low-volatility narrow-range bars;
  4. `chop_or_timeout` (~21%): Grade C directionless/timeout regimes lacking statistical edge.
- **De-correlation**: Any two SFT samples for the same ticker are separated by at least `min_gap = 4` bars (1 hour).
- **Unsampled Sequential Evaluation Streams**: `val_stream` (`54,214` rows) and `test_stream` (`57,471` rows) are exported **without sampling or shuffling** so Stage 6 evaluation mirrors continuous live trading.

---

## 6. LoRA Fine-Tuning & GGUF Quantization Reproduction

1. **Cloud Fine-Tuning & Inference**: Open [notebooks/colab_sft_and_infer.ipynb](../../notebooks/colab_sft_and_infer.ipynb) (Colab A100 or L4 GPU recommended), provide `train_messages.jsonl` / `val_messages.jsonl` / `test_messages.jsonl` (extractable directly from [datasets/sft/](../../datasets/sft/)), and run Cells 1–9 to produce `best_lora/`, `/content/merged_model`, and `test_predictions.jsonl`.
2. **Export CPU-Ready `Q4_K_M` GGUF**: Convert `/content/merged_model` via `llama.cpp`:
   ```bash
   git clone https://github.com/ggml-org/llama.cpp.git
   cd llama.cpp
   cmake -B build -DGGML_NATIVE=ON && cmake --build build --config Release -j

   # 1. Hugging Face Safetensors -> F16 GGUF
   python convert_hf_to_gguf.py /content/merged_model --outfile qwen3-4b-quant-f16.gguf --outtype f16

   # 2. F16 -> Q4_K_M (~2.4 GB)
   ./build/bin/llama-quantize qwen3-4b-quant-f16.gguf qwen3-4b-quant-q4_k_m.gguf Q4_K_M
   ```
3. **Local Apples-to-Apples Backtest**: Place `test_predictions.jsonl` under `data/processed/` and run:
   ```bash
   python scripts/eval_llm_backtest.py
   ```
