# Quant Toy — SFT Fine-Tuning Dataset & Out-of-Sample Predictions (Dataset Card)

[简体中文](README.md) | [English](README_EN.md)

This directory contains the complete **SFT instruction-tuning dataset** (`22,682` samples total) used to fine-tune `Qwen/Qwen3-4B-Instruct-2507` for **Quant Toy**, together with **Stage 6 out-of-sample sequential test predictions** (`15,000` rows). All files are gzip-compressed (~**4.9 MB** total) and ready to use directly upon cloning.

> Due to commercial market-data redistribution restrictions on Alpaca SIP feeds, raw 15m/1d Parquet bars are not redistributed directly. However, all data-fetching, event-calendar, feature-engineering, and dataset-export scripts are fully open-sourced in [Data Pipeline & Reproduction Guide](../docs/en/DATA_PIPELINE.md).

---

## 1. File Manifest

| File | Samples | Date Range (ET) | Compressed | Uncompressed | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `sft/train_messages.jsonl.gz` | `17,882` | `2023-12-18` → `2025-12-15` | `3.67 MB` | `38.90 MB` | LoRA SFT training split (Completion-Only Loss) |
| `sft/val_messages.jsonl.gz` | `2,400` | `2025-12-19` → `2026-06-09` | `0.50 MB` | `5.22 MB` | Validation loss monitoring & best checkpoint selection |
| `sft/test_messages.jsonl.gz` | `2,400` | `2026-06-15` → `2026-12-09` | `0.50 MB` | `5.22 MB` | Out-of-sample JSON compliance & classification evaluation |
| `sft/test_predictions.jsonl.gz` | `15,000` | Starting `2026-06-15` (consecutive) | `0.20 MB` | `5.71 MB` | Full fine-tuned LLM outputs over unsampled sequential test stream |
| `sft/dataset_report.json` | — | — | `12 KB` | `12 KB` | Automated QA metrics and bucket sampling report |

---

## 2. Anti-Leakage Splits & Stratified Sampling

- **Strict Chronological Split + 3-Day Embargo Gaps**: `Train` (~24 months) → `3d Embargo` → `Val` (~6 months) → `3d Embargo` → `Test` (~6 months), strictly preventing look-ahead bias and future information leakage.
- **Universe Coverage**: All `15` liquid US large-cap equities (`AAPL, MSFT, NVDA, AMZN, META, GOOGL, AMD, AVGO, MU, TSLA, JPM, COST, WMT, LLY, XOM`); `SPY` and `QQQ` serve strictly as dual-benchmark feature inputs.
- **Minimum Temporal Spacing**: Consecutive SFT samples for the same ticker are separated by at least `min_gap = 4` fifteen-minute bars (1 hour) to reduce autocorrelation and overfitting.
- **Calibration-Guided Cleaning (Filtering Low-Prior Lucky Noise)**:
  - **`BUY` (~25%)**: Requires both a **high Train-only tree prior (`Grade A / B`)** and **realized `+2.0 ATR` take-profit net of 5 bps round-trip slippage**; `27,839` low-prior lucky rebounds (`is_lucky_noise`) are discarded.
  - **`SKIP` (~75%)**: Stratified across four canonical loss/risk buckets to strengthen drawdown control and risk filtering:

| Bucket | Description | Train | Val | Test |
| :--- | :--- | :---: | :---: | :---: |
| `buy_grade_A` | High-prior Grade A setups that hit realized TP | `1,908` | `278` | `312` |
| `buy_grade_B` | Grade B setups that hit realized TP | `2,474` | `322` | `288` |
| `hard_negative` | Strong-looking setups that hit `-1.0 ATR` SL (bull traps) | `6,075` | `810` | `810` |
| `event_risk` | 4.5h holding window overlaps earnings (AMC/BMO) or FOMC/CPI/NFP | `2,561` | `360` | `360` |
| `regime_or_vol_guard` | Bearish market regime or insufficient volatility (`ATR% < 0.12%`) | `2,025` | `270` | `270` |
| `chop_or_timeout` | Directionless/timeout Grade C regimes lacking statistical edge | `2,839` | `360` | `360` |
| **Total** | **Avg ~`532 tokens/sample` (`100%` schema-validated)** | **`17,882`** | **`2,400`** | **`2,400`** |

---

## 3. Data Format & Sample Excerpt

Each line is a standard OpenAI ChatML JSON object `{"messages": [system, user, assistant]}`:
- `system`: Fixed intraday role definition, Triple Barrier constraints, and strict JSON key-ordering contract.
- `user`: Structured 5-section market snapshot (`Meta`, `Higher Timeframe & Dual-Benchmark CAPM`, `Key Anchors & 15m Technicals`, `Recent 10 Bars` microstructure sequence, `Macro & Event Risk`).
- `assistant`: Causal autoregressive JSON with exact key order `("analysis", "setup_grade", "action")` (objective tape evidence first, followed by grade and action).

### Sample Excerpt (from `train_messages.jsonl.gz`)

**User Prompt:**
```text
### Meta
symbol: GOOGL | sector_bench: QQQ | bar_close: 13:00 ET | session: RTH | bar_of_day: 36/64

### Higher Timeframe & Dual-Benchmark CAPM
1d_ema20_dist: +3.11% | 1d_ema50_dist: +3.53% | 1d_trend: bullish
1h_ema20_dist: +0.36% | 1h_rsi14: 57.9 | 1h_trend: bullish
beta_spy: 0.51 | alpha_spy_4h: +0.11% | alpha_qqq_4h: +0.47% | alpha_qqq_2h: +0.09%

### Key Anchors & 15m Technicals
vwap_dist: -0.01% | pmh_dist: -0.32% | pml_dist: +0.87% | pdh_dist: -1.27% | pdl_dist: +1.32% | gap_vs_pdc: +1.12%
ema9_dist: +0.01% | ema20_dist: +0.04% | rsi14: 52.8 | macd_hist: -0.040% (rising) | bb_pos: 0.49
atr14_pct: 0.37% (min_ok: yes) | tod_rvol: 1.22x | rolling_sharpe: +0.04 | vol_regime: normal

### Recent 10 Bars (ret%, tod_rvol, body, lower_wick, upper_wick)
[+0.36%,1.4x,b0.68,lw0.21,uw0.11] [-0.32%,1.0x,b0.67,lw0.26,uw0.07] ... [+0.10%,1.2x,b0.75,lw0.25,uw0.00]

### Macro & Event Risk
market_regime: bullish (SPY:bullish, QQQ:bullish) | event_risk: low (none)
```

**Assistant Target JSON:**
```json
{"analysis": "1d:bullish/1h:bullish; upper-wick rejection (0.64), below VWAP (-0.01%) — insufficient statistical edge, grade C.", "setup_grade": "C", "action": "SKIP"}
```

---

## 4. Quick Extraction & Loading

### Extract to `data/processed/` (for training Notebook or evaluation scripts)

```python
import gzip, shutil
from pathlib import Path

dst_dir = Path("data/processed")
dst_dir.mkdir(parents=True, exist_ok=True)

for gz_path in Path("datasets/sft").glob("*.jsonl.gz"):
    out_path = dst_dir / gz_path.name[:-3]
    with gzip.open(gz_path, "rb") as fin, open(out_path, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    print(f"Extracted -> {out_path}")
```

### Load Directly via Hugging Face `datasets` (no manual extraction required)

```python
from datasets import load_dataset

ds = load_dataset(
    "json",
    data_files={
        "train": "datasets/sft/train_messages.jsonl.gz",
        "validation": "datasets/sft/val_messages.jsonl.gz",
        "test": "datasets/sft/test_messages.jsonl.gz",
    },
)
print(ds)
```
