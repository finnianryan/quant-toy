# US Equity 15-Minute Intraday Quant System: Accessible Overview

[简体中文](../TECHNICAL_OVERVIEW.md) | [English](TECHNICAL_OVERVIEW.md)

This project is an automated quantitative decision and paper-trading system built for **US equity 15-minute intraday trading**. It operates strictly **Long-Only**, tracks 15 highly liquid US large-cap leaders (such as `NVDA`, `AAPL`, `MSFT`, `TSLA`, and `AMD`), and uses `SPY` and `QQQ` as market and sector benchmarks without trading the indices directly.

The core idea is straightforward: **avoid overnight gap bets, and do not delegate position sizing or risk control to a small LLM.** Instead, the system separates opportunity selection, position sizing, event-risk filtering, and execution risk management into dedicated modules that play to each component's strengths.

---

## 1. How Does the System Make Decisions?

Every trade binds explicit exit rules at entry under the Triple Barrier method: **take profit at `+2.0 ATR`, stop loss at `-1.0 ATR`, and hold for at most 4.5 hours (18 fifteen-minute bars)**. If a position remains open near the Regular Trading Hours (RTH) close (default `15:45 ET`, automatically shifted to 15 minutes before close on exchange half-days), the system triggers an end-of-day flatten to avoid overnight gap risk.

Offline out-of-sample experiments highlighted the complementary nature of two model families:
- **A standalone small-parameter LLM** lacks precision on continuous numerical boundaries and emits too many noisy signals;
- **A standalone tabular tree model** excels at screening positive-expectancy opportunities from structured features, yet offers limited sizing flexibility when short-term price action looks extended or prone to bull traps.

Consequently, the system combines **Tabular Tree Selection + Locally Fine-Tuned LLM Position Sizing + External Event Intelligence**:
1. A calibrated tree model selects only top-expectancy **Grade A** candidates;
2. The locally fine-tuned `Qwen3-4B` model reviews the structured market snapshot and chooses between **standard sizing (`5%` equity)** and **conservative sizing (`3%` equity)**;
3. If the external event-intelligence layer detects a high-impact adverse catalyst, it can **halve position size (`0.5x`)** or **veto new entries outright (`BLOCK_BUY`)**.

In out-of-sample sequential backtesting (first `15,000` consecutive Test bars), compared with the pure tree baseline, this collaboration traded a small portion of absolute return (`+1.61% → +1.40%`) to **reduce maximum drawdown by 35%** (`-0.20% → -0.13%`), while materially improving risk-adjusted performance (annualized Sharpe ratio).

---

## 2. What Data Does the Local Model Use & How Is It Processed?

### Data Sources
- **3 Years of Historical US Equity Bars**: `15m` and `1d` Alpaca SIP market data covering pre-market, regular, and after-hours sessions across 15 stocks and 2 benchmarks (~750k fifteen-minute bars).
- **Historical Event Calendars**: 193 actual earnings announcements across the 15 stocks (distinguishing before-market-open BMO vs. after-market-close AMC) and 99 major US macroeconomic releases (FOMC, CPI, and NFP).

### Data Cleaning Principles (Preventing Leakage & Filtering Noise)
Two classic pitfalls in financial ML are **look-ahead bias** (accidentally feeding future prices into current features) and **fitting lucky rebounds** (training on low-expectancy entries that happened to bounce by chance). The pipeline addresses both:

1. **Strict Temporal Alignment**: Half-days are excluded from historical training; daily (`1d`) and hourly (`1h`) features align strictly to already-closed bars; Train, Validation, and Test splits are strictly chronological with 3-trading-day Embargo gaps between splits.
2. **Structured Market Features**: Each bar is translated into multi-timeframe trends, dual-benchmark CAPM relative strength (alpha vs. `SPY`/`QQQ`), distance to intraday VWAP and pre-market/prior-day highs and lows, time-of-day relative volume (ToD RVOL), volatility relative to friction costs, and trailing 10-bar candle microstructure (body and wick ratios).
3. **Friction-Adjusted Triple Barrier Labeling**: Every label deducts `5 bps` round-trip slippage and tracks whether the next 4.5 hours hit `+2.0 ATR` TP first, `-1.0 ATR` SL first, or expire at timeout.
4. **Calibration-Guided Sampling**:
   - **Positive Samples (~25%, `BUY`)**: Must have both high tree-model prior quality (`Grade A/B`) and realized TP; low-prior lucky rebounds (`is_lucky_noise`) are discarded.
   - **Negative Samples (~75%, `SKIP`)**: Stratified across four high-value risk scenarios—bull-trap false breakouts (`hard_negative`), earnings/macro event windows (`event_risk`), bearish or low-volatility regimes (`regime_or_vol_guard`), and directionless chop (`chop_or_timeout`).

This produces `17,882` training samples, `2,400` validation samples, and `2,400` test samples, alongside `57,471` unsampled, unshuffled consecutive Test bars for realistic sequential backtesting.

---

## 3. How Is the Local Model Fine-Tuned?

- **Base Model**: `Qwen3-4B-Instruct-2507` (4B parameters). Compact, fast on CPU when quantized, non-thinking instruct architecture (no verbose reasoning token overhead), numerically attentive, and reliable at following strict JSON schemas.
- **Parameter-Efficient Fine-Tuning (LoRA)**: Tunes less than `1%` (`0.8145%`) of weights across Attention and MLP projections, preserving general reasoning while instilling 15-minute intraday discipline.
- **Completion-Only Loss**: Masks system and user prompts with `-100` so cross-entropy loss is computed exclusively on the assistant's JSON output (`analysis` + `setup_grade` + `action`).
- **Convergence & Schema Compliance**: Training and validation loss converge smoothly without obvious signs of overfitting; across `2,400` out-of-sample test prompts, both **JSON validity and exact key-order compliance reach `100%`**.

---

## 4. How Is the Model Deployed?

After LoRA merge and `Q4_K_M` quantization (~`2.4 GB` GGUF), the model runs on a **cloud VM scheduled to follow US market hours**:
- **Scheduled Power Management**: Anchored to `America/New_York`, powering on before pre-market Monday–Friday and shutting down after the close and on weekends to minimize compute costs.
- **Local Offline Inference**: `llama-server` launches automatically on localhost, providing stable inference with zero per-call LLM API fees.
- **Data Flywheel**: Alongside paper trading, a background collector logs market snapshots, LLM outputs, and realized 4.5-hour Triple Barrier outcomes every 15 minutes to support future iterations.

---

## 5. How Do the Two LLM Roles Collaborate?

Two LLM roles have strictly separated scopes: **the external event-intelligence LLM monitors sudden adverse news**, while **the local fine-tuned `Qwen3-4B` evaluates technical structure and modulates position size**.

### ① External Event Intelligence Guard (Pre-Market Risk Feed)
Runs 3 times ahead of each US trading session (Monday early run looks back 72 hours over the weekend), filtering out lagged price commentary to capture only **4 categories of substantive hard events**:
1. **Macro & Geopolitical Shocks**: Sudden tariff escalations, military conflicts, unscheduled hawkish Fed remarks, or major surprises in CPI/NFP releases.
2. **Sector-Level Structural Shocks**: AI chip export controls, hyperscaler CapEx cuts, supply-chain disruptions, or surprise OPEC+ decisions.
3. **Single-Stock Adverse Catalysts**: Guidance cuts, FDA rejections, regulatory probes, abrupt executive departures, equity dilution, or major safety incidents.
4. **Calendar Blind-Spot Patches**: Rescheduled earnings, major product keynotes, or congressional hearings.

**Output**: A structured risk manifest with a mandatory 6-hour TTL:
- **`NORMAL`**: No intervention;
- **`ELEVATED / HALVE_SIZE`**: Halves position size (`0.5x`) for affected sectors or tickers;
- **`HIGH / BLOCK_BUY`**: Vetoes new long entries for affected tickers (or market-wide).

### ② Local Fine-Tuned LLM (`Qwen3-4B`, Every 15 Minutes)
After each 15-minute bar closes, the model evaluates 5 groups of structured inputs:
1. Current session (`PRE` vs. `RTH`) and intraday bar index;
2. Daily and hourly trend alignment plus relative strength against `SPY`/`QQQ`;
3. Distance to VWAP, pre-market/prior-day anchors, time-of-day volume, and ATR%;
4. Trailing 10-bar candle microstructure (body ratio, lower-wick support, upper-wick rejection);
5. Overall market regime and any active earnings, macro, or external-intel risk flags.

**Position Modulation**:
- Outputs **`SKIP`** whenever high event risk, bearish regime, insufficient volatility, or clear exhaustion/trap patterns appear;
- Outputs **`BUY`** with grade and concise reasoning only when trend, anchors, volume, and microstructure align;
- Combined with Tree(A): `BUY` yields **`5%` base equity**, while `SKIP` (or local server unavailability) degrades automatically to **`3%` conservative equity**.

### ③ Deterministic Hard Risk Guardrails (Python Code)
Before any order is submitted, deterministic Python logic enforces hard limits that no LLM output can override: `15%` max per symbol, `80%` max total exposure, `-3%` daily loss circuit breaker, and `15 bps` live bid-ask spread cap.

---

## 6. External API Integration

Both market data and paper-trading execution integrate with the **Alpaca API**:
- **Market Data API (`SIP` Feed)**: Fetches 3-year historical bars, live 15-minute and daily updates, and real-time bid/ask quotes for spread protection.
- **Trading API (Paper Trading)**: Queries account equity, positions, and open orders; submits native Bracket Orders with TP/SL legs; manages timeout/EOD liquidations; and retrieves execution fills.
