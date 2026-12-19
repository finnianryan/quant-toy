# Quant Toy — System Architecture & Implementation Principles

[简体中文](../ARCHITECTURE.md) | [English](ARCHITECTURE.md)

This document presents the full implementation principles of **Quant Toy**, spanning strategy design philosophy, mathematical modeling, dual-model synergy, external event risk control, and deterministic execution.

---

## 1. Core Design Philosophy: Why Not Pure LLM Decision-Making?

Offline experiments conducted across Stages 4–6 established three key empirical findings:
- **Limitations of a standalone small-parameter LLM (4B)**: Small LLMs struggle with precise continuous numerical boundaries and generate excessive false positives across unsampled sequential bar streams (`Qwen3-4B` standalone `A-only` returned `-0.70%` with an annualized Sharpe ratio of `-1.982` on the first `15,000` consecutive Test bars).
- **Strengths and blind spots of tabular tree models (LightGBM + Logistic)**: Tree ensembles excel at estimating 3-class conditional probabilities over 42 structured features and surfacing positive-expectancy candidates (`Tree Baseline A` returned `+1.61%` with an annualized Sharpe ratio of `+5.393`), yet lack flexible position-sizing elasticity against trailing 10-bar candle microstructure and local bull traps.
- **Synergistic gain from dual-model collaboration**: Using **Tree(A) as the primary signal backbone** and the **fine-tuned `Qwen3-4B` as a dynamic position-sizing modulator (`BUY → 5%` / `SKIP → 3%`)** trades a modest portion of absolute return (`+1.61% → +1.40%`) to **reduce maximum drawdown by 35%** (`-0.20% → -0.13%`), lifting the annualized Sharpe ratio to **`+6.202`** and Profit Factor to **`1.150`** *(Note: annualized figures are extrapolated from the short-horizon first 15,000 consecutive Test bars and serve strictly for apples-to-apples comparison).*

Accordingly, the system enforces **clear capability boundaries and layered responsibilities**:
1. **Tabular Tree Model**: Identifies statistical entry opportunities (calibrated conditional probability estimation);
2. **Fine-Tuned Local LLM**: Evaluates multi-timeframe tape microstructure to modulate position size conservatively;
3. **External Event Intelligence Layer**: Monitors scheduled pre-market high-impact news for event-risk vetoes or sizing cuts;
4. **Deterministic Python Engine**: Computes exact share quantities, places native Bracket Orders, and enforces hard risk circuit breakers (capital allocation and risk limits are never delegated to probabilistic LLM outputs).

---

## 2. Universe, Benchmark Separation & Trading Sessions

All core parameters are centrally defined in [config.py](../../config.py):

- **Global Benchmarks (used strictly for features & dual-benchmark CAPM; never traded)**: `SPY`, `QQQ`
- **Tradable Universe (15 liquid US large-cap leaders)**:
  - Tech & Semiconductors (`QQQ`-tilted sector benchmark): `AAPL`, `MSFT`, `NVDA`, `AMZN`, `META`, `GOOGL`, `AMD`, `AVGO`, `MU`, `TSLA`, `COST`
  - Financials, Consumer, Healthcare & Energy (`SPY`-tilted sector benchmark): `JPM`, `WMT`, `LLY`, `XOM`
- **Trading Sessions (strictly anchored to `America/New_York` via `zoneinfo`, DST-aware)**:
  - Market data retention: `04:00–20:00 ET` (16 hours / 64 `15m` bars per day)
  - Regular Trading Hours (RTH): `09:30–16:00 ET` (native Bracket Orders open during RTH by default; optional `--allow-premarket` extends to `08:00 ET`)
  - Live paper-trading new-entry window: RTH `09:30–15:15 ET` (`15:15 ET` entry cutoff; half-days dynamically shifted to `45` minutes before official market close; offline research features span `08:00–15:30 ET`)
  - End-of-day (EOD) flatten cutoff: Default RTH close-out at `15:45 ET` via market order (half-days such as `2026-12-24` automatically shift to `12:45 ET`, with `EXTENDED_LIMIT` retained as an after-hours residual safeguard), **designed to avoid overnight gap exposure**.

---

## 3. Four-Layer Collaborative Decision Pipeline

### Layer 1: Tree Calibrator (Primary Signal Backbone)

Source: [scripts/calibrate_signals.py](../../scripts/calibrate_signals.py), [scripts/export_tree_calibrator.py](../../scripts/export_tree_calibrator.py)

1. **Three-Class Probability Modeling**: Directly predicts the three Triple Barrier outcomes:
   - `Class 0`: Stop-Loss hit `SL (-1.0 ATR)`
   - `Class 1`: Timeout exit `TO (18 bars)`
   - `Class 2`: Take-Profit hit `TP (+2.0 ATR)`
   - Modeling three classes instead of binary TP/non-TP decouples **directional edge** from **raw volatility**, preventing high-volatility pre-market bars from producing spurious high-probability scores.
2. **Ensemble Blending + Isotonic Calibration**:
   - Fits a **5-fold chronological Purged OOF (with 3-day Embargo)** strictly on the `Train` split;
   - Blends `70% LightGBM` (`max_depth=5, num_leaves=31, min_child_samples=150, reg_alpha=3.0, reg_lambda=8.0`) with `30% LogisticRegression` (standardized features), followed by `IsotonicRegression` probability calibration to output $(P_{\text{SL}}, P_{\text{TO}}, P_{\text{TP}})$.
   - Model selection: `blend_70_30` outperforms standalone LightGBM and standalone Logistic on `Val` LogLoss (`0.91641`) and TP AUC (`0.5926`), achieving `0.6106` TP AUC on `Test`.
3. **Conditional Directional Win Probability & Friction-Adjusted Expected R-Multiple**:
   - Conditional directional win probability (for a `2:1` payoff ratio, theoretical breakeven is $1/3 \approx 33.3\%$):
     $$p_{\text{hat}} = \frac{P_{\text{TP}}}{P_{\text{TP}} + P_{\text{SL}}}$$
   - Expected R-Multiple net of 5 bps round-trip slippage:
     $$E[R] = 2.0 \cdot P_{\text{TP}} - 1.0 \cdot P_{\text{SL}} + \bar{r}_{\text{TO}} \cdot P_{\text{TO}} - \frac{\text{slippage\_pct}}{\text{ATR\%}}$$
4. **Hard Pre-Filters & Grade Thresholds**:
   - Samples with `event_risk == "high"`, `ATR% < 0.12%`, or `market_regime == "bearish"` (unless `--allow-bearish` is explicitly enabled) are immediately assigned `NONE`.
   - Remaining candidates are graded `A / B / C / NONE` using `Train OOF`-calibrated thresholds (`expected_r_A = -0.08094`; the live execution layer **only trades Grade A**, ranked by descending `expected_r`).
5. **Top 10 Features by Importance (LightGBM Split Count)**:
   - `beta_spy_20d` (1121) > `d1_ema50_dist` (1108) > `beta_qqq_20d` (1097) > `atr14_pct` (1089) > `atr_pct_rank` (1080) > `d1_ema20_dist` (1062) > `bar_of_day` (974) > `pd_low_dist` (905) > `pd_high_dist` (724) > `pm_high_dist` (695).

---

### Layer 2: Locally Fine-Tuned LLM (`Qwen3-4B-Instruct-2507` LoRA) Dynamic Position Sizing

Source: [notebooks/colab_sft_and_infer.ipynb](../../notebooks/colab_sft_and_infer.ipynb), [scripts/collect_live_data.py](../../scripts/collect_live_data.py)

1. **Base Model**: `Qwen/Qwen3-4B-Instruct-2507` (native non-thinking instruct variant with no `<think>` latency overhead, strong numerical adherence, and strict compliance with compact JSON contracts).
2. **Causal Autoregressive JSON Contract** (strict key ordering):
   ```json
   {
     "analysis": "Concise objective reasoning grounded in multi-timeframe trend, alpha, key anchors, volume, and candle microstructure",
     "setup_grade": "A | B | C | NONE",
     "action": "BUY | SKIP"
   }
   ```
   Placing `analysis` ahead of `setup_grade` and `action` leverages autoregressive generation to guide the model to summarize factual market evidence before committing to a grade and action.
3. **Completion-Only Loss Fine-Tuning**:
   - LoRA (`r=16, alpha=32, dropout=0.05` across all Attention + MLP projections; `0.8145%` trainable parameters);
   - System and User prompts are masked with `-100`, computing cross-entropy loss **strictly over the Assistant JSON completion**, avoiding wasted model capacity on memorizing static input templates.
4. **Live Sizing Modulation & Graceful Degradation**:
   - Invoked locally via `llama-server` (`127.0.0.1:8080`, `Q4_K_M GGUF` ~`2.4 GB`, zero external API cost) exclusively for `Grade A` candidates surfaced by the Tree Calibrator;
   - `LLM = BUY` → **`5.0%`** base account equity;
   - `LLM = SKIP` or inference timeout / malformed JSON → automatically degrades to **`3.0%`** conservative equity sizing so local inference issues never block the trading loop.

---

### Layer 3: External Event Intelligence Guard (Plan A)

Source: [docs/en/intel_schedule_prompt.md](intel_schedule_prompt.md), [scripts/collect_live_data.py](../../scripts/collect_live_data.py)

Price bars and static earnings calendars cannot capture sudden tariffs, geopolitical conflicts, FDA rejections, export controls, or abrupt executive departures. An asynchronous external risk-intelligence layer complements the local pipeline:
- **Scheduled Scans**: Runs 3 times prior to/ahead of RTH on every US trading day (`03:35`, `07:45`, `09:10 ET`; Monday early run uses a 72-hour lookback to cover weekend developments);
- **High Signal-to-Noise Scope**: Strictly restricted to 4 categories of substantive hard events (macro/geopolitical shocks, sector-level structural shocks, single-stock adverse catalysts, and calendar blind-spot patches), excluding lagged price recaps and subjective market commentary;
- **TTL & Override Enforcement**: Every JSON payload carries a mandatory 6-hour `expires_at_utc` TTL (automatically reverting to `NORMAL` upon expiry to prevent stale alerts from lingering):
  - `NORMAL / NONE`: Position multiplier `1.0x`;
  - `ELEVATED / HALVE_SIZE`: Position multiplier **`0.5x`** (e.g., `3.0% × 0.5 = 1.5%`);
  - `HIGH / BLOCK_BUY` (global `BLOCK_ALL_BUY`): Overrides symbol `event_risk = "high"`, **enforcing a hard veto against new long entries**.

---

### Layer 4: Deterministic Python Risk & Execution Engine

Source: [scripts/paper_trader.py](../../scripts/paper_trader.py)

All order lifecycle transitions and risk limits are enforced deterministically in Python:

| Risk & Execution Control | Rule & Implementation |
| :--- | :--- |
| **Paper Trading Hard Lock** | Hard-checks `config.APCA_PAPER is True` at startup; defaults to `--dry-run` unless `--live-paper` is explicitly passed |
| **Native Bracket Order** | Submits entry together with native `+2.0 ATR` Limit Take-Profit and `-1.0 ATR` Stop-Loss child legs (integer shares) |
| **Live Spread Guard** | Queries real-time SIP bid/ask quotes; skips entry if `spread_bps > 15 bps` to protect expectancy against slippage |
| **Bar Freshness Check** | Excludes still-forming bars and skips execution if the latest completed bar is older than `25 minutes` |
| **Exposure Caps & Mutex** | Per-symbol open-position/order mutex prevents duplicate stacking; `15%` max per symbol; `80%` max total exposure; `$100` minimum notional |
| **Daily Loss Circuit Breaker** | Immediately halts new entries if intraday equity drops `-3.0%` relative to prior close (existing positions remain managed) |
| **4.5h Timeout & EOD Flatten** | Triggered at `270 minutes` (18 bars), dynamic EOD cutoff (`15:45 ET` regular / `15` min before half-day close), or cross-day residual detection; performs two-phase batch cancellation and waits for broker release before liquidating |
| **RTH / Extended Safe Exit** | Uses market orders during RTH (`09:30–16:00 ET`); automatically switches to `extended_hours=True` aggressive limit orders discounted `0.4%` below live bid outside RTH to prevent after-hours market-order rejections |

Final per-trade target position formula:
$$\text{target\_pct} = \min\Big(\text{base\_pct}_{\text{LLM}} \times \text{intel\_mult} \times \text{bearish\_mult},\; 15\%\Big)$$

---

## 4. Cloud Deployment & Data Flywheel Loop

Designed for low-cost, unattended cloud operation (reference instance: GCP `c3-standard-4`, 4 vCPU + 16 GB RAM, Ubuntu 24.04 LTS):
1. **Market-Hours Instance Scheduling**: Cloud Instance Schedule anchored to `America/New_York` powers the VM on Monday–Friday `03:50–20:20 ET` and shuts it down off-hours and on weekends.
2. **Three `systemd` Services**:
   - `llama-quant.service`: Serves `qwen3-4b-quant-q4_k_m.gguf` locally on `127.0.0.1:8080`;
   - `quant-collector.service`: Runs [scripts/collect_live_data.py](../../scripts/collect_live_data.py) every 15 minutes to log live features, raw LLM outputs, and bid-ask spreads, then backfills realized 18-bar Triple Barrier labels to sustain the **Data Flywheel**;
   - `quant-trader.service`: Runs [scripts/paper_trader.py](../../scripts/paper_trader.py) for automated paper trading and risk management.
3. **Daily Incremental Backup**: Post-close `cron` runs [scripts/sync_live_to_drive.py](../../scripts/sync_live_to_drive.py) to fetch Alpaca fills and perform SHA-256 incremental sync to Google Drive (see [docs/en/drive_backup_apps_script.md](drive_backup_apps_script.md)).
