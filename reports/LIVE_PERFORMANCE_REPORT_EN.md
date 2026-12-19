# Quant Toy — Offline Backtest & Live Paper Trading Report

[简体中文](LIVE_PERFORMANCE_REPORT.md) | [English](LIVE_PERFORMANCE_REPORT_EN.md)

> **Ongoing Disclosure**: This system is deployed and continuously running on **Alpaca Paper Trading**. **Phase performance metrics and execution logs will be continuously updated in this report.** All returns, drawdowns, and risk metrics are reported directly from paper-trading execution logs and broker account equity—including engineering defects discovered in production and their subsequent patches, with no selective reporting.
>
> - **Data Cutoff**: `2026-12-18 20:00 EST` (3 paper-trading days; flat at period close with zero overnight residual positions)
> - **Initial Equity**: `$100,000.00` (Alpaca Paper Trading)
> - **Live Strategy Stack**: `Tree(A)` primary signal selection + locally fine-tuned `Qwen3-4B-Instruct-2507 (Q4_K_M)` dynamic sizing (`5%` / `3%`) + External Event Intelligence Guard (Plan A) + native Bracket Order hard risk controls

---

## I. Live Paper Trading Summary (Continuously Updated)

### 1.1 Phase Performance Table

| Period (ET) | Starting Equity | Ending Equity | Cumulative Return | Max Intraday DD | Entries | Closed | Win Rate | Realized Payoff Ratio | Detail Report |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Phase 1: 2026-12-16 (Day 1 intraday)** | `$100,000.00` | `$100,112.10` | `+0.11%` | `-0.062%` | `21` | `18` | `50.0%` | `2.42 : 1` | [Initial 24h Report](daily_report_2026-12-16_EN.md) |
| **Phase 2: 2026-12-17 to 12-18** | `$100,112.10` | **`$100,360.30`** | **`+0.25%`** | **`-0.081%`** | `12` | `15` | **`86.7%`** | — | [Dec 17–18 Phase Report](daily_report_2026-12-18_EN.md) |
| **Cumulative (2026-12-16 to 12-18)** | `$100,000.00` | **`$100,360.30`** | **`+0.36%`** | **`-0.081%`** | `33` | `33` | **`66.7%`** | **`2.90 : 1`** | *Flat (0 open positions)* |
| *Subsequent phases ongoing...* | — | — | — | — | — | — | — | — | *Pending next sync* |

---

### 1.2 Detailed Review (2026-12-16 to 2026-12-18, All 33 Closed Trades)

#### Key Metrics
- **Dec 16 Close Equity**: `$100,112.10` (day net `+$112.10`, `+0.11%`; `18` closed trades `+$84.57`)
- **Dec 17 Close Equity**: `$100,248.62` (`7` closed trades `+$144.45`, including 3 overnight open-liquidation exits from Dec 16 totaling `+$127.27`)
- **Dec 18 Close Equity**: **`$100,360.30`** (cumulative net **`+$360.30` / `+0.36%`**; all `8` closed trades on Dec 18 finished positive, totaling `+$131.98`)
- **3-Day Max Drawdown**: **`-0.081%`** (occurred `12-17 18:45 EST`, `$100,284.72 → $100,203.75`; period equity low `$99,937.89`)
- **Closed Round-Trips (`33` trades, `168` shares bought / `168` sold)**: **`22` wins / `11` losses (`66.7%` win rate)**; FIFO realized PnL **`+$361.00`** (`$0.70` delta vs. broker equity due to average-fill rounding and nominal regulatory fees); avg win `+$19.83` vs. avg loss `-$6.84`, realized payoff ratio **`2.90 : 1`**
- **Exit Breakdown**: `14 TP / 11 SL / 8 timeout or overnight next-open flatten`; as of Dec 18 close `open_positions.json` is `{}` (**zero residual positions**).
- **Statistical Rigor Note**: The live paper-trading sample spans only 3 trading days and includes `7` profitable overnight next-open flatten exits (`+$178.83` combined) resulting from an early-version after-hours flatten bug. Short-term win rate and payoff ratio are not yet statistically significant and are presented strictly as an operational audit record.

#### Trade-by-Trade Closed Ledger (`#1–#18` on Dec 16; `#19–#33` on Dec 17–18, EST)

| # | Ticker | Holding Window (EST) | Shares | Entry | Exit | Exit Type | PnL (\$) | Return |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `MSFT` | 10:16 → 10:30 | 3 | 421.91 | 420.16 | SL | -5.25 | -0.41% |
| 2 | `XOM` | 10:16 → 10:48 | 10 | 146.43 | 145.89 | SL | -5.40 | -0.37% |
| 3 | `AVGO` | 10:16 → 10:44 | 4 | 360.08 | 357.38 | SL | -10.80 | -0.75% |
| 4 | `MU` | 10:17 → 11:04 | 1 | 789.98 | 780.68 | SL | -9.30 | -1.18% |
| 5 | `GOOGL` | 10:30 → 10:36 | 5 | 261.60 | 260.57 | SL | -5.16 | -0.39% |
| 6 | `MSFT` | 10:45 → 11:48 | 3 | 420.29 | 424.59 | **TP** | **+12.90** | **+1.02%** |
| 7 | `GOOGL` | 10:46 → 11:04 | 5 | 260.33 | 259.56 | SL | -3.85 | -0.30% |
| 8 | `LLY` | 10:46 → 11:25 | 1 | 1335.99 | 1329.48 | SL | -6.51 | -0.49% |
| 9 | `AMZN` | 10:46 → 12:44 | 6 | 246.59 | 249.11 | **TP** | **+15.09** | **+1.02%** |
| 10 | `AVGO` | 11:00 → 13:50 | 4 | 355.07 | 362.43 | **TP** | **+29.43** | **+2.07%** |
| 11 | `TSLA` | 11:01 → 11:06 | 4 | 363.29 | 361.43 | SL | -7.44 | -0.51% |
| 12 | `XOM` | 11:15 → 13:59 | 10 | 146.20 | 147.15 | **TP** | **+9.56** | **+0.65%** |
| 13 | `GOOGL` | 11:16 → 12:44 | 5 | 260.92 | 263.69 | **TP** | **+13.87** | **+1.06%** |
| 14 | `JPM` | 11:30 → 13:51 | 5 | 289.53 | 291.85 | **TP** | **+11.62** | **+0.80%** |
| 15 | `AAPL` | 11:31 → 12:52 | 4 | 324.69 | 327.19 | **TP** | **+10.02** | **+0.77%** |
| 16 | `MSFT` | 12:00 → 15:59 | 3 | 424.06 | 422.11 | SL | -5.85 | -0.46% |
| 17 | `MU` | 12:01 → 14:10 | 1 | 782.91 | 802.63 | **TP** | **+19.72** | **+2.52%** |
| 18 | `META` | 12:01 → 15:28 | 2 | 667.64 | 678.60 | **TP** | **+21.92** | **+1.64%** |
| 19 | `MU` | 12-16 14:30 → 12-17 09:32 | 1 | 801.95 | 826.56 | Overnight Open Flatten | **+24.61** | **+3.07%** |
| 20 | `AMD` | 12-16 15:15 → 12-17 09:33 | 3 | 454.79 | 477.38 | Overnight Open Flatten | **+67.78** | **+4.97%** |
| 21 | `AMZN` | 12-16 13:15 → 12-17 09:33 | 6 | 248.61 | 254.42 | Overnight Open Flatten | **+34.88** | **+2.34%** |
| 22 | `XOM` | 12-17 09:45 → 12-17 10:04 | 10 | 149.60 | 148.81 | SL | -7.90 | -0.53% |
| 23 | `TSLA` | 12-17 12:30 → 12-17 14:18 | 3 | 376.50 | 373.90 | SL | -7.80 | -0.69% |
| 24 | `MSFT` | 12-17 10:15 → 12-17 14:45 | 3 | 435.92 | 439.68 | 4.5h Timeout Exit | **+11.28** | **+0.86%** |
| 25 | `AVGO` | 12-17 11:30 → 12-17 15:55 | 3 | 380.66 | 387.86 | **TP** | **+21.60** | **+1.89%** |
| 26 | `XOM` | 12-17 11:15 → 12-18 09:30 | 10 | 149.61 | 151.11 | Overnight Open Flatten | **+15.00** | **+1.00%** |
| 27 | `AMD` | 12-17 11:16 → 12-18 09:30 | 3 | 492.55 | 501.17 | Overnight Open Flatten | **+25.87** | **+1.75%** |
| 28 | `GOOGL` | 12-17 12:00 → 12-18 09:31 | 5 | 278.06 | 278.17 | Overnight Open Flatten | **+0.55** | **+0.04%** |
| 29 | `TSLA` | 12-17 15:00 → 12-18 09:32 | 4 | 375.07 | 377.61 | Overnight Open Flatten | **+10.14** | **+0.68%** |
| 30 | `AAPL` | 12-18 09:46 → 12-18 09:54 | 7 | 327.21 | 329.95 | **TP** | **+19.18** | **+0.84%** |
| 31 | `WMT` | 12-18 09:47 → 12-18 10:09 | 20 | 120.76 | 121.50 | **TP** | **+14.80** | **+0.61%** |
| 32 | `GOOGL` | 12-18 09:46 → 12-18 10:24 | 9 | 276.99 | 279.60 | **TP** | **+23.46** | **+0.94%** |
| 33 | `MSFT` | 12-18 10:16 → 12-18 14:30 | 5 | 446.94 | 451.54 | **TP** | **+22.98** | **+1.03%** |

#### Model Synergy & Risk Control Review
1. **Dual Sizing-Reduction Defense (illustrated on Day 1, Dec 16)**:
   - On Dec 16, market regime was `bearish` while the External Event Intelligence Guard issued a global **`ELEVATED / HALVE_SIZE`** (`0.5x`) alert;
   - Local `Qwen3-4B` conservatively returned `SKIP` on all 21 Tree(A) candidates that day, scaling base equity from `5.0%` down to `3.0%`; combined with the `0.5x` intel multiplier, actual per-trade exposure was **`1.5%`**;
   - Outcome: During five consecutive stop-outs in the first 30 minutes, drawdown remained bounded within `-0.062%`; as intraday tape stabilized, nine `2:1` take-profits triggered consecutively, closing the session positive.
2. **Hard Guardrails & Data Flywheel**:
   - Live spread protection (`> 15 bps` skip) and per-symbol mutex functioned as designed; the `-3%` daily loss circuit breaker was never triggered;
   - From `2026-12-14` to `2026-12-18`, the data flywheel collected and auto-labeled **`1,539`** 15m samples (25 JSONL files, `bad=0`, 26 Drive-backed files matching SHA-256). Between Dec 14 and Dec 17, `bearish` regime triggered `--fast-filter` to skip LLM calls; upon shifting to `neutral` on Dec 18, `Qwen3-4B` completed `350/375` live inferences (avg `23.75s`, `BUY=261 / SKIP=114`).
3. **Production Engineering Defects & P0/P1 Hardening (`quant_patch_2026-12-19.tar.gz` Deployed to GCP)**:
   - **Defect 1 (After-hours market flatten rejections & `40310000 held_for_orders`)**: On Dec 16 and Dec 17, the GCP VM was still running an older build that submitted after-hours `MARKET` liquidation orders rejected by Alpaca (causing `3` and `4` unintended overnight carries, respectively), plus `2` `close_position failed (40310000: insufficient qty available)` errors at `12-17 15:45 ET`.
   - **Fix ([scripts/paper_trader.py](../scripts/paper_trader.py))**:
     - **Two-phase batch cancellation & anti-short protection**: Batch-cancels open orders followed by unified `wait_for_symbols_released()` polling (`0.8s` interval, 2 API calls/round); unconditionally refreshes live position via `_get_open_position_safe()` before flattening; logs `ALREADY_CLOSED` if already exited; clamps non-RTH limit qty to `min(qty, qty_available)`; logs `PENDING_CANCEL_TIMEOUT` instead of blind submission; auto-retries `40310000`; adds per-symbol `try/except` isolation.
     - **RTH EOD Flatten & Half-Day Adaptation**: Shifts default flatten from after-hours `19:45 ET` to RTH **`15:45 ET`** (`15:15 ET` entry cutoff), adds `_resolve_session_close_hhmm()` for half-days (e.g., `2026-12-24` `13:00` close → `12:45` flatten / `12:15` entry cutoff), and retains `EXTENDED_LIMIT` as an after-hours safeguard.
   - **Defect 2 (Dual-service `.tmp` race condition & Parquet truncation risk)**: Two `[intel] sync exception: [Errno 2]` events occurred on Dec 14 and Dec 15.
   - **Fix ([scripts/collect_live_data.py](../scripts/collect_live_data.py))**: Migrated intel writes (including `INTEL_DRIVE_URL` fallback) to `_unique_tmp_path()` + `_atomic_write_text()`; added `_atomic_write_parquet()` in `refresh_rolling_bars()`; atomized `save_positions_state()`.
   - **Verification & Rollout**: Verified via `py_compile` and 5 boundary-case mock unit tests; incremental patch bundle (2 scripts only, preserving `config.py` / `.env` / `data/`, SHA-256 `192BACA8...D34`) deployed to GCP on `2026-12-19`, pending live verification at next market open.

---

## II. Offline Out-of-Sample Backtest Benchmarks (Stages 4–6)

All offline backtests run on strictly isolated out-of-sample chronological splits (with 3-day Embargo), **deduct 5 bps round-trip slippage**, and enforce per-symbol mutex and total exposure caps.

### 2.1 Full 6-Month Split Tree Backtest (Diagnostic Sizing: Grade A 5% / Grade B 3%)

| Split | Date Range | Tier | Trades | TP Hit Rate | Pos-Return Rate | Compounded Return | Max DD | Annualized Sharpe | Profit Factor (PF) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Val` (6m) | `2025-12-19 → 2026-06-09` | Grade A | 1,200 | 28.08% | 39.33% | +0.02% | -1.16% | +0.035 | 1.002 |
| `Val` (6m) | `2025-12-19 → 2026-06-09` | Grade A+B | 2,560 | 27.19% | 38.55% | -0.93% | -2.24% | -0.697 | 0.972 |
| `Test` (6m) | `2026-06-15 → 2026-12-09` | **Grade A** | **1,624** | **28.51%** | **40.83%** | **+1.75%** | **-1.37%** | **+1.524** | **1.065** |
| `Test` (6m) | `2026-06-15 → 2026-12-09` | Grade A+B | 3,096 | 25.36% | 38.15% | -2.91% | -4.33% | -2.275 | 0.927 |

### 2.2 Tree vs. `Qwen3-4B-Instruct-2507` LoRA Synergy Comparison (First 15,000 Consecutive Test Bars)

| Strategy | Trades | TP Hit Rate | Pos-Return Rate | Compounded Return | Max DD | Annualized Sharpe | Profit Factor (PF) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tree Baseline (A) | 649 | 29.89% | 41.91% | +1.61% | -0.20% | +5.393 | 1.142 |
| Tree Baseline (A+B) | 1,163 | 27.00% | 39.12% | -0.60% | -1.64% | -1.629 | 0.964 |
| Qwen3-4B (A-only) | 265 | 26.79% | 35.85% | -0.70% | -0.99% | -1.982 | 0.858 |
| Qwen3-4B (A+B) | 1,373 | 26.15% | 37.22% | -1.75% | -1.90% | -4.475 | 0.899 |
| **Tree(A) + LLM Dynamic Sizing (5%/3%)** | **649** | **29.89%** | **41.91%** | **+1.40%** | **-0.13%** | **+6.202** | **1.150** |
| **Tree(A) & LLM(A) Consensus** | 92 | **33.70%** | 40.22% | +0.27% | -0.24% | +2.216 | **1.187** |

> Raw evaluation outputs are stored in [data/calibration/calibration_report.json](../data/calibration/calibration_report.json) and [data/calibration/llm_eval_report.json](../data/calibration/llm_eval_report.json).

---

## III. Ongoing Update Plan

- Following each live paper-trading sync, the Phase Performance Table at the top of this report will append the latest equity, win rate, payoff ratio, and drawdown metrics, with matching trade-by-trade logs archived under `reports/`.
- Watch or Star the repository to track ongoing updates.
