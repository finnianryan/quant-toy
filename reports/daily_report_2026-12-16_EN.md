# Paper Trading Initial 24-Hour Report (2026-12-16 to 2026-12-17 Pre-Market)

[简体中文](daily_report_2026-12-16.md) | [English](daily_report_2026-12-16_EN.md)

> **Window**: `2026-12-16 04:00 EST` to `2026-12-17 05:30 EST` (as of `2026-12-17 18:30 SGT`)  
> **Mode**: Alpaca Paper Trading (`LIVE_PAPER`)  
> **Sources**: Server `2026-12-16_trades/fills/signals/labeled.jsonl`, `2026-12-17_trades.jsonl`, `open_positions.json`, and 24h `quant-trader.service` logs

---

## 1. Key Metrics

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Starting Equity** | `$100,000.00` | 2026-12-16 pre-market baseline |
| **Dec 16 Close Equity** | **`$100,112.10`** | Day net PnL `+$112.10` (`+0.11%`) |
| **Latest Equity (Dec 17 Pre-Market)** | **`$100,189.78`** | Cumulative net **`+$189.78`** (**`+0.19%`**), peak `$100,201.49` |
| **Max Intraday Drawdown** | **`-0.062%`** | Equity low `$99,937.89` (well-contained single-day drawdown) |
| **Total Entries** | `21` | All executed during RTH `10:15–15:15 ET` (excluding `3` dry-run tests) |
| **Closed Trades / Win Rate** | `18` / **`50.0%`** | **`9` TP + `9` SL**, all closed automatically via native Bracket Orders |
| **Realized PnL (18 Closed)** | **`+$84.57`** | Avg win `+$16.01` vs. avg loss `-$6.62`, **realized payoff ratio `2.42 : 1`** |
| **Open Positions (3 Unintended Overnight)** | `AMZN / MU / AMD` | Market value `$3,763.69` (`3.8%` exposure), unrealized PnL approx. **`+$105.21`** |

---

## 2. Trade-by-Trade Ledger

### 2.1 Closed Trades (18 Round-Trips, All Native Bracket Exits)

| # | Ticker | Holding Window (ET) | Shares | Entry | Exit | Exit Type | PnL (\$) | Return |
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

> Intraday cadence: Five consecutive small stop-outs occurred in the first 30 minutes (`10:15–10:30 ET`), yet under the strict `1.5%` reduced position size, max drawdown was only `-0.062%`. Starting at `10:45 ET`, nine `2:1` take-profits hit (led by `AVGO +$29.43`, `META +$21.92`, `MU +$19.72`), closing the day positive.

### 2.2 Open Positions at Report Cutoff (3 Unintended Overnight Carries)

| Ticker | Entry Time (ET) | Shares | Entry Price | Status |
| :---: | :---: | :---: | :---: | :--- |
| `AMZN` | 12-16 13:15 | 6 | 248.61 | Day TP/SL legs expired; after-hours market flatten was canceled by Alpaca |
| `MU` | 12-16 14:30 | 1 | 801.95 | Same as above |
| `AMD` | 12-16 15:15 | 3 | 454.79 | Same as above |

---

## 3. Model Synergy, External Intel & Risk Review

1. **Dual Sizing-Reduction Defense**:
   - Dec 16 market regime was `bearish`, while the **External Event Intelligence Guard** (`2026-12-16_03_rth_open_2210.md` and `2026-12-17_01_premarket_early_1635.md`) emitted a global **`ELEVATED / HALVE_SIZE`** (`0.5x`) override.
   - Local fine-tuned **`Qwen3-4B`** acted conservatively in the weak regime, returning `SKIP / NONE` across all 21 Tree(A) candidates, scaling base equity from `5.0%` down to `3.0%`; combined with the `0.5x` intel multiplier, final per-trade sizing was **`1.5%`**.
   - Observed impact: During the five early stop-outs, drawdown stayed within `-0.062%`; as afternoon price action recovered, nine `2:1` take-profit exits triggered.
2. **Hard Guardrail Interceptions**:
   - Live spread guard (`> 15 bps` skip) blocked **27** entries (e.g., `AVGO` spread peaked at `52.1 bps`);
   - Per-symbol open-position mutex blocked **62** duplicate signals;
   - Daily loss circuit breaker (`-3%`) was not triggered.
3. **Data Flywheel (`quant-collector.service`)**:
   - Collected and auto-labeled **375** 15-minute samples on `2026-12-16` with **100%** JSON validity;
   - Realized 18-bar Triple Barrier distribution: `TP (+1): 143`, `SL (-1): 144`, `TO (0): 88`.

---

## 4. System Health & Identified Defect

- **Service Stability**: Zero errors, tracebacks, or warnings in `quant-trader.service` over 24 hours; pre-market boot on Dec 17 automatically resumed services and synced fresh intel.
- **Identified Production Defect (After-Hours Market Flatten Rejection)**:
  - **Symptom**: Logs confirmed timeout liquidations for `AMZN` (`17:45 ET`) and `MU` (`19:00 ET`), plus `19:45 / 20:00 ET` EOD flatten calls, submitted 5 exit orders that were all `CANCELED` by Alpaca, leaving `AMZN / MU / AMD` open overnight.
  - **Root Cause**: `paper_trader.py` submitted default **`MARKET`** close orders, which Alpaca does not accept during after-hours (`16:00–20:00 ET`).
  - **Proposed Fixes**:
    1. Use `extended_hours=True` aggressive **`LIMIT`** sell orders (e.g., `0.3%–0.5%` below live bid) for after-hours exits;
    2. Move the default EOD flatten window into RTH ahead of `16:00 ET` to utilize deep regular-session liquidity.

> **Subsequent Status Update**: This after-hours flatten defect was patched and deployed on `2026-12-19` (default EOD flatten moved to RTH `15:45 ET` with aggressive after-hours limit fallback retained). See [LIVE_PERFORMANCE_REPORT_EN.md](LIVE_PERFORMANCE_REPORT_EN.md).
