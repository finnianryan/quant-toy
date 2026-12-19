# Paper Trading Phase Report (2026-12-17 to 2026-12-18)

[简体中文](daily_report_2026-12-18.md) | [English](daily_report_2026-12-18_EN.md)

> **Window**: `2026-12-17 04:00 EST` to `2026-12-18 20:00 EST` (including closure of `3` overnight carries from Dec 16; all `33` trades from Dec 16–18 flat at period close)  
> **Mode**: Alpaca Paper Trading (`LIVE_PAPER`)  
> **Sources**: `data/live_collection/2026-12-16..18_{trades,fills,signals,labeled}.jsonl`, `open_positions.json` (`{}`), and 7-day systemd logs

---

## 1. Key Metrics

| Metric | Phase 2 (Dec 17–18) | Cumulative (Dec 16–18, 3 Trading Days) |
| :--- | :---: | :---: |
| **Starting Equity** | `$100,112.10` (Dec 16 close) | `$100,000.00` |
| **Ending Equity** | **`$100,360.30`** | **`$100,360.30`** |
| **Net PnL / Return** | **`+$248.20` (`+0.25%`)** | **`+$360.30` (`+0.36%`)** |
| **Max Drawdown (15m Equity)** | **`-0.081%`** (`$100,284.72 → $100,203.75`) | **`-0.081%`** (period low `$99,937.89`) |
| **Closed Trades / Win Rate** | `15` / **`86.7%`** (`13` W / `2` L) | `33` / **`66.7%`** (`22` W / `11` L) |
| **Realized PnL (FIFO)** | **`+$276.43`** | **`+$361.00`**\* |
| **Avg Win / Avg Loss (Payoff Ratio)** | — | `+$19.83` / `-$6.84` (**`2.90 : 1`**) |
| **Ending Positions** | `0` (flat) | `0` (`168` shares bought / `168` sold) |

*\*Note: The `$0.70` difference between FIFO fill sum (`+$361.00`) and broker equity change (`+$360.30`) reflects Alpaca average-fill rounding and nominal regulatory fees.*

---

## 2. Trade-by-Trade Closed Ledger (`#19–#33`, EST)

> Trades `#01–#18` (closed intraday on `2026-12-16`, realized `+$84.57`) are detailed in the [Initial 24h Report](daily_report_2026-12-16_EN.md).

| # | Ticker | Holding Window (EST) | Shares | Entry | Exit | Exit Type | PnL (\$) | Return |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 19 | `MU` | 12-16 14:30 → 12-17 09:32 | 1 | 801.95 | 826.56 | Overnight Open Flatten | **+24.61** | +3.07% |
| 20 | `AMD` | 12-16 15:15 → 12-17 09:33 | 3 | 454.79 | 477.38 | Overnight Open Flatten | **+67.78** | +4.97% |
| 21 | `AMZN` | 12-16 13:15 → 12-17 09:33 | 6 | 248.61 | 254.42 | Overnight Open Flatten | **+34.88** | +2.34% |
| 22 | `XOM` | 12-17 09:45 → 12-17 10:04 | 10 | 149.60 | 148.81 | SL | -7.90 | -0.53% |
| 23 | `TSLA` | 12-17 12:30 → 12-17 14:18 | 3 | 376.50 | 373.90 | SL | -7.80 | -0.69% |
| 24 | `MSFT` | 12-17 10:15 → 12-17 14:45 | 3 | 435.92 | 439.68 | 4.5h Timeout Exit | **+11.28** | +0.86% |
| 25 | `AVGO` | 12-17 11:30 → 12-17 15:55 | 3 | 380.66 | 387.86 | **TP** | **+21.60** | +1.89% |
| 26 | `XOM` | 12-17 11:15 → 12-18 09:30 | 10 | 149.61 | 151.11 | Overnight Open Flatten | **+15.00** | +1.00% |
| 27 | `AMD` | 12-17 11:16 → 12-18 09:30 | 3 | 492.55 | 501.17 | Overnight Open Flatten | **+25.87** | +1.75% |
| 28 | `GOOGL` | 12-17 12:00 → 12-18 09:31 | 5 | 278.06 | 278.17 | Overnight Open Flatten | **+0.55** | +0.04% |
| 29 | `TSLA` | 12-17 15:00 → 12-18 09:32 | 4 | 375.07 | 377.61 | Overnight Open Flatten | **+10.14** | +0.68% |
| 30 | `AAPL` | 12-18 09:46 → 12-18 09:54 | 7 | 327.21 | 329.95 | **TP** | **+19.18** | +0.84% |
| 31 | `WMT` | 12-18 09:47 → 12-18 10:09 | 20 | 120.76 | 121.50 | **TP** | **+14.80** | +0.61% |
| 32 | `GOOGL` | 12-18 09:46 → 12-18 10:24 | 9 | 276.99 | 279.60 | **TP** | **+23.46** | +0.94% |
| 33 | `MSFT` | 12-18 10:16 → 12-18 14:30 | 5 | 446.94 | 451.54 | **TP** | **+22.98** | +1.03% |

**Session Notes**:
- `2026-12-17`: `7` closed trades (`5` W / `2` L, `+$144.45`), closing equity `$100,248.62`; the 3 overnight carries from Dec 16 (`MU / AMD / AMZN`) liquidated at the open for `+$127.27`.
- `2026-12-18`: `8` closed trades (**all 8 positive**, `+$131.98`), closing equity `$100,360.30`; includes `4` overnight carries from Dec 17 (`+$51.56`) and `4` new intraday entries that all hit TP (`+$80.42`).

---

## 3. Data Flywheel & Live Model Activity (2026-12-14 to 2026-12-18)

| Date (ET) | `signals` | `labeled` | `tb_label` (`+1 TP / -1 SL / 0 TO`) | Market Regime | LLM Calls | Intel Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2026-12-14` | 54 | 54 | `2 / 31 / 21` | `bearish` | `0` (fast-filter skipped) | `stale` |
| `2026-12-15` | 360 | 360 | `46 / 279 / 35` | `bearish` | `0` (fast-filter skipped) | `ok` |
| `2026-12-16` | 375 | 375 | `143 / 144 / 88` | `bearish` | `0` (fast-filter skipped) | `ok` |
| `2026-12-17` | 375 | 375 | `144 / 132 / 99` | `bearish` | `0` (fast-filter skipped) | `ok` |
| `2026-12-18` | 375 | 375 | `133 / 155 / 87` | `neutral` | **`350`** (avg `23.75s`) | `ok` |

- Weekly total: **`1,539`** complete `signals + realized_outcome` samples across 25 `.jsonl` files (`100%` JSON valid, `bad=0`), with all 26 files tracked in `.drive_sync_state.json` matching SHA-256 checksums.
- On `2026-12-18`, market regime shifted from `bearish` to `neutral`, triggering live `Qwen3-4B` inference (`BUY=261 / SKIP=114`, grades `A=27 / B=234 / C=89 / NONE=25`); external event intel remained `ELEVATED / HALVE_SIZE` (`0.5x`) throughout.

---

## 4. Engineering Defects Found & P0/P1 Hardening (Deployed 2026-12-19)

1. **Legacy Server Code Caused Repeat Overnight Carries on Dec 17 & `40310000` Errors**
   - Symptom: The GCP VM was still running the Dec 15 build of `paper_trader.py`, submitting after-hours `MARKET` exit orders canceled by Alpaca (`XOM / AMD / GOOGL / TSLA` carried overnight to Dec 18 open), plus 2 `ERROR` entries at `12-17 15:45 ET`: `close_position failed for AMD / XOM` (`code 40310000: insufficient qty available, held_for_orders`).
   - Hardening ([scripts/paper_trader.py](../scripts/paper_trader.py)): Refactored into **two-phase batch cancellation** + unified `wait_for_symbols_released()` polling (`0.8s` interval, 2 API calls/round); unconditionally refreshes position via `_get_open_position_safe()`, logging `ALREADY_CLOSED`, clamping non-RTH qty to `min(qty, qty_available)`, and logging `PENDING_CANCEL_TIMEOUT` on timeout; shifted default EOD flatten to RTH **`15:45 ET`** (`15:15 ET` entry cutoff) with `_resolve_session_close_hhmm()` half-day adaptation (e.g., `2026-12-24` `12:45` flatten) and `EXTENDED_LIMIT` fallback; added per-symbol `try/except` isolation and `inspect.signature` backward compatibility.
2. **Dual-Service Concurrent `.tmp` Race & Parquet Overwrite Risk**
   - Symptom: One `[intel] sync exception: [Errno 2] ...01_premarket_early_1635.json.tmp` on Dec 14 and one on Dec 15.
   - Hardening ([scripts/collect_live_data.py](../scripts/collect_live_data.py)): Switched all intel writes (including `INTEL_DRIVE_URL` fallback) to `_unique_tmp_path()` + `_atomic_write_text()`; added `_atomic_write_parquet()` in `refresh_rolling_bars()` to prevent concurrent truncation of `data/raw/*.parquet`; atomized `save_positions_state()`.
3. **Verification & Deployment**: Passed local `py_compile` and 5 boundary-case mock unit tests; incremental patch `quant_patch_2026-12-19.tar.gz` (containing only the two updated scripts, preserving server `config.py` / `.env` / `data/`, SHA-256 `192BACA8...D34`) was **deployed to GCP on `2026-12-19`**, pending live validation at Monday (`12-21`) open and the `2026-12-24` half-day session.
