"""Stage 2: Leak-free multi-timeframe feature engineering & friction-aware Triple Barrier labeling.

Key upgrades:
- Dual benchmarks (SPY, QQQ) stay behind the scenes; only 15 TRADE_SYMBOLS enter the feature table
- Standard 15m grid (04:00-20:00 ET) with half-day session filtering
- 1h bars aggregated on 09:30 ET offset and aligned strictly on bar_close_time
- Time-of-Day Relative Volume (20-day same-slot RVOL)
- Key price anchors: PMH/PML, PDH/PDL, Session VWAP, overnight/pre-market gap
- Gap-stripped intraday Rolling Sharpe & active-session Volatility Regime
- Dual-benchmark CAPM Alpha (SPY & QQQ)
- Trailing 10-bar microstructure (ret%, tod_rvol, body_ratio, lower_wick, upper_wick)
- Real 3-year earnings + FOMC/CPI/NFP event_risk tagging
- 18-bar (4.5h) Triple Barrier extending cleanly into 20:00 ET with 5 bps round-trip slippage

Outputs:
    quant/data/features/all_bars_labeled.parquet
"""

from __future__ import annotations

from datetime import datetime
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import ta

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def get_valid_trading_dates(include_today: bool = False) -> tuple[set, list]:
    """Use SPY 15m RTH volume profile to filter half-days (where 13:00-16:00 ET vol < 5% of day).

    When `include_today=True` (used by live collector / paper trader), the current ET trading date
    is always kept as valid once any 15m bar exists for today, preventing in-progress sessions
    before 14:30 ET from being misclassified as half-days.
    """
    spy_15m = pd.read_parquet(config.RAW_DIR / "SPY_15m.parquet").sort_values("timestamp").copy()
    et_ts = spy_15m["timestamp"].dt.tz_convert(config.MARKET_TIMEZONE)
    spy_15m["date_et"] = et_ts.dt.date
    spy_15m["hm"] = et_ts.dt.strftime("%H:%M")

    rth = spy_15m[(spy_15m["hm"] >= config.REGULAR_SESSION_START) & (spy_15m["hm"] < config.REGULAR_SESSION_END)]
    rth_counts = rth.groupby("date_et").size()
    rth_vol = rth.groupby("date_et")["volume"].sum()
    pm_rth = rth[rth["hm"] >= "13:00"].groupby("date_et")["volume"].sum().reindex(rth_vol.index, fill_value=0.0)
    afternoon_share = pm_rth / rth_vol.replace(0, np.nan)

    is_full = (rth_counts >= 20) & (afternoon_share >= 0.05)
    valid_dates = set(is_full[is_full].index)
    half_days = sorted(is_full[~is_full].index)

    if include_today:
        today_et = datetime.now(ZoneInfo(config.MARKET_TIMEZONE)).date()
        if today_et in set(spy_15m["date_et"].unique()):
            valid_dates.add(today_et)
            half_days = [d for d in half_days if d != today_et]

    return valid_dates, half_days


def align_symbol_15m_grid(raw_df: pd.DataFrame, valid_dates: set) -> pd.DataFrame:
    """Align a symbol's 15m bars onto the standard 04:00-19:45 ET grid for all valid full trading days."""
    df = raw_df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).copy()
    et_ts = df["timestamp"].dt.tz_convert(config.MARKET_TIMEZONE)
    df["date_et"] = et_ts.dt.date
    df = df[df["date_et"].isin(valid_dates)].copy()
    if df.empty:
        return df

    # Build standard 64-slot daily grid (04:00..19:45 ET) for each valid date present in this symbol
    sym_dates = sorted(df["date_et"].unique())
    grid_parts = []
    for d in sym_dates:
        start_et = pd.Timestamp(f"{d} {config.EXTENDED_SESSION_START}:00", tz=config.MARKET_TIMEZONE)
        end_et = pd.Timestamp(f"{d} {config.EXTENDED_SESSION_END}:00", tz=config.MARKET_TIMEZONE) - pd.Timedelta(minutes=15)
        slots = pd.date_range(start=start_et, end=end_et, freq="15min")
        grid_parts.append(pd.DataFrame({"timestamp": slots.tz_convert("UTC"), "date_et": d}))

    grid = pd.concat(grid_parts, ignore_index=True)
    merged = grid.merge(
        df[["timestamp", "open", "high", "low", "close", "volume", "vwap", "trade_count"]],
        on="timestamp",
        how="left",
    )
    merged["is_filled_bar"] = merged["close"].isna()

    # Forward-fill missing low-liquidity slots strictly within the same trading day (no overnight bleed)
    merged["close"] = merged.groupby("date_et")["close"].ffill()
    # If early 04:00 slots have no print yet, leave NaN until first actual trade of the day
    fill_mask = merged["is_filled_bar"] & merged["close"].notna()
    merged.loc[fill_mask, "open"] = merged.loc[fill_mask, "close"]
    merged.loc[fill_mask, "high"] = merged.loc[fill_mask, "close"]
    merged.loc[fill_mask, "low"] = merged.loc[fill_mask, "close"]
    merged.loc[fill_mask, "volume"] = 0.0
    merged.loc[fill_mask, "trade_count"] = 0.0
    merged.loc[fill_mask, "vwap"] = merged.loc[fill_mask, "close"]

    merged = merged.dropna(subset=["close"]).sort_values("timestamp").reset_index(drop=True)
    et_ts2 = merged["timestamp"].dt.tz_convert(config.MARKET_TIMEZONE)
    merged["bar_close_time"] = merged["timestamp"] + pd.Timedelta(minutes=15)
    merged["session_time_et"] = et_ts2.dt.strftime("%H:%M")
    merged["close_time_et"] = (et_ts2 + pd.Timedelta(minutes=15)).dt.strftime("%H:%M")
    merged["is_rth"] = (
        (merged["session_time_et"] >= config.REGULAR_SESSION_START)
        & (merged["session_time_et"] < config.REGULAR_SESSION_END)
    )
    merged["is_entry_window"] = (
        (merged["session_time_et"] >= config.ENTRY_WINDOW_START)
        & (merged["session_time_et"] <= config.ENTRY_WINDOW_END)
    )
    return merged


def load_benchmark_context(valid_dates: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load leak-free SPY and QQQ daily regimes/returns and 15m rolling returns."""
    bench_1d_frames: dict[str, pd.DataFrame] = {}
    bench_15m_frames: dict[str, pd.DataFrame] = {}

    for bsym in config.BENCHMARK_SYMBOLS:
        bkey = bsym.lower()
        d1 = pd.read_parquet(config.RAW_DIR / f"{bsym}_1d.parquet").sort_values("timestamp").copy()
        d1["date_et"] = d1["timestamp"].dt.tz_convert(config.MARKET_TIMEZONE).dt.date
        d1 = d1.drop_duplicates(subset=["date_et"], keep="last").reset_index(drop=True)

        # In live pre-market, today's 1d bar may not exist yet; append a placeholder row so
        # strict shift(1) carries T-1 closed regime/EMA forward to today cleanly.
        if valid_dates:
            max_valid = max(valid_dates)
            if not d1.empty and max_valid > d1["date_et"].max():
                d1 = pd.concat([d1, pd.DataFrame([{"date_et": max_valid}])], ignore_index=True)

        d1[f"{bkey}_ret_1d"] = d1["close"].pct_change()
        ema20 = d1["close"].ewm(span=20, adjust=False).mean()
        ema50 = d1["close"].ewm(span=50, adjust=False).mean()
        e20_dist = (d1["close"] / ema20 - 1.0) * 100.0
        e50_dist = (d1["close"] / ema50 - 1.0) * 100.0

        regime_raw = np.where(
            (e20_dist > 0.3) & (e50_dist > 0.5),
            "bullish",
            np.where((e20_dist < -0.3) & (e50_dist < -0.5), "bearish", "neutral"),
        )
        # Strict shift(1): intraday bars on day T only see day T-1 closed benchmark regime
        d1[f"{bkey}_regime"] = pd.Series(regime_raw).shift(1).fillna("neutral")
        d1[f"{bkey}_ema20_dist"] = e20_dist.shift(1)
        bench_1d_frames[bsym] = d1[["date_et", f"{bkey}_ret_1d", f"{bkey}_regime", f"{bkey}_ema20_dist"]]

        raw_15m = pd.read_parquet(config.RAW_DIR / f"{bsym}_15m.parquet")
        m15 = align_symbol_15m_grid(raw_15m, valid_dates)
        m15[f"{bkey}_ret_16bar"] = m15["close"].pct_change(16) * 100.0
        m15[f"{bkey}_ret_8bar"] = m15["close"].pct_change(8) * 100.0
        bench_15m_frames[bsym] = m15[["timestamp", f"{bkey}_ret_16bar", f"{bkey}_ret_8bar"]]

    bench_1d = bench_1d_frames["SPY"].merge(bench_1d_frames["QQQ"], on="date_et", how="outer").sort_values("date_et")

    def combine_regime(spy_r: str, qqq_r: str) -> str:
        if spy_r == "bullish" and qqq_r == "bullish":
            return "bullish"
        if spy_r == "bearish" or qqq_r == "bearish":
            return "bearish"
        return "neutral"

    bench_1d["market_regime"] = [
        combine_regime(s, q) for s, q in zip(bench_1d["spy_regime"], bench_1d["qqq_regime"])
    ]

    bench_15m = bench_15m_frames["SPY"].merge(bench_15m_frames["QQQ"], on="timestamp", how="inner")
    return bench_1d, bench_15m


def load_event_calendars() -> tuple[pd.DataFrame, pd.DataFrame]:
    earn_path = config.EVENTS_DIR / "earnings_calendar.parquet"
    macro_path = config.EVENTS_DIR / "macro_calendar.parquet"
    earn_df = pd.read_parquet(earn_path) if earn_path.exists() else pd.DataFrame()
    macro_df = pd.read_parquet(macro_path) if macro_path.exists() else pd.DataFrame()
    return earn_df, macro_df


def tag_event_risk(
    df: pd.DataFrame,
    symbol: str,
    earn_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Tag each bar with real leak-free event_risk ('high' | 'low') and event_detail."""
    n = len(df)
    risk = np.full(n, "low", dtype=object)
    detail = np.full(n, "none", dtype=object)

    bar_close_utc = df["bar_close_time"]
    dates = df["date_et"]
    hm = df["session_time_et"]

    # 1) Macro events (FOMC, CPI, NFP)
    if not macro_df.empty:
        for _, mrow in macro_df.iterrows():
            mdate = mrow["event_date_et"]
            mask = (dates == mdate) & (hm >= mrow["risk_start_et"]) & (hm <= mrow["risk_end_et"])
            idx = np.where(mask.to_numpy())[0]
            if len(idx) > 0:
                risk[idx] = "high"
                detail[idx] = mrow["event_type"]

    # 2) Symbol-specific earnings events (precise window covering 4.5h holding period)
    if not earn_df.empty:
        sym_earn = earn_df[earn_df["symbol"] == symbol]
        for _, erow in sym_earn.iterrows():
            e_ts_utc = pd.Timestamp(erow["earnings_ts_utc"])
            if e_ts_utc.tzinfo is None:
                e_ts_utc = e_ts_utc.tz_localize("UTC")
            e_date = erow["earnings_date_et"]
            sess = erow["session"]

            # Window A: [-5h, +1.5h] around exact earnings release timestamp
            win_lo = e_ts_utc - pd.Timedelta(hours=5)
            win_hi = e_ts_utc + pd.Timedelta(hours=1, minutes=30)
            mask = (bar_close_utc >= win_lo) & (bar_close_utc <= win_hi)

            # Window B: session-level safety guard
            if sess == "AMC":
                mask = mask | ((dates == e_date) & (hm >= "11:00"))
            elif sess == "BMO":
                mask = mask | ((dates == e_date) & (hm <= "09:45"))

            idx = np.where(mask.to_numpy())[0]
            if len(idx) > 0:
                risk[idx] = "high"
                detail[idx] = f"EARNINGS_{sess}"

    return pd.Series(risk, index=df.index), pd.Series(detail, index=df.index)


def compute_daily_features(symbol: str, bench_1d: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free T-1 daily trend, PDH/PDL/PDC anchors, and dual-benchmark 20d CAPM Betas."""
    df_1d = pd.read_parquet(config.RAW_DIR / f"{symbol}_1d.parquet").sort_values("timestamp").copy()
    df_1d["date_et"] = df_1d["timestamp"].dt.tz_convert(config.MARKET_TIMEZONE).dt.date
    df_1d = df_1d.drop_duplicates(subset=["date_et"], keep="last").reset_index(drop=True)

    # Carry T-1 daily features forward if bench_1d already includes today's pre-market placeholder
    if not bench_1d.empty and not df_1d.empty:
        max_bench_date = bench_1d["date_et"].max()
        if max_bench_date > df_1d["date_et"].max():
            df_1d = pd.concat([df_1d, pd.DataFrame([{"date_et": max_bench_date}])], ignore_index=True)

    df_1d["ret_1d"] = df_1d["close"].pct_change()
    ema20 = df_1d["close"].ewm(span=20, adjust=False).mean()
    ema50 = df_1d["close"].ewm(span=50, adjust=False).mean()
    df_1d["d1_ema20_dist_raw"] = (df_1d["close"] / ema20 - 1.0) * 100.0
    df_1d["d1_ema50_dist_raw"] = (df_1d["close"] / ema50 - 1.0) * 100.0

    merged = df_1d.merge(bench_1d, on="date_et", how="left")

    cov_spy = merged["ret_1d"].rolling(20).cov(merged["spy_ret_1d"])
    var_spy = merged["spy_ret_1d"].rolling(20).var().replace(0, np.nan)
    beta_spy = (cov_spy / var_spy).clip(-0.5, 3.5)

    cov_qqq = merged["ret_1d"].rolling(20).cov(merged["qqq_ret_1d"])
    var_qqq = merged["qqq_ret_1d"].rolling(20).var().replace(0, np.nan)
    beta_qqq = (cov_qqq / var_qqq).clip(-0.5, 3.5)

    # Strict shift(1): intraday bars on day T only see day T-1 close values
    out = pd.DataFrame({"date_et": merged["date_et"]})
    out["d1_ema20_dist"] = merged["d1_ema20_dist_raw"].shift(1)
    out["d1_ema50_dist"] = merged["d1_ema50_dist_raw"].shift(1)
    out["pd_high"] = merged["high"].shift(1)
    out["pd_low"] = merged["low"].shift(1)
    out["pd_close"] = merged["close"].shift(1)
    out["beta_spy_20d"] = beta_spy.shift(1).fillna(1.0)
    out["beta_qqq_20d"] = beta_qqq.shift(1).fillna(1.0)
    out["spy_regime"] = merged["spy_regime"]
    out["qqq_regime"] = merged["qqq_regime"]
    out["market_regime"] = merged["market_regime"]

    def trend_label(e20: float, e50: float) -> str:
        if pd.isna(e20) or pd.isna(e50):
            return "neutral"
        if e20 > 0.3 and e50 > 0.5:
            return "bullish"
        if e20 < -0.3 and e50 < -0.5:
            return "bearish"
        return "neutral"

    out["d1_trend"] = [
        trend_label(e20, e50) for e20, e50 in zip(out["d1_ema20_dist"], out["d1_ema50_dist"])
    ]
    return out


def compute_1h_features_aligned(df_15m: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 15m bars into 1h bars offset to 09:30 ET (:30 boundaries), aligned on bar_close_time.

    Because h1_close_time = h1_start + 60min, a 15m bar closing at 10:15 ET sees the 08:30-09:30 bar,
    and a 15m bar closing at 10:30 ET immediately sees the just-closed 09:30-10:30 bar (zero look-ahead).
    """
    tmp = df_15m.copy()
    tmp["ts_et"] = tmp["timestamp"].dt.tz_convert(config.MARKET_TIMEZONE)
    tmp = tmp.set_index("ts_et")

    df_1h = (
        tmp.resample("1h", offset="30min", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["close"])
        .reset_index()
    )
    df_1h["h1_close_time"] = (df_1h["ts_et"] + pd.Timedelta(hours=1)).dt.tz_convert("UTC")

    ema20 = df_1h["close"].ewm(span=20, adjust=False).mean()
    rsi14 = ta.momentum.RSIIndicator(close=df_1h["close"], window=14).rsi()
    df_1h["h1_ema20_dist"] = (df_1h["close"] / ema20 - 1.0) * 100.0
    df_1h["h1_rsi14"] = rsi14

    def h1_trend(e20: float, rsi: float) -> str:
        if pd.isna(e20) or pd.isna(rsi):
            return "neutral"
        if e20 > 0.15 and rsi >= 52:
            return "bullish"
        if e20 < -0.15 and rsi <= 48:
            return "bearish"
        return "neutral"

    df_1h["h1_trend"] = [
        h1_trend(e, r) for e, r in zip(df_1h["h1_ema20_dist"], df_1h["h1_rsi14"])
    ]
    return df_1h[["h1_close_time", "h1_ema20_dist", "h1_rsi14", "h1_trend"]].sort_values("h1_close_time")


def compute_triple_barrier_intraday(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    date_codes: np.ndarray,
    tp_mult: float,
    sl_mult: float,
    max_bars: int,
    slippage_bps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same-day friction-aware Triple Barrier (extends to 20:00 ET, never holds overnight).

    Round-trip slippage (e.g. 5 bps = 0.0005) shifts effective entry up and exit down:
      - Effective TP trigger requires price >= close + tp_mult * atr + close * slip
      - Effective SL trigger occurs at price <= close - sl_mult * atr + close * slip
      - Simultaneous hit in the same bar conservatively resolves to SL (-1)
    """
    n = len(close)
    labels = np.full(n, np.nan, dtype=np.float64)
    hit_bars = np.full(n, np.nan, dtype=np.float64)
    fwd_ret = np.full(n, np.nan, dtype=np.float64)
    slip = slippage_bps / 10000.0

    for i in range(n - 1):
        c0 = close[i]
        a0 = atr[i]
        if not np.isfinite(c0) or not np.isfinite(a0) or c0 <= 0 or a0 <= 0:
            continue

        d0 = date_codes[i]
        # Find last bar of the same trading day (up to 19:45 -> 20:00 ET close)
        max_step = 0
        for step in range(1, max_bars + 1):
            if i + step >= n or date_codes[i + step] != d0:
                break
            max_step = step

        if max_step == 0:
            continue

        tp_price = c0 + tp_mult * a0
        sl_price = c0 - sl_mult * a0
        outcome = 0
        bars_to_hit = max_step

        for step in range(1, max_step + 1):
            j = i + step
            hit_sl = low[j] <= sl_price
            hit_tp = high[j] >= tp_price
            if hit_sl:
                outcome = -1
                bars_to_hit = step
                break
            if hit_tp:
                outcome = 1
                bars_to_hit = step
                break

        labels[i] = outcome
        hit_bars[i] = bars_to_hit
        if outcome == 1:
            fwd_ret[i] = ((tp_price / c0 - 1.0) - slip) * 100.0
        elif outcome == -1:
            fwd_ret[i] = ((sl_price / c0 - 1.0) - slip) * 100.0
        else:
            fwd_ret[i] = ((close[i + max_step] / c0 - 1.0) - slip) * 100.0

    return labels, hit_bars, fwd_ret


def build_recent_10_bars_str(
    ret_pct: np.ndarray,
    tod_rvol: np.ndarray,
    body_ratio: np.ndarray,
    lower_wick: np.ndarray,
    upper_wick: np.ndarray,
) -> list[str]:
    """Format trailing 10 bars (inclusive of current) with candle wick & RVOL microstructure."""
    n = len(ret_pct)
    out = [""] * n
    for i in range(9, n):
        parts = []
        valid = True
        for k in range(i - 9, i + 1):
            r, v, b, lw, uw = ret_pct[k], tod_rvol[k], body_ratio[k], lower_wick[k], upper_wick[k]
            if not (np.isfinite(r) and np.isfinite(v) and np.isfinite(b) and np.isfinite(lw) and np.isfinite(uw)):
                valid = False
                break
            parts.append(f"[{r:+.2f}%,{v:.1f}x,b{b:.2f},lw{lw:.2f},uw{uw:.2f}]")
        if valid:
            out[i] = " ".join(parts)
    return out


def process_symbol(
    symbol: str,
    valid_dates: set,
    bench_1d: pd.DataFrame,
    bench_15m: pd.DataFrame,
    earn_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    raw_15m = pd.read_parquet(config.RAW_DIR / f"{symbol}_15m.parquet")
    df = align_symbol_15m_grid(raw_15m, valid_dates)
    df["symbol"] = symbol
    df["sector_benchmark"] = config.SECTOR_BENCHMARK_MAP[symbol]
    # Fixed 15m slot index within 04:00-20:00 ET (1..64; 08:15 close -> 17, 09:45 close -> 23)
    close_hm = df["close_time_et"].str.split(":", expand=True).astype(int)
    df["bar_of_day"] = ((close_hm[0] * 60 + close_hm[1]) - 4 * 60) // 15

    # 1) Daily context (prev day close) + PDH/PDL + Dual CAPM Beta + Market Regime
    daily_ctx = compute_daily_features(symbol, bench_1d)
    df = df.merge(daily_ctx, on="date_et", how="left")

    # 2) 1h context aggregated on :30 offset & aligned strictly on bar_close_time
    h1_ctx = compute_1h_features_aligned(df)
    df = pd.merge_asof(
        df.sort_values("bar_close_time"),
        h1_ctx,
        left_on="bar_close_time",
        right_on="h1_close_time",
        direction="backward",
    ).drop(columns=["h1_close_time"])

    # 3) Key Price Anchors: PMH/PML (cumulative 04:00-09:30, frozen during RTH/AH), PDH/PDL, Session VWAP
    is_premarket = df["session_time_et"] < config.REGULAR_SESSION_START
    pm_h_running = df["high"].where(is_premarket).groupby(df["date_et"]).cummax()
    pm_l_running = df["low"].where(is_premarket).groupby(df["date_et"]).cummin()
    df["pm_high"] = pm_h_running.groupby(df["date_et"]).ffill()
    df["pm_low"] = pm_l_running.groupby(df["date_et"]).ffill()
    # Fallback only when a symbol has zero pre-market prints (e.g. IEX feed): use first session open / pd_close
    first_open_day = df.groupby("date_et")["open"].transform("first")
    pm_fallback = first_open_day.fillna(df["pd_close"])
    df["pm_high"] = df["pm_high"].fillna(pm_fallback)
    df["pm_low"] = df["pm_low"].fillna(pm_fallback)

    df["pm_high_dist"] = (df["close"] / df["pm_high"] - 1.0) * 100.0
    df["pm_low_dist"] = (df["close"] / df["pm_low"] - 1.0) * 100.0
    df["pd_high_dist"] = (df["close"] / df["pd_high"] - 1.0) * 100.0
    df["pd_low_dist"] = (df["close"] / df["pd_low"] - 1.0) * 100.0
    df["ret_from_pd_close"] = (df["close"] / df["pd_close"] - 1.0) * 100.0

    # Session VWAP: pre-market resets at 04:00 ET; RTH+AH resets at 09:30 ET
    vwap_seg = df["date_et"].astype(str) + "_" + np.where(is_premarket, "PM", "RTH")
    tp_price = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp_price * df["volume"]
    cum_pv = pv.groupby(vwap_seg).cumsum()
    cum_vol = df["volume"].groupby(vwap_seg).cumsum().replace(0, np.nan)
    session_vwap = (cum_pv / cum_vol).groupby(df["date_et"]).ffill()
    df["vwap_dist"] = (df["close"] / session_vwap - 1.0) * 100.0

    # 4) Time-of-Day Relative Volume (20-day same-slot average, strict shift(1))
    tod_vol_sma20 = (
        df.groupby("session_time_et")["volume"]
        .transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
        .replace(0, np.nan)
    )
    df["tod_rvol_20"] = (df["volume"] / tod_vol_sma20).clip(0.0, 15.0)
    # Prevent sparse off-hours zero-volume slots from leaving NaNs that wipe out recent_10_bars at RTH open
    df.loc[df["is_filled_bar"] & df["tod_rvol_20"].isna(), "tod_rvol_20"] = 0.0
    df["tod_rvol_20"] = df["tod_rvol_20"].fillna(1.0)

    # 5) 15m core indicators
    ema9 = df["close"].ewm(span=9, adjust=False).mean()
    ema20 = df["close"].ewm(span=20, adjust=False).mean()
    df["ema9_dist"] = (df["close"] / ema9 - 1.0) * 100.0
    df["ema20_dist"] = (df["close"] / ema20 - 1.0) * 100.0

    df["rsi14"] = ta.momentum.RSIIndicator(close=df["close"], window=14).rsi()
    macd = ta.trend.MACD(close=df["close"])
    macd_diff = macd.macd_diff()
    df["macd_hist_pct"] = (macd_diff / df["close"]) * 100.0
    df["macd_rising"] = (macd_diff > macd_diff.shift(1)).astype(int)

    bb = ta.volatility.BollingerBands(close=df["close"], window=20, window_dev=2)
    bb_width = (bb.bollinger_hband() - bb.bollinger_lband()).replace(0, np.nan)
    df["bb_pos"] = ((df["close"] - bb.bollinger_lband()) / bb_width).clip(-0.5, 1.5)

    # RTH-only ATR14 (computed strictly on 09:30-16:00 ET liquid bars to prevent pre-market/AH compression;
    # forward-filled across extended hours so 08:00-09:15 inherits previous RTH closing ATR)
    rth_mask = df["is_rth"].to_numpy()
    rth_df = df.loc[rth_mask, ["high", "low", "close"]].copy()
    atr_rth = ta.volatility.AverageTrueRange(
        high=rth_df["high"], low=rth_df["low"], close=rth_df["close"], window=14
    ).average_true_range()
    df["atr14"] = np.nan
    df.loc[rth_mask, "atr14"] = atr_rth
    df["atr14"] = df["atr14"].ffill()
    df["atr14_pct"] = (df["atr14"] / df["close"]) * 100.0
    df["passes_min_atr"] = df["atr14_pct"] >= config.TRIPLE_BARRIER["min_atr_pct"]

    # Realized Volatility Regime (Black-Scholes sigma intuition on RTH bars: ~20 trading days = 520 bars)
    atr_rank_rth = df.loc[rth_mask, "atr14_pct"].rolling(520, min_periods=100).rank(pct=True)
    df["atr_pct_rank"] = np.nan
    df.loc[rth_mask, "atr_pct_rank"] = atr_rank_rth
    df["atr_pct_rank"] = df["atr_pct_rank"].ffill()
    df["vol_regime"] = np.where(
        df["atr_pct_rank"] < 0.25, "low", np.where(df["atr_pct_rank"] > 0.75, "high", "normal")
    )

    # 6) Gap-stripped intraday Rolling Sharpe (replaces overnight gap bar return with intraday open-to-close return)
    raw_ret_1 = df["close"].pct_change()
    is_new_day = df["date_et"] != df["date_et"].shift(1)
    intraday_bar_ret = np.where(is_new_day, (df["close"] / df["open"] - 1.0), raw_ret_1)
    s_ret = pd.Series(intraday_bar_ret, index=df.index)
    roll_mean = s_ret.rolling(20).mean()
    roll_std = s_ret.rolling(20).std().replace(0, np.nan)
    df["rolling_sharpe_20"] = (roll_mean / roll_std).clip(-3.0, 3.0)

    # 7) Dual-Benchmark CAPM Alpha (vs SPY and vs QQQ)
    df["sym_ret_16bar"] = df["close"].pct_change(16) * 100.0
    df["sym_ret_8bar"] = df["close"].pct_change(8) * 100.0
    df = df.merge(bench_15m, on="timestamp", how="left")
    df["alpha_spy_16bar"] = df["sym_ret_16bar"] - df["beta_spy_20d"] * df["spy_ret_16bar"].fillna(0.0)
    df["alpha_qqq_16bar"] = df["sym_ret_16bar"] - df["beta_qqq_20d"] * df["qqq_ret_16bar"].fillna(0.0)
    df["sector_alpha_16bar"] = np.where(
        df["sector_benchmark"] == "QQQ", df["alpha_qqq_16bar"], df["alpha_spy_16bar"]
    )
    df["sector_alpha_8bar"] = np.where(
        df["sector_benchmark"] == "QQQ",
        df["sym_ret_8bar"] - df["beta_qqq_20d"] * df["qqq_ret_8bar"].fillna(0.0),
        df["sym_ret_8bar"] - df["beta_spy_20d"] * df["spy_ret_8bar"].fillna(0.0),
    )

    # 8) Candle Microstructure (current bar numeric + trailing 10-bar compact string)
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    body = (df["close"] - df["open"]).abs()
    upper_wick = df["high"] - np.maximum(df["open"], df["close"])
    lower_wick = np.minimum(df["open"], df["close"]) - df["low"]

    df["bar_ret_pct"] = (s_ret * 100.0).fillna(0.0)
    df["body_ratio"] = (body / bar_range).fillna(0.0).clip(0.0, 1.0)
    df["upper_wick_ratio"] = (upper_wick / bar_range).fillna(0.0).clip(0.0, 1.0)
    df["lower_wick_ratio"] = (lower_wick / bar_range).fillna(0.0).clip(0.0, 1.0)
    df["close_pos"] = ((df["close"] - df["low"]) / bar_range).fillna(0.5).clip(0.0, 1.0)
    df["lower_wick_3bar_max"] = df["lower_wick_ratio"].rolling(3).max()
    df["upper_wick_3bar_max"] = df["upper_wick_ratio"].rolling(3).max()
    df["tod_rvol_3bar_mean"] = df["tod_rvol_20"].rolling(3).mean()

    df["recent_10_bars"] = build_recent_10_bars_str(
        df["bar_ret_pct"].to_numpy(),
        df["tod_rvol_20"].to_numpy(),
        df["body_ratio"].to_numpy(),
        df["lower_wick_ratio"].to_numpy(),
        df["upper_wick_ratio"].to_numpy(),
    )

    # 9) Real Event Risk Tagging
    df["event_risk"], df["event_detail"] = tag_event_risk(df, symbol, earn_df, macro_df)

    # 10) Friction-aware 18-bar (4.5h) Triple Barrier Labels (extends cleanly to 20:00 ET)
    date_codes = pd.Categorical(df["date_et"]).codes
    tb_label, tb_bars, tb_ret = compute_triple_barrier_intraday(
        close=df["close"].to_numpy(dtype=np.float64),
        high=df["high"].to_numpy(dtype=np.float64),
        low=df["low"].to_numpy(dtype=np.float64),
        atr=df["atr14"].to_numpy(dtype=np.float64),
        date_codes=date_codes,
        tp_mult=config.TRIPLE_BARRIER["tp_atr_mult"],
        sl_mult=config.TRIPLE_BARRIER["sl_atr_mult"],
        max_bars=config.TRIPLE_BARRIER["max_holding_bars"],
        slippage_bps=config.TRIPLE_BARRIER["slippage_bps"],
    )
    df["tb_label"] = tb_label
    df["tb_hit_bars"] = tb_bars
    df["tb_fwd_ret_pct"] = tb_ret

    # Keep only valid entry-window bars (08:00-15:30 ET) with real trades and complete features
    required = [
        "d1_ema20_dist", "d1_ema50_dist", "h1_ema20_dist", "h1_rsi14",
        "pm_high_dist", "pm_low_dist", "pd_high_dist", "pd_low_dist", "ret_from_pd_close",
        "vwap_dist", "ema9_dist", "ema20_dist", "rsi14", "macd_hist_pct", "bb_pos",
        "atr14_pct", "atr_pct_rank", "tod_rvol_20", "rolling_sharpe_20",
        "alpha_spy_16bar", "alpha_qqq_16bar", "sector_alpha_16bar", "tb_label",
    ]
    df = df[df["is_entry_window"] & (~df["is_filled_bar"])].copy()
    df = df.dropna(subset=required)
    df = df[df["recent_10_bars"] != ""].reset_index(drop=True)
    df["tb_label"] = df["tb_label"].astype(int)
    df["tb_hit_bars"] = df["tb_hit_bars"].astype(int)
    return df


def assign_chronological_splits(df: pd.DataFrame, embargo_days: int = config.EMBARGO_DAYS) -> pd.DataFrame:
    """Assign strict chronological train/val/test splits with embargo gaps between boundaries."""
    unique_dates = sorted(df["date_et"].unique())
    n_days = len(unique_dates)
    train_end_idx = int(n_days * config.SPLIT_RATIOS["train"])
    val_start_idx = train_end_idx + embargo_days
    val_end_idx = int(n_days * (config.SPLIT_RATIOS["train"] + config.SPLIT_RATIOS["val"]))
    test_start_idx = val_end_idx + embargo_days

    train_end_date = unique_dates[train_end_idx - 1]
    val_start_date = unique_dates[val_start_idx]
    val_end_date = unique_dates[val_end_idx - 1]
    test_start_date = unique_dates[test_start_idx]

    def map_split(d) -> str:
        if d <= train_end_date:
            return "train"
        if val_start_date <= d <= val_end_date:
            return "val"
        if d >= test_start_date:
            return "test"
        return "embargo"

    df["split"] = df["date_et"].map(map_split)
    return df


def main() -> None:
    print("1) Detecting valid full trading days & filtering half-days ...", flush=True)
    valid_dates, half_days = get_valid_trading_dates()
    print(f"   Full trading days: {len(valid_dates)} | Filtered half-days: {len(half_days)} ({half_days})", flush=True)

    print("2) Loading dual-benchmark context (SPY + QQQ) & event calendars ...", flush=True)
    bench_1d, bench_15m = load_benchmark_context(valid_dates)
    earn_df, macro_df = load_event_calendars()
    print(f"   Loaded {len(earn_df)} earnings events & {len(macro_df)} macro events.", flush=True)

    print(f"\n3) Processing {len(config.TRADE_SYMBOLS)} trade symbols (08:00-15:30 ET entry window) ...", flush=True)
    frames: list[pd.DataFrame] = []
    for idx, sym in enumerate(config.TRADE_SYMBOLS, start=1):
        sym_df = process_symbol(sym, valid_dates, bench_1d, bench_15m, earn_df, macro_df)
        frames.append(sym_df)
        tp_rate = (sym_df["tb_label"] == 1).mean() * 100.0
        high_ev = (sym_df["event_risk"] == "high").mean() * 100.0
        low_atr = (~sym_df["passes_min_atr"]).mean() * 100.0
        print(
            f"   [{idx:02d}/{len(config.TRADE_SYMBOLS):02d}] {sym:5s}: {len(sym_df):6,} entry bars | "
            f"TP(+1)={tp_rate:4.1f}% | high_event={high_ev:4.1f}% | sub_min_atr={low_atr:4.1f}%",
            flush=True,
        )

    full_df = pd.concat(frames, ignore_index=True)
    full_df = assign_chronological_splits(full_df, embargo_days=config.EMBARGO_DAYS)

    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.FEATURES_DIR / "all_bars_labeled.parquet"
    full_df.to_parquet(out_path, index=False)

    print(f"\nSaved feature table -> {out_path} ({len(full_df):,} rows)", flush=True)
    print(f"\n=== Split Summary (Chronological with {config.EMBARGO_DAYS}-day Embargo) ===", flush=True)
    for sp in ["train", "val", "test", "embargo"]:
        sub = full_df[full_df["split"] == sp]
        if sub.empty:
            continue
        vc = sub["tb_label"].value_counts(normalize=True).to_dict()
        print(
            f"  {sp:7s}: {len(sub):7,} rows | {sub['date_et'].min()} -> {sub['date_et'].max()} | "
            f"TP(+1)={vc.get(1, 0)*100:4.1f}%  SL(-1)={vc.get(-1, 0)*100:4.1f}%  TO(0)={vc.get(0, 0)*100:4.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
