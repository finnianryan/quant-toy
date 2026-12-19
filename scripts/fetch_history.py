"""Stage 1: Download 3-year historical 15m (04:00-20:00 ET) and 1d US equity bars from Alpaca SIP."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

# Ensure quant/ is on sys.path when running as a standalone script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

import config

KEEP_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "vwap", "trade_count"]


def resolve_feed(feed_name: str) -> DataFeed:
    return DataFeed.SIP if feed_name.lower() == "sip" else DataFeed.IEX


def filter_extended_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Keep full extended US equity session bars (04:00 <= ET time < 20:00, 16h/day)."""
    et_ts = df["timestamp"].dt.tz_convert(config.MARKET_TIMEZONE)
    time_str = et_ts.dt.strftime("%H:%M")
    mask = (time_str >= config.EXTENDED_SESSION_START) & (time_str < config.EXTENDED_SESSION_END)
    return df.loc[mask].copy()


def clean_bars_df(raw_df: pd.DataFrame, symbol: str, is_intraday: bool) -> pd.DataFrame:
    """Normalize MultiIndex Alpaca bar output into a clean single-symbol DataFrame."""
    if raw_df.empty:
        return pd.DataFrame(columns=KEEP_COLUMNS)

    if isinstance(raw_df.index, pd.MultiIndex):
        if symbol not in raw_df.index.get_level_values(0):
            return pd.DataFrame(columns=KEEP_COLUMNS)
        df = raw_df.loc[symbol].reset_index()
    else:
        df = raw_df.reset_index()

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")

    if is_intraday:
        df = filter_extended_hours(df)

    for col in KEEP_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[KEEP_COLUMNS].dropna(subset=["open", "high", "low", "close"])
    return df.reset_index(drop=True)


def fetch_chunked_bars(
    client: StockHistoricalDataClient,
    symbol: str,
    timeframe: TimeFrame,
    is_intraday: bool,
    start: datetime,
    end: datetime,
    feed: DataFeed,
    chunk_days: int = 365,
) -> pd.DataFrame:
    """Fetch bars in date chunks to keep SIP extended-hours responses reliable."""
    if not is_intraday:
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=timeframe,
            start=start,
            end=end,
            adjustment=Adjustment.ALL,
            feed=feed,
        )
        barset = client.get_stock_bars(req)
        return clean_bars_df(barset.df, symbol=symbol, is_intraday=False)

    frames: list[pd.DataFrame] = []
    cur_start = start
    while cur_start < end:
        cur_end = min(cur_start + timedelta(days=chunk_days), end)
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=timeframe,
            start=cur_start,
            end=cur_end,
            adjustment=Adjustment.ALL,
            feed=feed,
        )
        barset = client.get_stock_bars(req)
        chunk_df = clean_bars_df(barset.df, symbol=symbol, is_intraday=True)
        if not chunk_df.empty:
            frames.append(chunk_df)
        cur_start = cur_end
        time.sleep(0.15)

    if not frames:
        return pd.DataFrame(columns=KEEP_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return out


def fetch_symbol_timeframe(
    client: StockHistoricalDataClient,
    symbol: str,
    timeframe: TimeFrame,
    tf_label: str,
    start: datetime,
    end: datetime,
    feed: DataFeed,
    force: bool,
) -> tuple[bool, int]:
    """Fetch and persist one symbol + timeframe pair as Parquet."""
    out_path = config.RAW_DIR / f"{symbol}_{tf_label}.parquet"
    if out_path.exists() and not force:
        existing = pd.read_parquet(out_path)
        if len(existing) > 0:
            print(f"  [skip] {symbol} {tf_label}: already exists ({len(existing):,} rows)")
            return True, len(existing)

    is_intraday = tf_label == "15m"
    df = fetch_chunked_bars(
        client=client,
        symbol=symbol,
        timeframe=timeframe,
        is_intraday=is_intraday,
        start=start,
        end=end,
        feed=feed,
    )

    if df.empty:
        print(f"  [warn] {symbol} {tf_label}: 0 rows returned")
        return False, 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    ts_min = df["timestamp"].iloc[0].strftime("%Y-%m-%d")
    ts_max = df["timestamp"].iloc[-1].strftime("%Y-%m-%d")
    extra = ""
    if is_intraday:
        et_times = df["timestamp"].dt.tz_convert(config.MARKET_TIMEZONE).dt.strftime("%H:%M")
        extra = f" | ET {et_times.min()}..{et_times.max()}"
    print(f"  [ok]   {symbol} {tf_label}: {len(df):,} rows ({ts_min} -> {ts_max}){extra}")
    return True, len(df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch historical 15m (04:00-20:00 ET) and 1d bars from Alpaca.")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=config.SYMBOLS,
        help="Ticker symbols to download (default: config.SYMBOLS)",
    )
    parser.add_argument(
        "--years",
        type=float,
        default=config.HISTORY_YEARS,
        help="Years of history to pull back from yesterday (default: 3)",
    )
    parser.add_argument(
        "--feed",
        choices=["iex", "sip"],
        default="sip",
        help="Alpaca market data feed (default: sip)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing Parquet files",
    )
    args = parser.parse_args()

    if not config.APCA_API_KEY_ID or not config.APCA_API_SECRET_KEY:
        raise SystemExit(
            f"Missing Alpaca credentials. Please configure {config.PROJECT_ROOT / '.env'} first."
        )

    client = StockHistoricalDataClient(
        api_key=config.APCA_API_KEY_ID,
        secret_key=config.APCA_API_SECRET_KEY,
    )
    feed = resolve_feed(args.feed)

    # End 1 day before now to avoid free-tier real-time 15-min SIP boundary restrictions
    end = datetime.now(timezone.utc) - timedelta(days=1)
    start_15m = end - timedelta(days=int(args.years * 365))
    # Pull extra 120 days for 1d so EMA50/Beta warm-up has no NaNs at start_15m
    start_1d = start_15m - timedelta(days=120)

    print(
        f"Fetching {len(args.symbols)} symbols | feed={args.feed} | years={args.years} | "
        f"window={config.EXTENDED_SESSION_START}-{config.EXTENDED_SESSION_END} ET"
    )
    print(f"15m window: {start_15m.date()} -> {end.date()}")
    print(f"1d  window: {start_1d.date()} -> {end.date()}\n")

    failures: list[str] = []
    total_15m_rows = 0

    for idx, sym in enumerate(args.symbols, start=1):
        sym = sym.upper()
        print(f"[{idx:02d}/{len(args.symbols):02d}] {sym}")
        try:
            ok_15m, rows_15m = fetch_symbol_timeframe(
                client=client,
                symbol=sym,
                timeframe=TimeFrame(15, TimeFrameUnit.Minute),
                tf_label="15m",
                start=start_15m,
                end=end,
                feed=feed,
                force=args.force,
            )
            ok_1d, _ = fetch_symbol_timeframe(
                client=client,
                symbol=sym,
                timeframe=TimeFrame.Day,
                tf_label="1d",
                start=start_1d,
                end=end,
                feed=feed,
                force=args.force,
            )
            total_15m_rows += rows_15m
            if not (ok_15m and ok_1d):
                failures.append(sym)
        except Exception as exc:
            print(f"  [err]  {sym}: {exc}")
            failures.append(sym)

        time.sleep(0.25)

    print("\n=== Fetch Summary ===")
    print(f"Symbols processed : {len(args.symbols)}")
    print(f"Total 15m rows    : {total_15m_rows:,}")
    print(f"Output directory  : {config.RAW_DIR}")
    if failures:
        print(f"Partial/failed    : {', '.join(failures)}")
        raise SystemExit(1)
    print("All symbols fetched cleanly!")


if __name__ == "__main__":
    main()
