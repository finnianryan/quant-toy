"""Stage 1.2: Build 3-year real earnings calendar (15 trade symbols) and US macro event calendar.

Outputs:
    quant/data/events/earnings_calendar.parquet
    quant/data/events/macro_calendar.parquet
    quant/data/events/events_summary.json
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# Official Federal Reserve FOMC rate decision dates (14:00 ET statement, 14:30 ET presser)
FOMC_DATES: list[str] = [
    # 2023
    "2023-12-13",
    # 2024
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
    "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    # 2025
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    # 2026
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
]

# Official BLS CPI release dates (08:30 ET)
CPI_DATES: list[str] = [
    # 2023
    "2023-12-12",
    # 2024
    "2024-01-11", "2024-02-13", "2024-03-12", "2024-04-10",
    "2024-05-15", "2024-06-12", "2024-07-11", "2024-08-14",
    "2024-09-11", "2024-10-10", "2024-11-13", "2024-12-11",
    # 2025
    "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10",
    "2025-05-13", "2025-06-11", "2025-07-15", "2025-08-12",
    "2025-09-11", "2025-10-15", "2025-11-13", "2025-12-10",
    # 2026
    "2026-01-13", "2026-02-11", "2026-03-11", "2026-04-10",
    "2026-05-12", "2026-06-10", "2026-07-14", "2026-08-12",
    "2026-09-11", "2026-10-14", "2026-11-12", "2026-12-10",
]

# US Federal holidays that can shift NFP off the first Friday
NFP_HOLIDAY_OVERRIDES: dict[tuple[int, int], str] = {
    (2025, 7): "2025-07-03",  # July 4th (Friday) -> Thursday July 3
    (2026, 7): "2026-07-02",  # July 3rd observed -> Thursday July 2
}


def generate_nfp_dates(start_year: int = 2023, end_year: int = 2026) -> list[str]:
    """Generate BLS Employment Situation (NFP) release dates (first Friday of each month, 08:30 ET)."""
    out: list[str] = []
    for yr in range(start_year, end_year + 1):
        for mo in range(1, 13):
            if yr == 2023 and mo < 12:
                continue
            if (yr, mo) in NFP_HOLIDAY_OVERRIDES:
                out.append(NFP_HOLIDAY_OVERRIDES[(yr, mo)])
                continue
            d = date(yr, mo, 1)
            # Friday is weekday() == 4
            days_until_fri = (4 - d.weekday()) % 7
            first_fri = d + timedelta(days=days_until_fri)
            # If Jan 1 is Friday (rare), NFP shifts to Jan 8
            if mo == 1 and first_fri.day == 1:
                first_fri = first_fri + timedelta(days=7)
            out.append(first_fri.isoformat())
    return out


def build_macro_calendar() -> pd.DataFrame:
    """Assemble FOMC, CPI, and NFP release timestamps in America/New_York."""
    rows: list[dict[str, Any]] = []
    for d in FOMC_DATES:
        ts_et = pd.Timestamp(f"{d} 14:00:00", tz=config.MARKET_TIMEZONE)
        rows.append(
            {
                "event_type": "FOMC",
                "event_date_et": ts_et.date(),
                "event_ts_et": ts_et,
                "risk_start_et": "09:30",
                "risk_end_et": "15:30",
                "severity": "high",
            }
        )
    for d in CPI_DATES:
        ts_et = pd.Timestamp(f"{d} 08:30:00", tz=config.MARKET_TIMEZONE)
        rows.append(
            {
                "event_type": "CPI",
                "event_date_et": ts_et.date(),
                "event_ts_et": ts_et,
                "risk_start_et": "04:00",
                "risk_end_et": "09:45",
                "severity": "high",
            }
        )
    for d in generate_nfp_dates(2023, 2026):
        ts_et = pd.Timestamp(f"{d} 08:30:00", tz=config.MARKET_TIMEZONE)
        rows.append(
            {
                "event_type": "NFP",
                "event_date_et": ts_et.date(),
                "event_ts_et": ts_et,
                "risk_start_et": "04:00",
                "risk_end_et": "09:45",
                "severity": "high",
            }
        )
    df = pd.DataFrame(rows).sort_values(["event_ts_et", "event_type"]).reset_index(drop=True)
    df["event_ts_utc"] = df["event_ts_et"].dt.tz_convert("UTC")
    return df


def classify_earnings_session(ts_et: pd.Timestamp) -> str:
    hm = ts_et.strftime("%H:%M")
    if hm < config.REGULAR_SESSION_START:
        return "BMO"
    if hm >= config.REGULAR_SESSION_END:
        return "AMC"
    return "INTRADAY"


def fetch_symbol_earnings(symbol: str, start_date: str = "2023-11-01", end_date: str = "2027-01-31") -> pd.DataFrame:
    """Fetch historical & upcoming earnings release timestamps via yfinance."""
    ticker = yf.Ticker(symbol)
    ed = ticker.get_earnings_dates(limit=24)
    if ed is None or ed.empty:
        return pd.DataFrame()

    df = ed.reset_index()
    ts_col = df.columns[0]
    ts = pd.to_datetime(df[ts_col], utc=True).dt.tz_convert(config.MARKET_TIMEZONE)

    out = pd.DataFrame(
        {
            "symbol": symbol,
            "earnings_ts_et": ts,
            "earnings_ts_utc": ts.dt.tz_convert("UTC"),
            "earnings_date_et": ts.dt.date,
            "session": [classify_earnings_session(t) for t in ts],
            "eps_estimate": pd.to_numeric(df.get("EPS Estimate"), errors="coerce"),
            "reported_eps": pd.to_numeric(df.get("Reported EPS"), errors="coerce"),
            "surprise_pct": pd.to_numeric(df.get("Surprise(%)"), errors="coerce"),
        }
    )

    lo = pd.Timestamp(start_date, tz=config.MARKET_TIMEZONE).date()
    hi = pd.Timestamp(end_date, tz=config.MARKET_TIMEZONE).date()
    out = out[(out["earnings_date_et"] >= lo) & (out["earnings_date_et"] <= hi)]
    out = out.drop_duplicates(subset=["symbol", "earnings_date_et"]).sort_values("earnings_ts_et")
    return out.reset_index(drop=True)


def main() -> None:
    config.EVENTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Building US macro event calendar (FOMC / CPI / NFP) ...", flush=True)
    macro_df = build_macro_calendar()
    macro_path = config.EVENTS_DIR / "macro_calendar.parquet"
    macro_df.to_parquet(macro_path, index=False)
    print(
        f"   Saved {len(macro_df)} macro events -> {macro_path} "
        f"({macro_df['event_type'].value_counts().to_dict()})",
        flush=True,
    )

    print(f"\n2) Fetching 3-year earnings dates for {len(config.TRADE_SYMBOLS)} trade symbols ...", flush=True)
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    per_symbol_counts: dict[str, int] = {}

    for idx, sym in enumerate(config.TRADE_SYMBOLS, start=1):
        try:
            sdf = fetch_symbol_earnings(sym)
            if sdf.empty:
                print(f"   [{idx:02d}/{len(config.TRADE_SYMBOLS):02d}] {sym:5s}: WARNING 0 earnings rows", flush=True)
                missing.append(sym)
                per_symbol_counts[sym] = 0
            else:
                frames.append(sdf)
                per_symbol_counts[sym] = len(sdf)
                sess_counts = sdf["session"].value_counts().to_dict()
                print(
                    f"   [{idx:02d}/{len(config.TRADE_SYMBOLS):02d}] {sym:5s}: {len(sdf):2d} events "
                    f"({sdf['earnings_date_et'].min()} -> {sdf['earnings_date_et'].max()}) | {sess_counts}",
                    flush=True,
                )
        except Exception as exc:
            print(f"   [{idx:02d}/{len(config.TRADE_SYMBOLS):02d}] {sym:5s}: ERROR {exc}", flush=True)
            missing.append(sym)
            per_symbol_counts[sym] = 0
        time.sleep(0.2)

    if frames:
        earn_df = pd.concat(frames, ignore_index=True)
    else:
        earn_df = pd.DataFrame(
            columns=[
                "symbol", "earnings_ts_et", "earnings_ts_utc", "earnings_date_et",
                "session", "eps_estimate", "reported_eps", "surprise_pct",
            ]
        )

    earn_path = config.EVENTS_DIR / "earnings_calendar.parquet"
    earn_df.to_parquet(earn_path, index=False)

    summary = {
        "macro_total": int(len(macro_df)),
        "macro_by_type": {k: int(v) for k, v in macro_df["event_type"].value_counts().to_dict().items()},
        "earnings_total": int(len(earn_df)),
        "earnings_by_symbol": per_symbol_counts,
        "missing_symbols": missing,
    }
    summary_path = config.EVENTS_DIR / "events_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(earn_df)} earnings events -> {earn_path}", flush=True)
    print(f"Saved summary -> {summary_path}", flush=True)
    if missing:
        print(f"WARNING: missing earnings for {missing}", flush=True)


if __name__ == "__main__":
    main()
