"""Verify Alpaca Paper Trading account and Historical Market Data connectivity."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Ensure quant/ is on sys.path when running as a standalone script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient

import config


def check_credentials() -> None:
    if (
        not config.APCA_API_KEY_ID
        or not config.APCA_API_SECRET_KEY
        or "your_paper_api_key" in config.APCA_API_KEY_ID
    ):
        raise SystemExit(
            "Missing Alpaca API credentials.\n"
            f"Please copy {config.PROJECT_ROOT / '.env.example'} to "
            f"{config.PROJECT_ROOT / '.env'} and fill in your Paper API keys."
        )


def resolve_feed(feed_name: str) -> DataFeed:
    return DataFeed.SIP if feed_name.lower() == "sip" else DataFeed.IEX


def main() -> None:
    check_credentials()

    print("1) Checking Alpaca Trading API ...")
    trading_client = TradingClient(
        api_key=config.APCA_API_KEY_ID,
        secret_key=config.APCA_API_SECRET_KEY,
        paper=config.APCA_PAPER,
    )
    account = trading_client.get_account()
    print(f"   Mode         : {'PAPER' if config.APCA_PAPER else 'LIVE'}")
    print(f"   Status       : {account.status}")
    print(f"   Equity       : ${float(account.equity):,.2f}")
    print(f"   Cash         : ${float(account.cash):,.2f}")
    print(f"   Buying Power : ${float(account.buying_power):,.2f}")

    print("\n2) Checking Historical Market Data API (MU & NVDA 15m bars) ...")
    data_client = StockHistoricalDataClient(
        api_key=config.APCA_API_KEY_ID,
        secret_key=config.APCA_API_SECRET_KEY,
    )
    end = datetime.now(timezone.utc) - timedelta(days=1)
    start = end - timedelta(days=7)

    req = StockBarsRequest(
        symbol_or_symbols=["MU", "NVDA"],
        timeframe=TimeFrame(15, TimeFrameUnit.Minute),
        start=start,
        end=end,
        adjustment=Adjustment.ALL,
        feed=resolve_feed(config.ALPACA_DATA_FEED),
    )
    bars = data_client.get_stock_bars(req).df
    if bars.empty:
        print("   Warning: No bars returned (check market holiday window or data feed).")
        return

    for sym in ["MU", "NVDA"]:
        if sym in bars.index.get_level_values(0):
            sub = bars.loc[sym].tail(3)
            print(f"\n   Latest 3 bars for {sym} (feed={config.ALPACA_DATA_FEED}):")
            print(sub[["open", "high", "low", "close", "volume"]].to_string())

    print("\nAll Alpaca checks passed!")


if __name__ == "__main__":
    main()
