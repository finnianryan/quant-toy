"""Central configuration for the Quant Toy (US Equity 15m Quant Decision System) project."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EVENTS_DIR = DATA_DIR / "events"
FEATURES_DIR = DATA_DIR / "features"
CALIBRATION_DIR = DATA_DIR / "calibration"
PROCESSED_DIR = DATA_DIR / "processed"
LOGS_DIR = PROJECT_ROOT / "logs"

# Load local .env if present
load_dotenv(PROJECT_ROOT / ".env")

# Alpaca API settings (read from environment / .env)
APCA_API_KEY_ID = os.getenv("APCA_API_KEY_ID", "").strip()
APCA_API_SECRET_KEY = os.getenv("APCA_API_SECRET_KEY", "").strip()
APCA_PAPER = os.getenv("APCA_PAPER", "true").lower() == "true"
# Default to SIP consolidated market feed for full extended-hours & accurate volume
ALPACA_DATA_FEED = os.getenv("ALPACA_DATA_FEED", "sip").strip().lower()

# Universe separation:
# - BENCHMARK_SYMBOLS: market/sector benchmarks only (never traded directly)
# - TRADE_SYMBOLS: 15 liquid US leaders eligible for long-only signals
BENCHMARK_SYMBOLS: list[str] = [
    "SPY",
    "QQQ",
]

TRADE_SYMBOLS: list[str] = [
    # Tech & Semiconductors (NASDAQ-100 / QQQ-tilted)
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "META",
    "GOOGL",
    "AMD",
    "AVGO",
    "MU",
    "TSLA",
    # Finance, Consumer, Healthcare, Energy
    "JPM",
    "COST",
    "WMT",
    "LLY",
    "XOM",
]

# Full universe for historical data download
SYMBOLS: list[str] = BENCHMARK_SYMBOLS + TRADE_SYMBOLS

# Primary sector benchmark per trade symbol (dual-benchmark CAPM computes both SPY & QQQ alpha)
SECTOR_BENCHMARK_MAP: dict[str, str] = {
    "AAPL": "QQQ",
    "MSFT": "QQQ",
    "NVDA": "QQQ",
    "AMZN": "QQQ",
    "META": "QQQ",
    "GOOGL": "QQQ",
    "AMD": "QQQ",
    "AVGO": "QQQ",
    "MU": "QQQ",
    "TSLA": "QQQ",
    "COST": "QQQ",
    "JPM": "SPY",
    "WMT": "SPY",
    "LLY": "SPY",
    "XOM": "SPY",
}

# Historical data fetch window & session boundaries (anchored to US Eastern Time, DST-aware)
HISTORY_YEARS = 3
MARKET_TIMEZONE = "America/New_York"

# Full extended-hours bar retention: 04:00-20:00 ET (16h/day, 64 x 15m bars; 17:00-09:00 SGT winter)
EXTENDED_SESSION_START = "04:00"
EXTENDED_SESSION_END = "20:00"

# Regular trading hours (RTH)
REGULAR_SESSION_START = "09:30"
REGULAR_SESSION_END = "16:00"

# Allowed new-entry window: 08:00-15:30 ET (21:00-04:30 SGT winter)
# Latest entry at 15:30 ET + 18 bars (4.5h) = 20:00 ET (clean flat exit before 1h overnight maintenance)
ENTRY_WINDOW_START = "08:00"
ENTRY_WINDOW_END = "15:30"

# Strict chronological split ratios (Train / Val / Out-of-Sample Test)
SPLIT_RATIOS = {
    "train": 0.67,  # ~24 months
    "val": 0.16,    # ~6 months
    "test": 0.17,   # ~6 months (untouched for backtest)
}
EMBARGO_DAYS = 3

# Mode A: Long-only 15m Triple Barrier labeling with friction buffer
TRIPLE_BARRIER = {
    "tp_atr_mult": 2.0,       # Take-profit barrier: +2.0 * ATR
    "sl_atr_mult": 1.0,       # Stop-loss barrier:   -1.0 * ATR
    "max_holding_bars": 18,   # 18 x 15m = 4.5 hours (15:30 ET -> 20:00 ET)
    "slippage_bps": 5.0,      # Round-trip slippage/spread friction buffer (5 bps = 0.05%)
    "min_atr_pct": 0.12,      # Minimum ATR% required to open a position (covers friction)
}

# Hard risk guardrails (enforced in deterministic Python risk engine, never bypassed by LLM)
RISK_LIMITS = {
    "max_position_pct_per_symbol": 0.15,
    "min_position_pct_per_symbol": 0.03,
    "max_total_exposure_pct": 0.80,
    "max_daily_loss_pct": 0.03,
    "kelly_fraction": 0.25,   # Quarter-Kelly
    "min_calibrated_p_to_buy": 0.38,  # Positive-Kelly threshold for b=2.0 (breakeven p=1/3=0.333)
}

# External sector/event intelligence workflow (Plan A: Google Drive intel_archive/ -> quant server)
INTEL_ARCHIVE_FOLDER_ID = os.getenv("INTEL_ARCHIVE_FOLDER_ID", "").strip()
INTEL_ARCHIVE_LOCAL_DIR = Path(
    os.getenv("INTEL_ARCHIVE_LOCAL_DIR", str(DATA_DIR / "live_collection" / "intel_archive"))
)
INTEL_RCLONE_ARCHIVE_REMOTE = os.getenv("INTEL_RCLONE_ARCHIVE_REMOTE", "").strip()
# Legacy single-file fallback (optional)
INTEL_DRIVE_FILE_ID = os.getenv("INTEL_DRIVE_FILE_ID", "").strip()
INTEL_LOCAL_PATH = Path(
    os.getenv("INTEL_LOCAL_PATH", str(DATA_DIR / "live_collection" / "latest_sector_intel.json"))
)
# Optional custom sync command (placeholders: {folder_id}, {archive_dir}, {file_id}, {out})
INTEL_FETCH_CMD = os.getenv("INTEL_FETCH_CMD", "").strip()
INTEL_DRIVE_URL = os.getenv("INTEL_DRIVE_URL", "").strip()

# Stage 7b: Live collection & Alpaca fills backup to Google Drive via Apps Script Web App
DRIVE_BACKUP_FOLDER_ID = os.getenv("DRIVE_BACKUP_FOLDER_ID", "").strip()
DRIVE_BACKUP_WEBHOOK_URL = os.getenv("DRIVE_BACKUP_WEBHOOK_URL", "").strip()
DRIVE_BACKUP_TOKEN = os.getenv("DRIVE_BACKUP_TOKEN", "").strip()
