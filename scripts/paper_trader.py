"""Stage 7: Alpaca Paper Trading Execution Engine (Tree A + Qwen3-4B Dynamic Sizing + External Intel Guard).

Architecture (validated in Stage 6 out-of-sample backtest):
- Signal Backbone : Train-calibrated Tree calibrator (`data/calibration/tree_calibrator.joblib`), Grade A only
- Dynamic Sizing  : Local `Qwen3-4B-Instruct-2507` (LLM=BUY -> 5.0%, LLM=SKIP -> 3.0%; auto-fallback to 3.0% if LLM unavailable)
- External Intel  : Plan A Drive `intel_archive/` guard (`BLOCK_BUY` -> event_risk=high veto; `HALVE_SIZE` -> 0.5x size)
- Order Type      : Alpaca native Bracket Order (+2.0 ATR TP / -1.0 ATR SL, integer shares)
- Lifecycle Guard : 18-bar (4.5h) timeout liquidation + EOD flat guard (no overnight positions)
- Risk Limits     : Daily loss circuit breaker (-3%), per-symbol mutex, 15% per-symbol cap, 80% total exposure cap, spread guard

Safety:
- Hard-locked to Paper Trading (`config.APCA_PAPER` must be True)
- Defaults to `--dry-run` unless `--live-paper` is explicitly passed

Usage:
    python scripts/paper_trader.py --once --dry-run
    python scripts/paper_trader.py --once --live-paper
    python scripts/paper_trader.py --loop --live-paper
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestQuoteRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetCalendarRequest,
    GetOrdersRequest,
    LimitOrderRequest,
    MarketOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from scripts.build_dataset import format_user_prompt
from scripts.build_features import (
    get_valid_trading_dates,
    load_benchmark_context,
    process_symbol,
)
from scripts.collect_live_data import (
    DEFAULT_LLM_URL,
    LIVE_DIR,
    fetch_live_quotes,
    load_event_calendars_safe,
    query_local_llm,
    refresh_external_intel,
    refresh_rolling_bars,
    resolve_symbol_intel,
    seconds_until_next_15m_bar,
)
from scripts.export_tree_calibrator import MODEL_PATH, score_dataframe
from scripts.fetch_history import resolve_feed

ET_TZ = ZoneInfo(config.MARKET_TIMEZONE)
POSITIONS_STATE_PATH = LIVE_DIR / "open_positions.json"

# Execution constants aligned with Stage 6 optimal synergy
BASE_SIZE_LLM_BUY = 0.05      # 5.0% equity when Tree(A) + LLM(BUY)
BASE_SIZE_LLM_SKIP = 0.03     # 3.0% equity when Tree(A) + LLM(SKIP) or Tree-only fallback
MAX_SPREAD_BPS = 15.0         # Skip entry if live bid-ask spread > 15 bps
MIN_ORDER_NOTIONAL = 100.0    # Skip tiny orders below $100
HOLD_TIMEOUT_MINUTES = config.TRIPLE_BARRIER["max_holding_bars"] * 15  # 270 min = 4.5h
MAX_BAR_AGE_MINUTES = 25.0    # Skip stale bars older than 25m (prevents ordering on yesterday's bar)
EOD_FLATTEN_ET = "15:45"      # Default RTH close-out (15m before 16:00 ET; half-days dynamically shifted)
EOD_FLATTEN_LEAD_MINUTES = 15
ENTRY_CUTOFF_BEFORE_EOD_MINUTES = 30   # Stop new entries 30m before EOD flatten (15:15 ET regular, 12:15 ET half-day)
EXTENDED_FLATTEN_SLIPPAGE_PCT = 0.004  # 0.4% aggressive limit offset for after-hours fallback liquidation
ORDER_CANCEL_WAIT_TIMEOUT_SEC = 6.0    # Max wait for broker to release held_for_orders after cancel
ORDER_CANCEL_POLL_SEC = 0.8            # Batch poll interval (~2.5 req/s, well under Alpaca 200 req/min limit)
FLATTEN_MAX_RETRIES = 2                # Retry flatten if broker returns 40310000 held_for_orders

_CALENDAR_CLOSE_CACHE: dict[str, str] = {}
_SCORE_HAS_ALLOW_BEARISH = "allow_bearish" in inspect.signature(score_dataframe).parameters
_VALID_DATES_HAS_INCLUDE_TODAY = "include_today" in inspect.signature(get_valid_trading_dates).parameters


def load_positions_state() -> dict[str, dict[str, Any]]:
    if not POSITIONS_STATE_PATH.exists():
        return {}
    try:
        data = json.loads(POSITIONS_STATE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_positions_state(state: dict[str, dict[str, Any]]) -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = POSITIONS_STATE_PATH.with_name(
        f".{POSITIONS_STATE_PATH.name}.{os.getpid()}.{time.monotonic_ns()}.tmp"
    )
    try:
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(POSITIONS_STATE_PATH)
    finally:
        tmp.unlink(missing_ok=True)


def append_trade_log(date_et: str, record: dict[str, Any]) -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LIVE_DIR / f"{date_et}_trades.jsonl"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def cancel_symbol_open_orders(trading_client: TradingClient, symbol: str, dry_run: bool) -> int:
    """Cancel all open orders (including TP/SL child legs) for a symbol prior to manual liquidation."""
    req = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
    open_orders = trading_client.get_orders(filter=req)
    cancelled = 0
    for ord_obj in open_orders:
        if dry_run:
            print(f"  [dry-run] would cancel order {ord_obj.id} ({symbol} {ord_obj.side} {ord_obj.type})")
        else:
            try:
                trading_client.cancel_order_by_id(ord_obj.id)
            except Exception as exc:
                print(f"  [warn] cancel order {ord_obj.id} failed: {exc}")
        cancelled += 1
    return cancelled


def _shift_hhmm(hhmm: str, delta_minutes: int) -> str:
    """Shift an 'HH:MM' wall-clock string by delta_minutes within the same day."""
    hh, mm = (int(x) for x in hhmm.split(":"))
    total = max(0, min(23 * 60 + 59, hh * 60 + mm + delta_minutes))
    return f"{total // 60:02d}:{total % 60:02d}"


def _resolve_session_close_hhmm(trading_client: TradingClient, now_et: datetime) -> str:
    """Query and cache today's official RTH close HH:MM from Alpaca calendar (handles half-days like 13:00 ET)."""
    date_key = now_et.strftime("%Y-%m-%d")
    if date_key in _CALENDAR_CLOSE_CACHE:
        return _CALENDAR_CLOSE_CACHE[date_key]
    close_hhmm = config.REGULAR_SESSION_END
    get_cal = getattr(trading_client, "get_calendar", None)
    if callable(get_cal):
        try:
            today_d = now_et.date()
            cals = get_cal(filters=GetCalendarRequest(start=today_d, end=today_d))
            if cals:
                cal_close = cals[0].close
                if isinstance(cal_close, datetime):
                    close_hhmm = cal_close.strftime("%H:%M")
                elif isinstance(cal_close, str) and len(cal_close) >= 5:
                    close_hhmm = cal_close[:5]
        except Exception as exc:
            print(f"  [warn] calendar lookup failed for {date_key} (using default {close_hhmm}): {exc}")
    _CALENDAR_CLOSE_CACHE[date_key] = close_hhmm
    return close_hhmm


def _is_held_for_orders_error(exc: Exception) -> bool:
    """Detect Alpaca 40310000 insufficient-qty errors caused by pending order cancellations."""
    msg = str(exc).lower()
    return ("40310000" in msg) or ("held_for_orders" in msg) or ("insufficient qty available" in msg)


def _is_position_not_found_error(exc: Exception) -> bool:
    """Detect Alpaca 40410000 / position-does-not-exist errors when a position already closed."""
    msg = str(exc).lower()
    return ("40410000" in msg) or ("position does not exist" in msg)


def _extract_qty_available(pos: Any) -> tuple[float, float | None]:
    """Return (abs_qty, abs_qty_available_or_none) from a broker Position object."""
    qty_abs = abs(float(pos.qty))
    qty_avail_raw = getattr(pos, "qty_available", None)
    if qty_avail_raw is None or qty_avail_raw == "":
        return qty_abs, None
    try:
        return qty_abs, abs(float(qty_avail_raw))
    except (TypeError, ValueError):
        return qty_abs, None


def _get_open_position_safe(trading_client: TradingClient, symbol: str) -> Any | None:
    """Fetch a single symbol's latest open position, returning None if already flat."""
    get_one = getattr(trading_client, "get_open_position", None)
    if callable(get_one):
        try:
            return get_one(symbol)
        except Exception as exc:
            if _is_position_not_found_error(exc):
                return None
            raise
    positions = trading_client.get_all_positions()
    return next((p for p in positions if str(p.symbol).upper() == symbol), None)


def wait_for_symbols_released(
    trading_client: TradingClient,
    symbols: list[str] | set[str],
    timeout_sec: float = ORDER_CANCEL_WAIT_TIMEOUT_SEC,
    poll_sec: float = ORDER_CANCEL_POLL_SEC,
) -> tuple[dict[str, Any | None], set[str]]:
    """Batch-poll broker positions & open orders until target symbols are released or timeout expires.

    Uses at most 2 API calls per poll cycle regardless of symbol count to stay well below Alpaca rate limits.
    Returns (latest_pos_by_symbol, released_symbols).
    """
    targets = {str(s).upper() for s in symbols}
    if not targets:
        return {}, set()

    deadline = time.monotonic() + max(0.0, timeout_sec)
    pos_map: dict[str, Any | None] = {sym: None for sym in targets}
    released: set[str] = set()

    while True:
        try:
            positions = trading_client.get_all_positions()
            broker_pos = {str(p.symbol).upper(): p for p in positions}
            open_orders = trading_client.get_orders(
                filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)
            )
            open_syms = {str(o.symbol).upper() for o in open_orders}

            for sym in targets:
                fresh_pos = broker_pos.get(sym)
                pos_map[sym] = fresh_pos
                if fresh_pos is None:
                    released.add(sym)
                    continue
                qty_abs, qty_avail = _extract_qty_available(fresh_pos)
                avail_ok = True if qty_avail is None else (qty_avail + 1e-6 >= qty_abs)
                if sym not in open_syms and avail_ok:
                    released.add(sym)
        except Exception as exc:
            print(f"  [warn] wait_for_symbols_released poll error: {exc}")

        if len(released) == len(targets) or time.monotonic() >= deadline:
            return pos_map, released
        time.sleep(poll_sec)


def wait_for_orders_released(
    trading_client: TradingClient,
    symbol: str,
    timeout_sec: float = ORDER_CANCEL_WAIT_TIMEOUT_SEC,
    poll_sec: float = ORDER_CANCEL_POLL_SEC,
) -> tuple[Any | None, bool]:
    """Poll until open orders are cleared and broker position qty_available is released for one symbol.

    Returns (fresh_pos_or_none, released). fresh_pos is None if position already closed.
    """
    sym = str(symbol).upper()
    pos_map, released_syms = wait_for_symbols_released(
        trading_client, [sym], timeout_sec=timeout_sec, poll_sec=poll_sec
    )
    return pos_map.get(sym), (sym in released_syms)


def _get_extended_liquidation_price(
    data_client: StockHistoricalDataClient | None,
    sym: str,
    pos: Any,
    is_long: bool,
) -> float:
    """Resolve an aggressive limit price for extended-hours liquidation (bid-discounted for sells)."""
    ref_px = 0.0
    if data_client is not None:
        try:
            q_map = data_client.get_stock_latest_quote(
                StockLatestQuoteRequest(
                    symbol_or_symbols=[sym],
                    feed=resolve_feed(config.ALPACA_DATA_FEED),
                )
            )
            q = q_map.get(sym)
            if q is not None:
                cand = float(q.bid_price or 0.0) if is_long else float(q.ask_price or 0.0)
                fallback_q = float(q.ask_price or 0.0) if is_long else float(q.bid_price or 0.0)
                ref_px = cand if cand > 0 else fallback_q
        except Exception as exc:
            print(f"  [warn] latest quote lookup failed for {sym} extended exit: {exc}")

    if ref_px <= 0:
        for attr in ("current_price", "avg_entry_price"):
            val = float(getattr(pos, attr, 0.0) or 0.0)
            if val > 0:
                ref_px = val
                break

    if ref_px <= 0:
        raise RuntimeError(f"Unable to determine reference price for extended-hours exit of {sym}")

    if is_long:
        return round(max(0.01, ref_px * (1.0 - EXTENDED_FLATTEN_SLIPPAGE_PCT)), 2)
    return round(ref_px * (1.0 + EXTENDED_FLATTEN_SLIPPAGE_PCT), 2)


def flatten_position_safe(
    trading_client: TradingClient,
    data_client: StockHistoricalDataClient | None,
    sym: str,
    pos: Any,
    hhmm_et: str,
    reason: str,
    dry_run: bool,
    market_close_hhmm: str | None = None,
) -> dict[str, Any]:
    """Flatten a position using Market in RTH or extended_hours=True Limit order outside RTH."""
    rth_end = market_close_hhmm or config.REGULAR_SESSION_END
    is_rth = config.REGULAR_SESSION_START <= hhmm_et < rth_end
    qty_float = float(pos.qty)
    is_long = qty_float >= 0
    qty_abs, qty_avail = _extract_qty_available(pos)
    qty_int = int(round(qty_abs))
    if qty_int < 1:
        print(f"  [close] skipped {sym}: position already flat (qty={pos.qty}) | reason={reason}")
        return {"mode": "ALREADY_CLOSED", "submitted": False, "actual_qty": 0.0}

    if is_rth:
        if dry_run:
            print(f"  [dry-run] would flatten {sym} qty={pos.qty} via RTH MARKET | reason={reason}")
            return {"mode": "RTH_MARKET", "submitted": False, "actual_qty": float(qty_int)}
        trading_client.close_position(sym)
        print(f"  [close] flattened {sym} qty={pos.qty} via RTH MARKET | reason={reason}")
        return {"mode": "RTH_MARKET", "submitted": True, "actual_qty": float(qty_int)}

    # Outside RTH we submit an explicit LimitOrderRequest; never exceed broker qty_available
    # to avoid accidentally opening an opposite short position on partial fills.
    if qty_avail is not None:
        qty_int = min(qty_int, int(math.floor(qty_avail + 1e-6)))
        if qty_int < 1:
            print(
                f"  [warn] skipped extended flatten for {sym}: qty={pos.qty} but qty_available={qty_avail} "
                f"| reason={reason}"
            )
            return {"mode": "QTY_HELD_SKIP", "submitted": False, "actual_qty": 0.0}

    limit_px = _get_extended_liquidation_price(data_client, sym, pos, is_long=is_long)
    side = OrderSide.SELL if is_long else OrderSide.BUY
    if dry_run:
        print(
            f"  [dry-run] would flatten {sym} qty={qty_int} via EXTENDED LIMIT @ ${limit_px:.2f} "
            f"| reason={reason}"
        )
        return {"mode": "EXTENDED_LIMIT", "limit_price": limit_px, "submitted": False, "actual_qty": float(qty_int)}

    order_req = LimitOrderRequest(
        symbol=sym,
        qty=qty_int,
        side=side,
        time_in_force=TimeInForce.DAY,
        limit_price=limit_px,
        extended_hours=True,
    )
    order = trading_client.submit_order(order_data=order_req)
    print(
        f"  [close] flattened {sym} qty={qty_int} via EXTENDED LIMIT @ ${limit_px:.2f} "
        f"(order_id={order.id}, status={order.status}) | reason={reason}"
    )
    return {
        "mode": "EXTENDED_LIMIT",
        "limit_price": limit_px,
        "order_id": str(order.id),
        "status": str(order.status),
        "submitted": True,
        "actual_qty": float(qty_int),
    }


def manage_open_positions(
    trading_client: TradingClient,
    now_utc: datetime,
    now_et: datetime,
    dry_run: bool,
    data_client: StockHistoricalDataClient | None = None,
    eod_flatten_hhmm: str | None = None,
    market_close_hhmm: str | None = None,
) -> tuple[set[str], float, list[dict[str, Any]]]:
    """Reconcile broker positions, enforce 4.5h timeout & EOD flatten, and return (held_symbols, exposure_dollars, actions)."""
    positions = trading_client.get_all_positions()
    broker_map = {str(p.symbol).upper(): p for p in positions}
    state = load_positions_state()
    actions: list[dict[str, Any]] = []

    # Prune closed positions from local tracker
    for sym in list(state.keys()):
        if sym not in broker_map:
            state.pop(sym, None)

    hhmm_et = now_et.strftime("%H:%M")
    rth_close = market_close_hhmm or _resolve_session_close_hhmm(trading_client, now_et)
    effective_eod_hhmm = eod_flatten_hhmm or _shift_hhmm(rth_close, -EOD_FLATTEN_LEAD_MINUTES)
    is_eod_flatten = hhmm_et >= effective_eod_hhmm

    # Track any externally opened positions so timeout guard still applies
    for sym, pos in broker_map.items():
        if sym not in state:
            state[sym] = {
                "symbol": sym,
                "entry_time_utc": now_utc.isoformat(),
                "qty": float(pos.qty),
                "entry_price": float(pos.avg_entry_price),
                "source": "broker_reconcile",
            }

    # Phase 1: Identify all positions requiring liquidation
    to_flatten: list[tuple[str, Any, str]] = []
    for sym, pos in list(broker_map.items()):
        rec = state[sym]
        try:
            entry_dt = datetime.fromisoformat(str(rec["entry_time_utc"]).replace("Z", "+00:00"))
            if entry_dt.tzinfo is None:
                entry_dt = entry_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            entry_dt = now_utc

        elapsed_min = (now_utc - entry_dt).total_seconds() / 60.0
        entry_date_et = entry_dt.astimezone(ET_TZ).date()
        reason = None
        if is_eod_flatten:
            reason = f"eod_flatten({hhmm_et}_ET,close={rth_close})"
        elif entry_date_et < now_et.date():
            reason = f"overnight_residue({entry_date_et.isoformat()})"
        elif elapsed_min >= HOLD_TIMEOUT_MINUTES:
            reason = f"timeout_18bars({elapsed_min:.1f}m)"

        if reason:
            to_flatten.append((sym, pos, reason))

    # Phase 2 (live): Batch-cancel all open orders for target symbols, then wait once for all of them
    batch_pos_map: dict[str, Any | None] = {}
    batch_released: set[str] = set()
    cancelled_syms: set[str] = set()
    if to_flatten and not dry_run:
        for sym, _, _ in to_flatten:
            try:
                if cancel_symbol_open_orders(trading_client, sym, dry_run=False) > 0:
                    cancelled_syms.add(sym)
            except Exception as exc:
                print(f"  [warn] initial cancel_symbol_open_orders failed for {sym}: {exc}")
                cancelled_syms.add(sym)
        if cancelled_syms:
            batch_pos_map, batch_released = wait_for_symbols_released(trading_client, cancelled_syms)

    # Phase 3: Liquidate each target symbol with per-symbol exception isolation & fresh qty verification
    for sym, pos, reason in to_flatten:
        initial_qty = float(pos.qty)
        actual_qty = initial_qty
        exit_meta: dict[str, Any] = {}
        try:
            if dry_run:
                cancel_symbol_open_orders(trading_client, sym, dry_run=True)
                exit_meta = flatten_position_safe(
                    trading_client,
                    data_client,
                    sym,
                    pos,
                    hhmm_et,
                    reason,
                    dry_run=True,
                    market_close_hhmm=rth_close,
                )
                actual_qty = float(exit_meta.get("actual_qty", initial_qty))
            else:
                for attempt in range(FLATTEN_MAX_RETRIES + 1):
                    if attempt == 0:
                        if sym in cancelled_syms:
                            fresh_pos = batch_pos_map.get(sym)
                            released = sym in batch_released
                        else:
                            fresh_pos = _get_open_position_safe(trading_client, sym)
                            released = True
                    else:
                        cancel_symbol_open_orders(trading_client, sym, dry_run=False)
                        fresh_pos, released = wait_for_orders_released(trading_client, sym)

                    if fresh_pos is None:
                        print(f"  [close] {sym} already closed before flatten | reason={reason}")
                        exit_meta = {"mode": "ALREADY_CLOSED", "submitted": False, "attempts": attempt + 1}
                        actual_qty = 0.0
                        break

                    actual_qty = float(fresh_pos.qty)
                    if not released:
                        print(
                            f"  [warn] {sym} qty still held after cancel wait "
                            f"(attempt {attempt + 1}/{FLATTEN_MAX_RETRIES + 1})"
                        )
                        if attempt < FLATTEN_MAX_RETRIES:
                            time.sleep(0.8)
                            continue
                        exit_meta = {
                            "mode": "PENDING_CANCEL_TIMEOUT",
                            "submitted": False,
                            "attempts": attempt + 1,
                        }
                        break

                    try:
                        exit_meta = flatten_position_safe(
                            trading_client,
                            data_client,
                            sym,
                            fresh_pos,
                            hhmm_et,
                            reason,
                            dry_run=False,
                            market_close_hhmm=rth_close,
                        )
                        exit_meta["attempts"] = attempt + 1
                        actual_qty = float(exit_meta.get("actual_qty", actual_qty))
                        # Keep state[sym] until broker confirms position is gone on next cycle
                        # so an unfilled extended-hours limit order never resets the timeout clock.
                        break
                    except Exception as exc:
                        if _is_position_not_found_error(exc):
                            print(f"  [close] {sym} already closed at broker | reason={reason}")
                            exit_meta = {"mode": "ALREADY_CLOSED", "submitted": False, "attempts": attempt + 1}
                            actual_qty = 0.0
                            break
                        if _is_held_for_orders_error(exc) and attempt < FLATTEN_MAX_RETRIES:
                            print(
                                f"  [warn] flatten {sym} hit held_for_orders (40310000), "
                                f"retrying ({attempt + 1}/{FLATTEN_MAX_RETRIES})..."
                            )
                            time.sleep(0.8)
                            continue
                        print(f"  [error] flatten failed for {sym}: {exc}")
                        exit_meta = {"error": str(exc), "attempts": attempt + 1}
                        break
        except Exception as exc:
            print(f"  [error] unexpected flatten error for {sym}: {exc}")
            exit_meta = {"error": str(exc)}

        actions.append({
            "action": "FLATTEN",
            "symbol": sym,
            "qty": actual_qty,
            "initial_qty": initial_qty,
            "reason": reason,
            "dry_run": dry_run,
            **exit_meta,
        })

    if not dry_run:
        save_positions_state(state)

    # Also collect symbols with pending open orders to avoid duplicate entries
    open_orders = trading_client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
    pending_syms = {str(o.symbol).upper() for o in open_orders}
    held_or_pending = set(broker_map.keys()) | pending_syms
    total_exposure = sum(abs(float(p.market_value)) for p in broker_map.values())
    return held_or_pending, total_exposure, actions


def submit_bracket_buy(
    trading_client: TradingClient,
    symbol: str,
    qty: int,
    tp_price: float,
    sl_price: float,
    dry_run: bool,
) -> dict[str, Any]:
    """Submit an Alpaca native Bracket Market Buy order (+2.0 ATR TP / -1.0 ATR SL)."""
    tp_px = round(tp_price, 2)
    sl_px = round(sl_price, 2)
    if dry_run:
        return {
            "submitted": False,
            "dry_run": True,
            "order_id": "DRY_RUN",
            "qty": qty,
            "tp_price": tp_px,
            "sl_price": sl_px,
        }

    order_req = MarketOrderRequest(
        symbol=symbol,
        qty=qty,
        side=OrderSide.BUY,
        time_in_force=TimeInForce.DAY,
        order_class=OrderClass.BRACKET,
        take_profit=TakeProfitRequest(limit_price=tp_px),
        stop_loss=StopLossRequest(stop_price=sl_px),
    )
    order = trading_client.submit_order(order_data=order_req)
    return {
        "submitted": True,
        "dry_run": False,
        "order_id": str(order.id),
        "status": str(order.status),
        "qty": qty,
        "tp_price": tp_px,
        "sl_price": sl_px,
    }


def run_trading_cycle(
    bundle: dict[str, Any],
    llm_url: str,
    dry_run: bool = True,
    tree_only: bool = False,
    allow_premarket: bool = False,
    skip_intel_fetch: bool = False,
    allow_bearish: bool = False,
    bearish_size_mult: float = 1.0,
) -> None:
    """Execute one 15m Paper Trading cycle: manage exits -> refresh data -> score Tree(A) + LLM -> risk & order."""
    if not config.APCA_PAPER:
        raise RuntimeError("SAFETY LOCK: paper_trader.py refuses to run when APCA_PAPER is not True!")

    now_utc = datetime.now(timezone.utc)
    now_et = now_utc.astimezone(ET_TZ)
    date_et = now_et.strftime("%Y-%m-%d")
    hhmm_et = now_et.strftime("%H:%M")

    trading_client = TradingClient(
        api_key=config.APCA_API_KEY_ID,
        secret_key=config.APCA_API_SECRET_KEY,
        paper=True,
    )
    account = trading_client.get_account()
    equity = float(account.equity)
    last_equity = float(account.last_equity) if float(account.last_equity or 0) > 0 else equity
    buying_power = float(account.buying_power)
    daily_pnl_pct = (equity - last_equity) / last_equity if last_equity > 0 else 0.0

    print(
        f"\n[{now_et.strftime('%Y-%m-%d %H:%M:%S %Z')}] mode={'DRY_RUN' if dry_run else 'LIVE_PAPER'} | "
        f"equity=${equity:,.2f} | daily_pnl={daily_pnl_pct*100:+.2f}% | bp=${buying_power:,.2f}"
    )

    data_client = StockHistoricalDataClient(
        api_key=config.APCA_API_KEY_ID,
        secret_key=config.APCA_API_SECRET_KEY,
    )

    # 1) Manage existing positions (4.5h timeout, overnight residue & dynamic RTH EOD flatten)
    rth_close_hhmm = _resolve_session_close_hhmm(trading_client, now_et)
    eod_flatten_hhmm = _shift_hhmm(rth_close_hhmm, -EOD_FLATTEN_LEAD_MINUTES)
    held_or_pending, cur_exposure, exit_actions = manage_open_positions(
        trading_client,
        now_utc,
        now_et,
        dry_run=dry_run,
        data_client=data_client,
        eod_flatten_hhmm=eod_flatten_hhmm,
        market_close_hhmm=rth_close_hhmm,
    )
    cur_exposure_pct = cur_exposure / equity if equity > 0 else 1.0
    print(
        f"[portfolio] held_or_pending={sorted(held_or_pending)} | exposure=${cur_exposure:,.2f} "
        f"({cur_exposure_pct*100:.1f}%) | rth_close={rth_close_hhmm} eod_flat={eod_flatten_hhmm}"
    )

    # 2) Sync external intelligence (Plan A)
    intel_state = refresh_external_intel(skip_fetch=skip_intel_fetch)
    intel_payload = intel_state.get("payload") or {}
    g_reg = intel_payload.get("global_regime") or {}
    print(
        f"[intel] status={intel_state['status']} | fetched={intel_state['fetched']} | "
        f"src={intel_state.get('source_file')} | global={g_reg.get('risk_level')}/{g_reg.get('action_override')}"
    )

    # 3) Check entry window & daily loss circuit breaker
    entry_start = config.ENTRY_WINDOW_START if allow_premarket else config.REGULAR_SESSION_START
    entry_end = min(
        config.ENTRY_WINDOW_END,
        _shift_hhmm(eod_flatten_hhmm, -ENTRY_CUTOFF_BEFORE_EOD_MINUTES),
    )
    is_weekday = now_et.weekday() < 5
    in_entry_window = is_weekday and (entry_start <= hhmm_et <= entry_end)
    daily_loss_tripped = daily_pnl_pct <= -config.RISK_LIMITS["max_daily_loss_pct"]

    if daily_loss_tripped:
        print(f"[guard] DAILY LOSS BREAKER TRIPPED ({daily_pnl_pct*100:.2f}% <= -{config.RISK_LIMITS['max_daily_loss_pct']*100:.1f}%) -> blocking new entries")
    if not in_entry_window and not dry_run:
        print(f"[guard] Outside entry window ({entry_start}-{entry_end} ET, weekday={is_weekday}) -> exit management only")
        append_trade_log(date_et, {
            "ts_utc": now_utc.isoformat(),
            "event": "cycle_summary",
            "mode": "LIVE_PAPER",
            "in_entry_window": False,
            "equity": equity,
            "daily_pnl_pct": round(daily_pnl_pct, 5),
            "exit_actions": exit_actions,
        })
        return

    # 4) Refresh rolling bars & live quotes
    refresh_rolling_bars(data_client)
    quotes = fetch_live_quotes(data_client)

    valid_dates, _ = (
        get_valid_trading_dates(include_today=True)
        if _VALID_DATES_HAS_INCLUDE_TODAY
        else get_valid_trading_dates()
    )
    bench_1d, bench_15m = load_benchmark_context(valid_dates)
    earn_df, macro_df = load_event_calendars_safe()

    # 5) Score all 15 symbols with Tree calibrator, collect Grade A candidates
    candidates: list[dict[str, Any]] = []
    stale_syms: list[str] = []
    grade_counts: dict[str, int] = {}
    regimes_seen: set[str] = set()
    max_er_seen: float | None = None
    latest_bar_seen: str | None = None

    for sym in config.TRADE_SYMBOLS:
        try:
            df = process_symbol(sym, valid_dates, bench_1d, bench_15m, earn_df, macro_df)
        except Exception as exc:
            print(f"  [warn] process_symbol failed for {sym}: {exc}")
            continue
        if df.empty:
            continue

        # Exclude in-progress (not yet closed) 15m bar so volume/RVOL & indicators reflect a full bar
        closed_df = df[df["bar_close_time"] <= pd.Timestamp(now_utc)]
        if closed_df.empty:
            continue

        latest_df = closed_df.iloc[[-1]].copy()
        bar_close_ts = pd.Timestamp(latest_df["bar_close_time"].iloc[0])
        if bar_close_ts.tzinfo is None:
            bar_close_ts = bar_close_ts.tz_localize("UTC")
        bar_age_min = (now_utc - bar_close_ts.to_pydatetime()).total_seconds() / 60.0
        if not dry_run and bar_age_min > MAX_BAR_AGE_MINUTES:
            stale_syms.append(f"{sym}({bar_age_min:.0f}m)")
            continue

        close_time_et = str(latest_df["close_time_et"].iloc[0])
        latest_bar_seen = str(bar_close_ts.tz_convert(ET_TZ).strftime("%Y-%m-%d %H:%M ET"))
        sym_intel = resolve_symbol_intel(intel_state, sym, close_time_et)
        if sym_intel["override_event_risk"]:
            intel_tag = "intel:" + ",".join(sym_intel["reasons"] or ["block_buy"])
            latest_df["event_risk"] = "high"
            latest_df["event_detail"] = intel_tag

        scored = (
            score_dataframe(latest_df, bundle, allow_bearish=allow_bearish)
            if _SCORE_HAS_ALLOW_BEARISH
            else score_dataframe(latest_df, bundle)
        )
        row = scored.iloc[0].to_dict()
        grade = str(row["setup_grade"])
        er = float(row["expected_r"])
        p_hat = float(row["p_hat"])

        grade_counts[grade] = grade_counts.get(grade, 0) + 1
        regimes_seen.add(str(row.get("market_regime", "unknown")))
        if max_er_seen is None or er > max_er_seen:
            max_er_seen = er

        if grade == "A":
            candidates.append({
                "symbol": sym,
                "row": row,
                "expected_r": er,
                "p_hat": p_hat,
                "intel": sym_intel,
                "quote": quotes.get(sym, {}),
            })

    # Rank Grade A candidates by expected_r descending
    candidates.sort(key=lambda c: c["expected_r"], reverse=True)
    er_str = f"{max_er_seen:+.4f}" if max_er_seen is not None else "N/A"
    print(
        f"[signals] latest_bar={latest_bar_seen} | regime={sorted(regimes_seen)} | "
        f"grades={grade_counts} | max_E[R]={er_str} | Tree(A)={[c['symbol'] for c in candidates]}"
    )
    if stale_syms:
        print(f"  [skip-stale] >{MAX_BAR_AGE_MINUTES:.0f}m old: {', '.join(stale_syms)}")

    state = load_positions_state()
    orders_placed: list[dict[str, Any]] = []
    max_exp_pct = config.RISK_LIMITS["max_total_exposure_pct"]
    max_sym_pct = config.RISK_LIMITS["max_position_pct_per_symbol"]

    for cand in candidates:
        sym = cand["symbol"]
        row = cand["row"]
        sym_intel = cand["intel"]
        quote = cand["quote"]

        if daily_loss_tripped:
            break
        if not in_entry_window:
            print(f"  [dry-run-info] {sym} Tree(A) E[R]={cand['expected_r']:+.4f} (outside {entry_start}-{entry_end} ET window, would not order live)")
            continue
        if sym in held_or_pending:
            print(f"  [skip] {sym}: already held or pending order")
            continue

        spread_bps = quote.get("spread_bps")
        if spread_bps is not None and float(spread_bps) > MAX_SPREAD_BPS:
            print(f"  [skip] {sym}: spread {spread_bps:.1f} bps > {MAX_SPREAD_BPS} bps limit")
            continue

        # Query local Qwen3-4B for dynamic sizing (with automatic Tree-only fallback)
        if tree_only:
            llm_action = "FALLBACK_TREE_ONLY"
            llm_grade = "N/A"
            base_pct = BASE_SIZE_LLM_SKIP
            llm_analysis = "tree_only_mode"
        else:
            user_prompt = format_user_prompt(row)
            llm_res = query_local_llm(user_prompt, llm_url)
            if llm_res["ok"] and llm_res["json_valid"]:
                llm_action = str(llm_res["parsed"]["action"]).upper()
                llm_grade = str(llm_res["parsed"]["setup_grade"]).upper()
                llm_analysis = str(llm_res["parsed"]["analysis"])
                base_pct = BASE_SIZE_LLM_BUY if llm_action == "BUY" else BASE_SIZE_LLM_SKIP
            else:
                llm_action = "FALLBACK_LLM_ERR"
                llm_grade = "NONE"
                llm_analysis = str(llm_res.get("raw_text", ""))[:120]
                base_pct = BASE_SIZE_LLM_SKIP

        intel_mult = float(sym_intel["size_mult"])
        bearish_mult = bearish_size_mult if (allow_bearish and str(row.get("market_regime", "")) == "bearish") else 1.0
        target_pct = min(base_pct * intel_mult * bearish_mult, max_sym_pct)
        if target_pct <= 0.0:
            print(f"  [skip] {sym}: blocked by external intel ({sym_intel['reasons']})")
            continue

        if cur_exposure_pct + target_pct > max_exp_pct + 1e-6:
            remaining_pct = max_exp_pct - cur_exposure_pct
            if remaining_pct < 0.015:
                print(f"  [skip] {sym}: total exposure cap {max_exp_pct*100:.0f}% reached")
                continue
            target_pct = remaining_pct

        ref_price = float(quote.get("ask") or row["close"])
        atr14 = float(row["atr14"])
        if ref_price <= 0 or atr14 <= 0 or math.isnan(atr14):
            print(f"  [skip] {sym}: invalid price/ATR ({ref_price}, {atr14})")
            continue

        notional = min(equity * target_pct, buying_power * 0.95)
        if notional < MIN_ORDER_NOTIONAL:
            print(f"  [skip] {sym}: notional ${notional:.2f} < ${MIN_ORDER_NOTIONAL:.0f} floor")
            continue

        qty = int(notional // ref_price)
        if qty < 1:
            print(f"  [skip] {sym}: qty < 1 (notional=${notional:.2f}, price=${ref_price:.2f})")
            continue

        tp_price = ref_price + config.TRIPLE_BARRIER["tp_atr_mult"] * atr14
        sl_price = ref_price - config.TRIPLE_BARRIER["sl_atr_mult"] * atr14
        if sl_price <= 0 or tp_price <= ref_price:
            print(f"  [skip] {sym}: invalid bracket prices (ref={ref_price:.2f}, tp={tp_price:.2f}, sl={sl_price:.2f})")
            continue

        try:
            order_res = submit_bracket_buy(
                trading_client=trading_client,
                symbol=sym,
                qty=qty,
                tp_price=tp_price,
                sl_price=sl_price,
                dry_run=dry_run,
            )
        except Exception as exc:
            print(f"  [error] submit_bracket_buy failed for {sym}: {exc}")
            continue

        actual_notional = qty * ref_price
        cur_exposure += actual_notional
        cur_exposure_pct = cur_exposure / equity if equity > 0 else 1.0
        buying_power = max(0.0, buying_power - actual_notional)
        held_or_pending.add(sym)

        if not dry_run:
            state[sym] = {
                "symbol": sym,
                "entry_time_utc": now_utc.isoformat(),
                "qty": qty,
                "entry_price": round(ref_price, 4),
                "tp_price": order_res["tp_price"],
                "sl_price": order_res["sl_price"],
                "order_id": order_res["order_id"],
                "source": "paper_trader",
            }
            save_positions_state(state)

        trade_rec = {
            "ts_utc": now_utc.isoformat(),
            "event": "BUY_BRACKET",
            "mode": "DRY_RUN" if dry_run else "LIVE_PAPER",
            "symbol": sym,
            "bar_close_time": str(row["bar_close_time"]),
            "ref_price": round(ref_price, 4),
            "atr14": round(atr14, 4),
            "tree_grade": "A",
            "expected_r": round(cand["expected_r"], 5),
            "p_hat": round(cand["p_hat"], 4),
            "llm_action": llm_action,
            "llm_grade": llm_grade,
            "llm_analysis": llm_analysis,
            "external_intel": sym_intel,
            "target_pct": round(target_pct, 4),
            "qty": qty,
            "order": order_res,
        }
        orders_placed.append(trade_rec)
        append_trade_log(date_et, trade_rec)
        print(
            f"  [{'DRY_BUY' if dry_run else 'BUY'}] {sym:5s} qty={qty:3d} @ ~${ref_price:.2f} | "
            f"TP=${order_res['tp_price']:.2f} SL=${order_res['sl_price']:.2f} | "
            f"size={target_pct*100:.2f}% (LLM={llm_action}, intel={intel_mult:.1f}x) | E[R]={cand['expected_r']:+.4f}"
        )

    append_trade_log(date_et, {
        "ts_utc": now_utc.isoformat(),
        "event": "cycle_summary",
        "mode": "DRY_RUN" if dry_run else "LIVE_PAPER",
        "in_entry_window": in_entry_window,
        "equity": equity,
        "daily_pnl_pct": round(daily_pnl_pct, 5),
        "intel_status": intel_state["status"],
        "intel_src": intel_state.get("source_file"),
        "candidates_count": len(candidates),
        "orders_placed_count": len(orders_placed),
        "exit_actions": exit_actions,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 7 Alpaca Paper Trading Execution Engine")
    run_grp = parser.add_mutually_exclusive_group(required=True)
    run_grp.add_argument("--once", action="store_true", help="Run a single trading cycle and exit")
    run_grp.add_argument("--loop", action="store_true", help="Run continuously on 15m bar closes (Mon-Fri)")

    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="Simulate decisions without sending orders (default)")
    mode_grp.add_argument("--live-paper", action="store_true", help="Submit real orders to Alpaca Paper Trading account")

    parser.add_argument("--llm-url", default=DEFAULT_LLM_URL, help="Local llama-server chat completions endpoint")
    parser.add_argument("--tree-only", action="store_true", help="Disable LLM sizing and run pure Tree(A) at 3% size")
    parser.add_argument("--allow-premarket", action="store_true", help="Allow entry window starting 08:00 ET (default 09:30 ET for native Bracket)")
    parser.add_argument("--skip-intel-fetch", action="store_true", help="Use local cached intel JSON without syncing Drive")
    parser.add_argument("--allow-bearish", action="store_true", help="Allow entries when market_regime is bearish (still enforces event_risk/min_atr)")
    parser.add_argument("--bearish-size-mult", type=float, default=1.0, help="Position size multiplier in bearish regime when --allow-bearish is set (default 1.0)")
    args = parser.parse_args()

    dry_run = not args.live_paper
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Tree calibrator not found: {MODEL_PATH}. Run scripts/export_tree_calibrator.py first.")

    bundle = joblib.load(MODEL_PATH)
    print(f"Loaded Tree calibrator: {MODEL_PATH.name} (backbone={bundle['backbone']}, thr_A={bundle['thresholds']['expected_r_A']:+.5f})")

    if args.once:
        run_trading_cycle(
            bundle=bundle,
            llm_url=args.llm_url,
            dry_run=dry_run,
            tree_only=args.tree_only,
            allow_premarket=args.allow_premarket,
            skip_intel_fetch=args.skip_intel_fetch,
            allow_bearish=args.allow_bearish,
            bearish_size_mult=args.bearish_size_mult,
        )
        return

    print(
        f"Starting Paper Trading daemon (mode={'DRY_RUN' if dry_run else 'LIVE_PAPER'}, "
        f"allow_bearish={args.allow_bearish}, bearish_mult={args.bearish_size_mult:.2f}x, tz={config.MARKET_TIMEZONE}) ..."
    )
    while True:
        now_et = datetime.now(ET_TZ)
        hhmm = now_et.strftime("%H:%M")
        in_session = now_et.weekday() < 5 and config.EXTENDED_SESSION_START <= hhmm <= "20:05"
        if in_session:
            try:
                run_trading_cycle(
                    bundle=bundle,
                    llm_url=args.llm_url,
                    dry_run=dry_run,
                    tree_only=args.tree_only,
                    allow_premarket=args.allow_premarket,
                    skip_intel_fetch=args.skip_intel_fetch,
                    allow_bearish=args.allow_bearish,
                    bearish_size_mult=args.bearish_size_mult,
                )
            except Exception as exc:
                print(f"[error] trading cycle failed: {exc}")
        else:
            print(f"[{now_et.strftime('%Y-%m-%d %H:%M %Z')}] Outside Mon-Fri 04:00-20:05 ET session, idling ...")

        time.sleep(seconds_until_next_15m_bar())


if __name__ == "__main__":
    main()
