"""Stage 7b: Export Alpaca Paper realized fills and sync live_collection/ to Google Drive via Apps Script Web App.

Features:
1. Fetches closed/filled orders from Alpaca Paper API for the last N days and writes
   date-partitioned `YYYY-MM-DD_fills.jsonl` (actual fill prices, TP/SL child legs, slippage).
2. Scans `data/live_collection/` for `*_signals.jsonl`, `*_labeled.jsonl`, `*_trades.jsonl`,
   `*_fills.jsonl`, and `open_positions.json`.
3. Uses SHA-256 local state (`.drive_sync_state.json`) to upload only new or modified files.
4. Compresses payloads with gzip + base64 and POSTs to the user's Google Apps Script Web App,
   which updates existing files in-place inside `MyDrive/quant_sft/quant_live_backup/`.

Usage:
    python scripts/sync_live_to_drive.py --dry-run
    python scripts/sync_live_to_drive.py
    python scripts/sync_live_to_drive.py --all
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

ET_TZ = ZoneInfo(config.MARKET_TIMEZONE)
LIVE_DIR = config.DATA_DIR / "live_collection"
SYNC_STATE_PATH = LIVE_DIR / ".drive_sync_state.json"

TARGET_SUFFIXES = ("_signals.jsonl", "_labeled.jsonl", "_trades.jsonl", "_fills.jsonl")
EXTRA_FILES = ("open_positions.json",)


def _to_iso(dt: Any) -> str | None:
    if dt is None:
        return None
    if isinstance(dt, datetime):
        return dt.isoformat()
    return str(dt)


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _serialize_order(ord_obj: Any) -> dict[str, Any]:
    legs_out = []
    for leg in getattr(ord_obj, "legs", None) or []:
        legs_out.append({
            "order_id": str(leg.id),
            "side": str(leg.side),
            "order_type": str(leg.order_type),
            "status": str(leg.status),
            "limit_price": _to_float(leg.limit_price),
            "stop_price": _to_float(leg.stop_price),
            "filled_qty": _to_float(leg.filled_qty),
            "filled_avg_price": _to_float(leg.filled_avg_price),
            "filled_at": _to_iso(leg.filled_at),
        })

    return {
        "order_id": str(ord_obj.id),
        "client_order_id": str(ord_obj.client_order_id) if getattr(ord_obj, "client_order_id", None) else None,
        "symbol": str(ord_obj.symbol).upper(),
        "side": str(ord_obj.side),
        "order_class": str(ord_obj.order_class),
        "order_type": str(ord_obj.order_type),
        "status": str(ord_obj.status),
        "qty": _to_float(ord_obj.qty),
        "filled_qty": _to_float(ord_obj.filled_qty),
        "filled_avg_price": _to_float(ord_obj.filled_avg_price),
        "limit_price": _to_float(ord_obj.limit_price),
        "stop_price": _to_float(ord_obj.stop_price),
        "submitted_at": _to_iso(ord_obj.submitted_at),
        "filled_at": _to_iso(ord_obj.filled_at),
        "canceled_at": _to_iso(ord_obj.canceled_at),
        "legs": legs_out,
    }


def export_alpaca_fills(days: int = 3) -> int:
    """Fetch closed/filled orders from Alpaca Paper and write date-partitioned *_fills.jsonl."""
    if not config.APCA_API_KEY_ID or not config.APCA_API_SECRET_KEY:
        print("[fills] skipped: APCA_API_KEY_ID / APCA_API_SECRET_KEY not set")
        return 0

    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    client = TradingClient(
        api_key=config.APCA_API_KEY_ID,
        secret_key=config.APCA_API_SECRET_KEY,
        paper=config.APCA_PAPER,
    )
    after_utc = datetime.now(timezone.utc) - timedelta(days=days)
    req = GetOrdersRequest(
        status=QueryOrderStatus.CLOSED,
        after=after_utc,
        nested=True,
        limit=500,
    )
    orders = client.get_orders(filter=req)

    by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ord_obj in orders:
        ts = ord_obj.filled_at or ord_obj.submitted_at
        if ts is None:
            continue
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        date_et = ts.astimezone(ET_TZ).strftime("%Y-%m-%d")
        by_date[date_et].append(_serialize_order(ord_obj))

    written_files = 0
    for date_et, records in sorted(by_date.items()):
        records.sort(key=lambda r: (r.get("submitted_at") or "", r.get("order_id") or ""))
        out_path = LIVE_DIR / f"{date_et}_fills.jsonl"
        content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        if out_path.exists() and out_path.read_text(encoding="utf-8") == content:
            continue
        out_path.write_text(content, encoding="utf-8")
        written_files += 1
        print(f"[fills] wrote {out_path.name} ({len(records)} orders)")

    if written_files == 0:
        print(f"[fills] no new closed orders in last {days} days (total fetched={len(orders)})")
    return written_files


def load_sync_state() -> dict[str, dict[str, Any]]:
    if not SYNC_STATE_PATH.exists():
        return {}
    try:
        data = json.loads(SYNC_STATE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_sync_state(state: dict[str, dict[str, Any]]) -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = SYNC_STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(SYNC_STATE_PATH)


def collect_candidate_files(days: int, sync_all: bool) -> list[Path]:
    if not LIVE_DIR.exists():
        return []
    cutoff_date = (datetime.now(ET_TZ) - timedelta(days=days)).strftime("%Y-%m-%d")
    cutoff_ts = (datetime.now(timezone.utc) - timedelta(days=days)).timestamp()

    files: list[Path] = []
    for p in sorted(LIVE_DIR.iterdir()):
        if not p.is_file():
            continue
        name = p.name
        if name in EXTRA_FILES:
            files.append(p)
            continue
        if not name.endswith(TARGET_SUFFIXES):
            continue
        if sync_all:
            files.append(p)
            continue
        # Match either recent date prefix or recent mtime (e.g. backfilled labeled files)
        date_prefix = name[:10]
        is_recent_date = len(date_prefix) == 10 and date_prefix[4] == "-" and date_prefix >= cutoff_date
        is_recent_mtime = p.stat().st_mtime >= cutoff_ts
        if is_recent_date or is_recent_mtime:
            files.append(p)
    return files


def upload_file_via_webhook(
    webhook_url: str,
    token: str,
    file_path: Path,
    timeout_sec: int = 60,
) -> dict[str, Any]:
    raw_bytes = file_path.read_bytes()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
    payload = {
        "token": token,
        "filename": file_path.name,
        "mime_type": "application/json" if file_path.suffix == ".json" else "text/plain",
        "encoding": "gzip+base64",
        "content_b64_gz": base64.b64encode(gz_bytes).decode("ascii"),
        "raw_bytes": len(raw_bytes),
    }
    resp = requests.post(webhook_url, json=payload, timeout=timeout_sec, allow_redirects=True)
    resp.raise_for_status()
    try:
        body = resp.json()
    except Exception as exc:
        raise RuntimeError(f"Non-JSON response (status={resp.status_code}): {resp.text[:240]}") from exc
    if not body.get("ok"):
        raise RuntimeError(f"Webhook rejected {file_path.name}: {body}")
    return body


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Alpaca fills and sync live_collection/ to Drive via Apps Script")
    parser.add_argument("--days", type=int, default=3, help="Lookback days for fills export & incremental sync (default: 3)")
    parser.add_argument("--all", action="store_true", help="Sync all matching files in live_collection/ regardless of age")
    parser.add_argument("--force", action="store_true", help="Upload even if SHA-256 matches last synced state")
    parser.add_argument("--no-fills", action="store_true", help="Skip Alpaca closed orders export")
    parser.add_argument("--dry-run", action="store_true", help="List files that would be uploaded without calling webhook")
    args = parser.parse_args()

    if not args.no_fills:
        try:
            export_alpaca_fills(days=args.days)
        except Exception as exc:
            print(f"[warn] Alpaca fills export failed (continuing sync): {exc}")

    candidates = collect_candidate_files(days=args.days, sync_all=args.all)
    if not candidates:
        print(f"[sync] no files found in {LIVE_DIR}")
        return

    state = load_sync_state()
    to_upload: list[tuple[Path, str, int]] = []
    for p in candidates:
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        prev_sha = (state.get(p.name) or {}).get("sha256")
        if not args.force and prev_sha == sha:
            continue
        to_upload.append((p, sha, len(raw)))

    print(f"[sync] scanned={len(candidates)} | changed={len(to_upload)} | mode={'DRY_RUN' if args.dry_run else 'LIVE'}")
    if not to_upload:
        print("[sync] everything up to date.")
        return

    if args.dry_run:
        for p, sha, size in to_upload:
            print(f"  [dry-run] would upload {p.name} ({size / 1024:.1f} KB, sha={sha[:10]})")
        return

    webhook_url = config.DRIVE_BACKUP_WEBHOOK_URL
    token = config.DRIVE_BACKUP_TOKEN
    if not webhook_url or not token:
        raise RuntimeError(
            "Missing DRIVE_BACKUP_WEBHOOK_URL or DRIVE_BACKUP_TOKEN in environment / .env. "
            "See docs/drive_backup_apps_script.md for setup."
        )

    ok_cnt = 0
    for p, sha, size in to_upload:
        try:
            res = upload_file_via_webhook(webhook_url, token, p)
            state[p.name] = {
                "sha256": sha,
                "size": size,
                "synced_at_utc": datetime.now(timezone.utc).isoformat(),
                "file_id": res.get("file_id"),
                "action": res.get("action"),
            }
            save_sync_state(state)
            ok_cnt += 1
            print(f"  [ok] {p.name} ({size / 1024:.1f} KB) -> {res.get('action')} id={res.get('file_id')}")
        except Exception as exc:
            print(f"  [error] upload failed for {p.name}: {exc}")

    print(f"[sync] done: {ok_cnt}/{len(to_upload)} uploaded.")


if __name__ == "__main__":
    main()
