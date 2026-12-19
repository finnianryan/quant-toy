"""Stage 7a: Live 15m market data, LLM signal & outcome collection flywheel.

Runs on the GCP quant server (`c3-standard-4`) against local `llama-server`
(`http://127.0.0.1:8080/v1/chat/completions`).

For every 15m bar close in US extended hours (04:00-20:00 ET, Mon-Fri):
1. Refreshes rolling 90d daily + 45d 15m bars from Alpaca into `data/raw/`.
2. Computes exact training-aligned features via `build_features.process_symbol`.
3. Builds exact SFT prompt via `build_dataset.format_user_prompt`.
4. Queries local `llama-server` (`Qwen3-4B-Instruct-2507` Q4_K_M) for JSON signal.
5. Captures live bid/ask quote & spread_bps via Alpaca `StockLatestQuoteRequest`.
6. Appends deduplicated records to `data/live_collection/<date_et>_signals.jsonl`.
7. Backfills realized Triple Barrier outcomes (+2.0 ATR / -1.0 ATR / 18 bars)
   into `data/live_collection/<date_et>_labeled.jsonl` once bars mature.

Usage:
    python scripts/collect_live_data.py --once
    python scripts/collect_live_data.py --loop
"""

from __future__ import annotations

import argparse
import html
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from scripts.build_dataset import SYSTEM_PROMPT, format_user_prompt
from scripts.build_features import (
    get_valid_trading_dates,
    load_benchmark_context,
    process_symbol,
)
from scripts.fetch_history import fetch_chunked_bars, resolve_feed

ET_TZ = ZoneInfo(config.MARKET_TIMEZONE)
LIVE_DIR = config.DATA_DIR / "live_collection"
DEFAULT_LLM_URL = os.getenv("LLM_SERVER_URL", "http://127.0.0.1:8080/v1/chat/completions")
EXPECTED_KEYS = ("analysis", "setup_grade", "action")
ACTION_SEVERITY = {
    "NONE": 0,
    "HALVE_SIZE": 1,
    "BLOCK_BUY": 2,
    "BLOCK_ALL_BUY": 2,
}


INTEL_SUFFIXES = (".json", ".md")


def _is_intel_filename(name: str) -> bool:
    low = name.lower()
    return any(low.endswith(ext) for ext in INTEL_SUFFIXES)


def _extract_intel_json(raw_text: str) -> dict[str, Any] | None:
    """Parse intel JSON from raw JSON text or Markdown (including ```json fenced blocks)."""
    t = (raw_text or "").strip()
    if not t:
        return None
    # 1) Direct JSON
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # 2) Fenced ```json ... ``` or ``` ... ``` block
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # 3) Fallback: outermost { ... } slice
    start = t.find("{")
    end = t.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(t[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _intel_sort_key(date_hint: str, name: str) -> tuple[str, str]:
    """Sort intel files newest-first by YYYY-MM-DD prefix (or parent folder) then filename."""
    m = re.match(r"^(\d{4}-\d{2}-\d{2})", name)
    date_part = m.group(1) if m else date_hint
    stem = Path(name).stem
    # Prefer .md over .json only as tie-breaker when identical stem
    ext_rank = "1" if name.lower().endswith(".md") else "0"
    return (date_part, f"{stem}_{ext_rank}")


def _find_latest_archive_json(archive_dir: Path) -> Path | None:
    """Find the latest .md/.json intel file inside archive_dir (supports flat YYYY-MM-DD_* and YYYY-MM-DD/ subdirs)."""
    if not archive_dir.exists():
        return None
    candidates: list[tuple[tuple[str, str], float, Path]] = []
    # Flat files directly under archive_dir (e.g. 2026-12-15_03_rth_open_2210.md)
    for f in archive_dir.iterdir():
        if f.is_file() and _is_intel_filename(f.name):
            candidates.append((_intel_sort_key("", f.name), f.stat().st_mtime, f))
    # Nested YYYY-MM-DD/ subdirectories
    for d in archive_dir.iterdir():
        if d.is_dir() and len(d.name) == 10 and d.name[4] == "-":
            for f in d.iterdir():
                if f.is_file() and _is_intel_filename(f.name):
                    candidates.append((_intel_sort_key(d.name, f.name), f.stat().st_mtime, f))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def _unique_tmp_path(target: Path) -> Path:
    """Return a process- and call-unique temp path to avoid multi-service races."""
    return target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(target)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(target)
    finally:
        tmp_path.unlink(missing_ok=True)


def _sync_archive_via_gdrive(archive_dir: Path) -> Path | None:
    """Query Drive intel_archive/ via gdrive CLI and download the latest .md/.json (flat or nested)."""
    folder_id = config.INTEL_ARCHIVE_FOLDER_ID
    if not folder_id or not shutil.which("gdrive"):
        return None
    res = subprocess.run(
        ["gdrive", "readonly", "ls", folder_id, "--json", "--max", "50"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode != 0:
        print(f"[intel] gdrive ls archive failed (rc={res.returncode}): {res.stderr.strip()[:160]}")
        return None
    items = json.loads(res.stdout or "[]")
    if isinstance(items, dict):
        items = items.get("files") or items.get("items") or []

    # Collect flat intel files + files inside top 3 YYYY-MM-DD subfolders
    candidates: list[tuple[tuple[str, str], str, str, str]] = []
    for it in items:
        name = str(it.get("name", "")).strip()
        fid = str(it.get("id", "")).strip()
        if not fid or str(it.get("mimeType", "")).endswith("folder"):
            continue
        if _is_intel_filename(name):
            candidates.append((_intel_sort_key("", name), "", fid, name))

    date_folders = sorted(
        [
            it for it in items
            if str(it.get("mimeType", "")).endswith("folder")
            and len(str(it.get("name", ""))) == 10
            and str(it.get("name", ""))[4] == "-"
        ],
        key=lambda it: str(it.get("name", "")),
        reverse=True,
    )
    for folder in date_folders[:3]:
        sub_id = str(folder.get("id", "")).strip()
        sub_name = str(folder.get("name", "")).strip()
        if not sub_id:
            continue
        sub_res = subprocess.run(
            ["gdrive", "readonly", "ls", sub_id, "--json", "--max", "30"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if sub_res.returncode != 0:
            continue
        sub_items = json.loads(sub_res.stdout or "[]")
        if isinstance(sub_items, dict):
            sub_items = sub_items.get("files") or sub_items.get("items") or []
        for it in sub_items:
            name = str(it.get("name", "")).strip()
            fid = str(it.get("id", "")).strip()
            if fid and _is_intel_filename(name):
                candidates.append((_intel_sort_key(sub_name, name), sub_name, fid, name))

    candidates.sort(key=lambda c: c[0], reverse=True)
    for _, sub_name, target_id, target_name in candidates[:5]:
        out_dir = (archive_dir / sub_name) if sub_name else archive_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / target_name
        tmp_path = _unique_tmp_path(out_path)
        try:
            dl = subprocess.run(
                ["gdrive", "readonly", "download", target_id, "--out", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if dl.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
                if _extract_intel_json(tmp_path.read_text(encoding="utf-8", errors="ignore")) is not None:
                    tmp_path.replace(out_path)
                    return out_path
        finally:
            tmp_path.unlink(missing_ok=True)
    return None


def _parse_embedded_folder_entries(page_html: str) -> list[tuple[str, str, bool]]:
    """Parse (id, name, is_folder) entries from Google Drive public embeddedfolderview HTML."""
    entries: list[tuple[str, str, bool]] = []
    # Each entry block contains a link to /drive/folders/<ID> or /file/d/<ID> and a flip-entry-title
    pattern = re.compile(
        r'href="https://drive\.google\.com/(drive/folders|file/d)/([A-Za-z0-9_-]+)[^"]*".*?'
        r'class="flip-entry-title">([^<]+)<',
        re.DOTALL,
    )
    seen: set[str] = set()
    for kind, item_id, raw_name in pattern.findall(page_html):
        if item_id in seen:
            continue
        seen.add(item_id)
        name = html.unescape(raw_name).strip()
        entries.append((item_id, name, kind == "drive/folders"))
    return entries


def _sync_archive_via_public_share(archive_dir: Path) -> Path | None:
    """Fetch latest .md/.json intel file (flat or in YYYY-MM-DD/ subdir) from publicly shared intel_archive."""
    folder_id = config.INTEL_ARCHIVE_FOLDER_ID
    if not folder_id:
        return None
    headers = {"User-Agent": "Mozilla/5.0 (compatible; QuantIntelBot/1.0)"}
    root_url = f"https://drive.google.com/embeddedfolderview?id={folder_id}"
    resp = requests.get(root_url, headers=headers, timeout=20)
    if resp.status_code != 200:
        print(f"[intel] public folder fetch failed (http={resp.status_code}); check if intel_archive is shared")
        return None
    entries = _parse_embedded_folder_entries(resp.text)

    candidates: list[tuple[tuple[str, str], str, str, str]] = []
    # 1) Flat files directly inside intel_archive/ (e.g. 2026-12-15_03_rth_open_2210.md)
    for fid, name, is_dir in entries:
        if not is_dir and _is_intel_filename(name):
            candidates.append((_intel_sort_key("", name), "", fid, name))

    # 2) Nested YYYY-MM-DD/ subfolders (legacy structure)
    date_folders = sorted(
        [
            (fid, name)
            for fid, name, is_dir in entries
            if is_dir and len(name) == 10 and name[4] == "-" and name[7] == "-"
        ],
        key=lambda x: x[1],
        reverse=True,
    )
    for sub_id, sub_name in date_folders[:3]:
        sub_resp = requests.get(
            f"https://drive.google.com/embeddedfolderview?id={sub_id}",
            headers=headers,
            timeout=20,
        )
        if sub_resp.status_code != 200:
            continue
        sub_entries = _parse_embedded_folder_entries(sub_resp.text)
        for fid, name, is_dir in sub_entries:
            if not is_dir and _is_intel_filename(name):
                candidates.append((_intel_sort_key(sub_name, name), sub_name, fid, name))

    candidates.sort(key=lambda c: c[0], reverse=True)
    # If Drive has duplicate files with the exact same top filename (e.g. manual re-run),
    # inspect all duplicates of the top key and pick the one with the latest generated_at_utc.
    best_payload_ts = ""
    best_out_path: Path | None = None
    best_text: str | None = None
    top_key = candidates[0][0] if candidates else None
    for sort_key, sub_name, file_id, file_name in candidates[:6]:
        if best_out_path is not None and sort_key != top_key:
            break
        dl_url = f"https://drive.google.com/uc?export=download&id={file_id}"
        dl_resp = requests.get(dl_url, headers=headers, timeout=25)
        if dl_resp.status_code != 200:
            continue
        parsed = _extract_intel_json(dl_resp.text)
        if parsed is None:
            continue
        gen_ts = str(parsed.get("generated_at_utc", "")).strip()
        if best_out_path is None or gen_ts >= best_payload_ts:
            best_payload_ts = gen_ts
            out_dir = (archive_dir / sub_name) if sub_name else archive_dir
            best_out_path = out_dir / file_name
            best_text = dl_resp.text
            top_key = sort_key
    if best_out_path is not None and best_text is not None:
        _atomic_write_text(best_out_path, best_text)
        return best_out_path
    return None


def _sync_intel_source() -> tuple[bool, Path | None]:
    """Plan A: sync intel_archive/ from Drive and return (fetched, latest_intel_path)."""
    archive_dir = config.INTEL_ARCHIVE_LOCAL_DIR
    archive_dir.mkdir(parents=True, exist_ok=True)
    local_fallback = config.INTEL_LOCAL_PATH

    if config.INTEL_FETCH_CMD:
        try:
            cmd = config.INTEL_FETCH_CMD.format(
                folder_id=config.INTEL_ARCHIVE_FOLDER_ID,
                archive_dir=str(archive_dir),
                file_id=config.INTEL_DRIVE_FILE_ID,
                out=str(local_fallback),
            )
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=45)
            if res.returncode == 0:
                latest = _find_latest_archive_json(archive_dir)
                if latest is not None:
                    return True, latest
                if local_fallback.exists():
                    return True, local_fallback
            else:
                print(f"[intel] custom fetch cmd failed (rc={res.returncode}): {res.stderr.strip()[:160]}")
        except Exception as exc:
            print(f"[intel] custom fetch cmd exception: {exc}")

    if shutil.which("rclone") and config.INTEL_RCLONE_ARCHIVE_REMOTE:
        try:
            res = subprocess.run(
                [
                    "rclone",
                    "copy",
                    config.INTEL_RCLONE_ARCHIVE_REMOTE,
                    str(archive_dir),
                    "--include",
                    "*.json",
                    "--include",
                    "*.md",
                ],
                capture_output=True,
                text=True,
                timeout=45,
            )
            if res.returncode == 0:
                latest = _find_latest_archive_json(archive_dir)
                if latest is not None:
                    return True, latest
            else:
                print(f"[intel] rclone copy archive failed (rc={res.returncode}): {res.stderr.strip()[:160]}")
        except Exception as exc:
            print(f"[intel] rclone copy exception: {exc}")

    try:
        dl_path = _sync_archive_via_gdrive(archive_dir)
        if dl_path is not None:
            return True, dl_path
    except Exception as exc:
        print(f"[intel] gdrive sync exception: {exc}")

    try:
        pub_path = _sync_archive_via_public_share(archive_dir)
        if pub_path is not None:
            return True, pub_path
    except Exception as exc:
        print(f"[intel] public share sync exception: {exc}")

    if config.INTEL_DRIVE_URL:
        try:
            resp = requests.get(config.INTEL_DRIVE_URL, timeout=20)
            resp.raise_for_status()
            _atomic_write_text(local_fallback, resp.text)
            return True, local_fallback
        except Exception as exc:
            print(f"[intel] direct URL sync exception: {exc}")

    latest_cached = _find_latest_archive_json(archive_dir)
    if latest_cached is not None:
        return False, latest_cached
    return False, (local_fallback if local_fallback.exists() else None)


def refresh_external_intel(skip_fetch: bool = False) -> dict[str, Any]:
    """Sync and validate latest external sector/event intelligence (.md or .json) with expiration guard."""
    if skip_fetch:
        fetched = False
        chosen_path = _find_latest_archive_json(config.INTEL_ARCHIVE_LOCAL_DIR)
        if chosen_path is None and config.INTEL_LOCAL_PATH.exists():
            chosen_path = config.INTEL_LOCAL_PATH
    else:
        fetched, chosen_path = _sync_intel_source()

    if chosen_path is None or not chosen_path.exists():
        return {"status": "missing", "fetched": fetched, "source_file": None, "payload": None}

    try:
        raw_text = chosen_path.read_text(encoding="utf-8")
        payload = _extract_intel_json(raw_text)
        if not isinstance(payload, dict):
            return {"status": "invalid", "fetched": fetched, "source_file": str(chosen_path.name), "payload": None}
    except Exception as exc:
        print(f"[intel] failed to parse {chosen_path}: {exc}")
        return {"status": "invalid", "fetched": fetched, "source_file": str(chosen_path.name), "payload": None}

    now_utc = datetime.now(timezone.utc)
    expires_raw = str(payload.get("expires_at_utc", "")).strip()
    is_stale = False
    if expires_raw:
        try:
            exp_dt = datetime.fromisoformat(expires_raw.replace("Z", "+00:00"))
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            is_stale = now_utc > exp_dt
        except ValueError:
            is_stale = True
    else:
        is_stale = True

    status = "stale" if is_stale else "ok"
    src_label = (
        chosen_path.name
        if chosen_path.parent.resolve() == config.INTEL_ARCHIVE_LOCAL_DIR.resolve()
        else f"{chosen_path.parent.name}/{chosen_path.name}"
    )
    return {
        "status": status,
        "fetched": fetched,
        "source_file": src_label,
        "payload": payload,
    }


def _norm_action(action: Any) -> str:
    act = str(action or "NONE").strip().upper()
    if act == "BLOCK_ALL_BUY":
        return "BLOCK_BUY"
    return act if act in {"NONE", "HALVE_SIZE", "BLOCK_BUY"} else "NONE"


def resolve_symbol_intel(
    intel_state: dict[str, Any],
    symbol: str,
    close_time_et: str,
) -> dict[str, Any]:
    """Merge global, sector, and symbol overrides using strictest-wins precedence."""
    status = intel_state.get("status", "missing")
    payload = intel_state.get("payload")
    base = {
        "status": status,
        "run_slot": payload.get("run_slot") if isinstance(payload, dict) else None,
        "generated_at_utc": payload.get("generated_at_utc") if isinstance(payload, dict) else None,
        "action_override": "NONE",
        "size_mult": 1.0,
        "override_event_risk": False,
        "reasons": [],
    }
    if status != "ok" or not isinstance(payload, dict):
        return base

    best_action = "NONE"
    reasons: list[str] = []

    def _apply(act_raw: Any, reason_tag: str, valid_until: str | None = None) -> None:
        nonlocal best_action
        if valid_until and close_time_et and close_time_et > valid_until:
            return
        act = _norm_action(act_raw)
        if act == "NONE":
            return
        reasons.append(reason_tag)
        if ACTION_SEVERITY.get(act, 0) > ACTION_SEVERITY.get(best_action, 0):
            best_action = act

    # 1) Global regime
    g_reg = payload.get("global_regime") or {}
    if isinstance(g_reg, dict):
        _apply(g_reg.get("action_override"), f"global:{g_reg.get('risk_level', 'ELEVATED')}")

    # 2) Sector impacts
    for sec in payload.get("sector_impacts") or []:
        if not isinstance(sec, dict):
            continue
        affected = {str(s).strip().upper() for s in (sec.get("affected_symbols") or [])}
        if symbol.upper() in affected:
            ev_type = str(sec.get("event_type") or sec.get("sector") or "sector").strip()
            _apply(sec.get("action_override"), f"sector:{ev_type}", sec.get("valid_until_et"))

    # 3) Symbol-specific override
    sym_map = payload.get("symbol_overrides") or {}
    if isinstance(sym_map, dict):
        s_ov = sym_map.get(symbol.upper())
        if isinstance(s_ov, dict):
            ev_type = str(s_ov.get("event_type") or "symbol").strip()
            _apply(s_ov.get("action_override"), f"symbol:{ev_type}", s_ov.get("valid_until_et"))

    base["action_override"] = best_action
    base["size_mult"] = 0.0 if best_action == "BLOCK_BUY" else (0.5 if best_action == "HALVE_SIZE" else 1.0)
    base["override_event_risk"] = best_action == "BLOCK_BUY"
    base["reasons"] = reasons
    return base


def load_event_calendars_safe() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load earnings/macro calendars if present, else return empty DataFrames."""
    earn_path = config.EVENTS_DIR / "earnings_calendar.parquet"
    macro_path = config.EVENTS_DIR / "macro_calendar.parquet"
    earn_df = pd.read_parquet(earn_path) if earn_path.exists() else pd.DataFrame()
    macro_df = pd.read_parquet(macro_path) if macro_path.exists() else pd.DataFrame()
    return earn_df, macro_df


def _atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    """Atomically write a Parquet file via a process-unique temp file + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(target)
    try:
        df.to_parquet(tmp_path, index=False)
        tmp_path.replace(target)
    finally:
        tmp_path.unlink(missing_ok=True)


def refresh_rolling_bars(data_client: StockHistoricalDataClient) -> None:
    """Fetch rolling 90d daily and 45d 15m bars for all symbols + benchmarks."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    feed = resolve_feed(config.ALPACA_DATA_FEED)
    now_utc = datetime.now(timezone.utc)
    start_1d = now_utc - timedelta(days=140)
    start_15m = now_utc - timedelta(days=50)

    for sym in config.SYMBOLS:
        df_1d = fetch_chunked_bars(
            client=data_client,
            symbol=sym,
            timeframe=TimeFrame.Day,
            is_intraday=False,
            start=start_1d,
            end=now_utc,
            feed=feed,
        )
        if not df_1d.empty:
            _atomic_write_parquet(df_1d, config.RAW_DIR / f"{sym}_1d.parquet")

        df_15m = fetch_chunked_bars(
            client=data_client,
            symbol=sym,
            timeframe=TimeFrame(15, TimeFrameUnit.Minute),
            is_intraday=True,
            start=start_15m,
            end=now_utc,
            feed=feed,
            chunk_days=60,
        )
        if not df_15m.empty:
            _atomic_write_parquet(df_15m, config.RAW_DIR / f"{sym}_15m.parquet")


def fetch_live_quotes(data_client: StockHistoricalDataClient) -> dict[str, dict[str, float | None]]:
    """Fetch latest bid/ask spread snapshot for all trade symbols."""
    quotes_map: dict[str, dict[str, float | None]] = {}
    try:
        req = StockLatestQuoteRequest(
            symbol_or_symbols=config.TRADE_SYMBOLS,
            feed=resolve_feed(config.ALPACA_DATA_FEED),
        )
        resp = data_client.get_stock_latest_quote(req)
        for sym in config.TRADE_SYMBOLS:
            q = resp.get(sym)
            if q is None:
                continue
            bid = float(q.bid_price or 0.0)
            ask = float(q.ask_price or 0.0)
            mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else None
            spread_bps = ((ask - bid) / mid) * 10000.0 if mid else None
            quotes_map[sym] = {
                "bid": bid if bid > 0 else None,
                "ask": ask if ask > 0 else None,
                "spread_bps": round(spread_bps, 2) if spread_bps is not None else None,
            }
    except Exception as exc:
        print(f"[warn] quote snapshot failed: {exc}")
    return quotes_map


def parse_llm_json(raw_text: str) -> tuple[bool, dict[str, Any]]:
    """Parse strict JSON output from local llama-server."""
    t = (raw_text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            t = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(t)
    except Exception:
        return False, {"analysis": raw_text, "setup_grade": "NONE", "action": "SKIP"}
    if not isinstance(obj, dict):
        return False, {"analysis": raw_text, "setup_grade": "NONE", "action": "SKIP"}

    key_ok = tuple(obj.keys()) == EXPECTED_KEYS
    grade = str(obj.get("setup_grade", "NONE")).strip().upper()
    action = str(obj.get("action", "SKIP")).strip().upper()
    if grade not in {"A", "B", "C", "NONE"} or action not in {"BUY", "SKIP"}:
        return False, {"analysis": str(obj.get("analysis", raw_text)), "setup_grade": "NONE", "action": "SKIP"}

    return key_ok, {
        "analysis": str(obj.get("analysis", "")).strip(),
        "setup_grade": grade,
        "action": action,
    }


def query_local_llm(user_prompt: str, llm_url: str) -> dict[str, Any]:
    """Send single-symbol prompt to local llama-server and measure latency."""
    t0 = time.perf_counter()
    payload = {
        "model": "qwen3-4b-quant",
        "temperature": 0.0,
        "max_tokens": 180,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        resp = requests.post(llm_url, json=payload, timeout=90)
        resp.raise_for_status()
        data = resp.json()
        raw_text = data["choices"][0]["message"]["content"]
        valid, parsed = parse_llm_json(raw_text)
        return {
            "ok": True,
            "json_valid": valid,
            "raw_text": raw_text,
            "parsed": parsed,
            "latency_sec": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:
        return {
            "ok": False,
            "json_valid": False,
            "raw_text": f"ERROR: {exc}",
            "parsed": {"analysis": "", "setup_grade": "NONE", "action": "SKIP"},
            "latency_sec": round(time.perf_counter() - t0, 3),
        }


def load_existing_keys(signal_file: Path) -> set[tuple[str, str]]:
    """Read already-logged (symbol, bar_close_time) keys to prevent duplicates."""
    seen: set[tuple[str, str]] = set()
    if not signal_file.exists():
        return seen
    with open(signal_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                seen.add((str(rec["symbol"]), str(rec["bar_close_time"])))
            except Exception:
                continue
    return seen


def backfill_outcomes(feature_frames: dict[str, pd.DataFrame], lookback_days: int = 7) -> int:
    """Match past live signals against mature Triple Barrier labels for SFT flywheel."""
    cutoff_date = (datetime.now(ET_TZ) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    now_utc = pd.Timestamp.now(tz="UTC")
    newly_labeled = 0

    for sig_path in sorted(LIVE_DIR.glob("*_signals.jsonl")):
        date_str = sig_path.name.replace("_signals.jsonl", "")
        if date_str < cutoff_date:
            continue

        labeled_path = LIVE_DIR / f"{date_str}_labeled.jsonl"
        done_keys = load_existing_keys(labeled_path)

        with open(sig_path, "r", encoding="utf-8") as f_in, open(labeled_path, "a", encoding="utf-8") as f_out:
            for line in f_in:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = (str(rec["symbol"]), str(rec["bar_close_time"]))
                if key in done_keys:
                    continue

                sym_df = feature_frames.get(rec["symbol"])
                if sym_df is None or sym_df.empty:
                    continue

                bar_ts = pd.Timestamp(rec["bar_close_time"])
                match = sym_df.loc[sym_df["bar_close_time"] == bar_ts]
                if match.empty:
                    continue

                row = match.iloc[0]
                bars_elapsed = int((sym_df["bar_close_time"] > bar_ts).loc[sym_df["date_et"] == row["date_et"]].sum())
                day_closed = now_utc >= pd.Timestamp(f"{row['date_et']} 20:00:00", tz=ET_TZ).tz_convert("UTC")
                if bars_elapsed < config.TRIPLE_BARRIER["max_holding_bars"] and not day_closed:
                    continue

                rec["realized_outcome"] = {
                    "tb_label": int(row["tb_label"]),
                    "tb_hit_bars": int(row["tb_hit_bars"]),
                    "tb_fwd_ret_pct": round(float(row["tb_fwd_ret_pct"]), 6),
                    "mature_reason": "horizon_18bars" if bars_elapsed >= config.TRIPLE_BARRIER["max_holding_bars"] else "eod_flat",
                }
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_keys.add(key)
                newly_labeled += 1

    return newly_labeled


def run_collection_cycle(
    llm_url: str,
    skip_llm: bool = False,
    fast_filter: bool = False,
    skip_intel_fetch: bool = False,
) -> None:
    """Execute one full refresh -> feature -> LLM inference -> outcome backfill cycle."""
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    intel_state = refresh_external_intel(skip_fetch=skip_intel_fetch)
    intel_payload = intel_state.get("payload") or {}
    g_reg = intel_payload.get("global_regime") or {}
    print(
        f"[intel] status={intel_state['status']} | fetched={intel_state['fetched']} | "
        f"src={intel_state.get('source_file')} | slot={intel_payload.get('run_slot')} | "
        f"global={g_reg.get('risk_level')}/{g_reg.get('action_override')} | "
        f"symbol_overrides={len(intel_payload.get('symbol_overrides') or {})}"
    )

    data_client = StockHistoricalDataClient(
        api_key=config.APCA_API_KEY_ID,
        secret_key=config.APCA_API_SECRET_KEY,
    )

    t_start = time.perf_counter()
    print(f"[{datetime.now(ET_TZ).strftime('%Y-%m-%d %H:%M:%S %Z')}] Refreshing Alpaca bars ...")
    refresh_rolling_bars(data_client)
    quotes = fetch_live_quotes(data_client)

    valid_dates, _ = (
        get_valid_trading_dates(include_today=True)
        if "include_today" in inspect.signature(get_valid_trading_dates).parameters
        else get_valid_trading_dates()
    )
    bench_1d, bench_15m = load_benchmark_context(valid_dates)
    earn_df, macro_df = load_event_calendars_safe()

    feature_frames: dict[str, pd.DataFrame] = {}
    new_signals = 0
    seen_cache: dict[Path, set[tuple[str, str]]] = {}

    for sym in config.TRADE_SYMBOLS:
        try:
            df = process_symbol(sym, valid_dates, bench_1d, bench_15m, earn_df, macro_df)
        except Exception as exc:
            print(f"[warn] process_symbol failed for {sym}: {exc}")
            continue
        if df.empty:
            continue

        feature_frames[sym] = df
        now_ts = pd.Timestamp.now(tz="UTC")
        closed_df = df[df["bar_close_time"] <= now_ts]
        if closed_df.empty:
            continue
        latest = closed_df.iloc[-1].to_dict()
        bar_close_iso = pd.Timestamp(latest["bar_close_time"]).isoformat()
        date_et = str(latest["date_et"])
        sig_file = LIVE_DIR / f"{date_et}_signals.jsonl"

        if sig_file not in seen_cache:
            seen_cache[sig_file] = load_existing_keys(sig_file)

        if (sym, bar_close_iso) in seen_cache[sig_file]:
            continue

        sym_intel = resolve_symbol_intel(intel_state, sym, str(latest["close_time_et"]))
        if sym_intel["override_event_risk"]:
            intel_tag = "intel:" + ",".join(sym_intel["reasons"] or ["block_buy"])
            if latest.get("event_risk") == "high" and latest.get("event_detail") not in {None, "", "none"}:
                latest["event_detail"] = f"{latest['event_detail']};{intel_tag}"
            else:
                latest["event_risk"] = "high"
                latest["event_detail"] = intel_tag

        user_prompt = format_user_prompt(latest)
        rule_skip_reason = None
        if latest.get("event_risk") == "high":
            rule_skip_reason = f"rule_filter:high_event_risk({latest.get('event_detail')})"
        elif latest.get("market_regime") == "bearish":
            rule_skip_reason = "rule_filter:bearish_market_regime"
        elif not bool(latest.get("passes_min_atr", True)):
            rule_skip_reason = "rule_filter:below_min_atr"

        if skip_llm:
            llm_res = {"ok": True, "json_valid": False, "raw_text": "", "parsed": {"analysis": "", "setup_grade": "NONE", "action": "SKIP"}, "latency_sec": 0.0}
        elif fast_filter and rule_skip_reason:
            llm_res = {
                "ok": True,
                "json_valid": True,
                "raw_text": "",
                "parsed": {"analysis": rule_skip_reason, "setup_grade": "NONE", "action": "SKIP"},
                "latency_sec": 0.0,
            }
        else:
            llm_res = query_local_llm(user_prompt, llm_url)

        record = {
            "collected_at_utc": datetime.now(timezone.utc).isoformat(),
            "symbol": sym,
            "date_et": date_et,
            "close_time_et": str(latest["close_time_et"]),
            "bar_close_time": bar_close_iso,
            "close_price": round(float(latest["close"]), 4),
            "atr14": round(float(latest["atr14"]), 4) if pd.notna(latest["atr14"]) else None,
            "quote": quotes.get(sym, {}),
            "external_intel": sym_intel,
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "llm_prediction": llm_res["parsed"],
            "llm_json_valid": llm_res["json_valid"],
            "llm_latency_sec": llm_res["latency_sec"],
            "llm_raw_text": llm_res["raw_text"],
        }

        with open(sig_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        seen_cache[sig_file].add((sym, bar_close_iso))
        new_signals += 1

        pred = llm_res["parsed"]
        print(f"  {sym:5s} | {latest['close_time_et']} ET | grade={pred['setup_grade']:4s} action={pred['action']:4s} | {llm_res['latency_sec']:.2f}s")

    labeled_cnt = backfill_outcomes(feature_frames)
    elapsed = time.perf_counter() - t_start
    print(f"Cycle done in {elapsed:.1f}s | new_signals={new_signals} | newly_labeled={labeled_cnt}")


def seconds_until_next_15m_bar() -> float:
    """Sleep until 10 seconds after the next 15-minute bar boundary."""
    now = datetime.now(ET_TZ)
    minute_block = ((now.minute // 15) + 1) * 15
    target = now.replace(minute=0, second=10, microsecond=0) + timedelta(minutes=minute_block)
    return max(1.0, (target - now).total_seconds())


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 15m market data & LLM signal collector")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--once", action="store_true", help="Run a single collection & backfill cycle and exit")
    group.add_argument("--loop", action="store_true", help="Run continuously on 15m bar closes (Mon-Fri 04:00-20:00 ET)")
    parser.add_argument("--llm-url", default=DEFAULT_LLM_URL, help="Local llama-server chat completions endpoint")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM query (data & feature collection only)")
    parser.add_argument("--fast-filter", action="store_true", help="Skip LLM on deterministic SKIP bars (bearish/high event/low ATR)")
    parser.add_argument("--skip-intel-fetch", action="store_true", help="Read local latest_sector_intel.json without fetching from Drive")
    args = parser.parse_args()

    if args.once:
        run_collection_cycle(
            args.llm_url,
            skip_llm=args.skip_llm,
            fast_filter=args.fast_filter,
            skip_intel_fetch=args.skip_intel_fetch,
        )
        return

    print(f"Starting 15m collection daemon (timezone={config.MARKET_TIMEZONE}) ...")
    while True:
        now_et = datetime.now(ET_TZ)
        hhmm = now_et.strftime("%H:%M")
        in_session = now_et.weekday() < 5 and config.EXTENDED_SESSION_START <= hhmm <= "20:05"
        if in_session:
            try:
                run_collection_cycle(
                    args.llm_url,
                    skip_llm=args.skip_llm,
                    fast_filter=args.fast_filter,
                    skip_intel_fetch=args.skip_intel_fetch,
                )
            except Exception as exc:
                print(f"[error] cycle failed: {exc}")
        else:
            print(f"[{now_et.strftime('%Y-%m-%d %H:%M %Z')}] Outside Mon-Fri 04:00-20:05 ET session, idling ...")

        sleep_sec = seconds_until_next_15m_bar()
        time.sleep(sleep_sec)


if __name__ == "__main__":
    main()
