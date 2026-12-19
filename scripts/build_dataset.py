"""Stage 4: Export cleaned SFT datasets (25% BUY : 75% SKIP) & full sequential backtest streams.

Key upgrades:
- Removes all mid-trade holding samples (Bracket Order +2.0 ATR / -1.0 ATR / 18 bars handles exits)
- Causal autoregressive JSON output: {"analysis": ..., "setup_grade": "A|B|C|NONE", "action": "BUY|SKIP"}
- Calibration-guided cleaning:
  * BUY (25%): high prior p_hat (Grade A/B) AND realized TP (+1); lucky counter-trend noise discarded
  * SKIP (75%): stratified mix of Hard Negatives (false breakouts hitting SL), high event_risk
    (earnings/FOMC/CPI/NFP), bearish/low-ATR regime blocks, and C-grade chop
- Exports untouched sequential evaluation streams (val_stream.parquet / test_stream.parquet + JSONL)
  for realistic non-overlapping backtesting against the Tabular Tree Baseline

Outputs:
    quant/data/processed/train_messages.jsonl
    quant/data/processed/val_messages.jsonl
    quant/data/processed/test_messages.jsonl
    quant/data/processed/val_stream.parquet
    quant/data/processed/test_stream.parquet
    quant/data/processed/val_stream_prompts.jsonl
    quant/data/processed/test_stream_prompts.jsonl
    quant/data/processed/dataset_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

SYSTEM_PROMPT = (
    "You are a disciplined US equity intraday technical-analysis agent (15m timeframe, long-only, "
    "fixed bracket order +2.0 ATR TP / -1.0 ATR SL / 18-bar 4.5h timeout). "
    "Analyze multi-timeframe trend alignment, dual-benchmark CAPM alpha, key price anchors (VWAP/PMH/PDH), "
    "time-of-day RVOL, volatility regime, trailing 10-bar candle microstructure, and event risk. "
    "Output ONLY a valid JSON object with keys in exact order: "
    "analysis (concise grounded technical reasoning), "
    "setup_grade (A|B|C|NONE), "
    "action (BUY for A/B setups, SKIP for C/NONE). "
    "Always SKIP when event_risk is high, market_regime is bearish, or ATR% is below friction threshold."
)


def fixed_bar_of_day(close_time_et: str) -> int:
    """Return fixed 1-based 15m slot index within 04:00-20:00 ET (1..64)."""
    hh, mm = close_time_et.split(":")
    return ((int(hh) * 60 + int(mm)) - 4 * 60) // 15


def format_user_prompt(row: dict[str, Any]) -> str:
    macd_dir = "rising" if int(row["macd_rising"]) == 1 else "falling"
    s_bench = row["sector_benchmark"]
    bod = fixed_bar_of_day(str(row["close_time_et"]))
    return (
        f"### Meta\n"
        f"symbol: {row['symbol']} | sector_bench: {s_bench} | bar_close: {row['close_time_et']} ET | "
        f"session: {'RTH' if row['is_rth'] else 'PRE'} | bar_of_day: {bod}/64\n\n"
        f"### Higher Timeframe & Dual-Benchmark CAPM\n"
        f"1d_ema20_dist: {row['d1_ema20_dist']:+.2f}% | 1d_ema50_dist: {row['d1_ema50_dist']:+.2f}% | 1d_trend: {row['d1_trend']}\n"
        f"1h_ema20_dist: {row['h1_ema20_dist']:+.2f}% | 1h_rsi14: {row['h1_rsi14']:.1f} | 1h_trend: {row['h1_trend']}\n"
        f"beta_spy: {row['beta_spy_20d']:.2f} | alpha_spy_4h: {row['alpha_spy_16bar']:+.2f}% | "
        f"alpha_qqq_4h: {row['alpha_qqq_16bar']:+.2f}% | alpha_{s_bench.lower()}_2h: {row['sector_alpha_8bar']:+.2f}%\n\n"
        f"### Key Anchors & 15m Technicals\n"
        f"vwap_dist: {row['vwap_dist']:+.2f}% | pmh_dist: {row['pm_high_dist']:+.2f}% | pml_dist: {row['pm_low_dist']:+.2f}% | "
        f"pdh_dist: {row['pd_high_dist']:+.2f}% | pdl_dist: {row['pd_low_dist']:+.2f}% | gap_vs_pdc: {row['ret_from_pd_close']:+.2f}%\n"
        f"ema9_dist: {row['ema9_dist']:+.2f}% | ema20_dist: {row['ema20_dist']:+.2f}% | "
        f"rsi14: {row['rsi14']:.1f} | macd_hist: {row['macd_hist_pct']:+.3f}% ({macd_dir}) | bb_pos: {row['bb_pos']:.2f}\n"
        f"atr14_pct: {row['atr14_pct']:.2f}% (min_ok: {'yes' if row['passes_min_atr'] else 'no'}) | "
        f"tod_rvol: {row['tod_rvol_20']:.2f}x | rolling_sharpe: {row['rolling_sharpe_20']:+.2f} | vol_regime: {row['vol_regime']}\n\n"
        f"### Recent 10 Bars (ret%, tod_rvol, body, lower_wick, upper_wick)\n"
        f"{row['recent_10_bars']}\n\n"
        f"### Macro & Event Risk\n"
        f"market_regime: {row['market_regime']} (SPY:{row['spy_regime']}, QQQ:{row['qqq_regime']}) | "
        f"event_risk: {row['event_risk']} ({row['event_detail']})"
    )


def build_analysis(row: dict[str, Any], grade: str, action: str, skip_bucket: str = "") -> str:
    """Synthesize concise, 100% factually grounded causal reasoning from observed bar features."""
    s_bench = row["sector_benchmark"]
    s_alpha = row["sector_alpha_16bar"]
    vwap = row["vwap_dist"]
    pmh = row["pm_high_dist"]
    pdh = row["pd_high_dist"]
    rvol = row["tod_rvol_20"]
    lw = row["lower_wick_3bar_max"]
    uw = row["upper_wick_3bar_max"]
    sharpe = row["rolling_sharpe_20"]

    if action == "BUY":
        cues = [f"1d:{row['d1_trend']}/1h:{row['h1_trend']}"]
        if s_alpha >= 0.15:
            cues.append(f"{s_bench} alpha {s_alpha:+.2f}%")
        if vwap >= 0:
            cues.append(f"holding above VWAP ({vwap:+.2f}%)")
        else:
            cues.append(f"reclaiming near VWAP ({vwap:+.2f}%)")
        if pmh >= 0:
            cues.append(f"above PMH ({pmh:+.2f}%)")
        elif pdh >= -0.25:
            cues.append(f"testing PDH ({pdh:+.2f}%)")
        if rvol >= 1.2:
            cues.append(f"strong {rvol:.1f}x ToD RVOL")
        if lw >= 0.30:
            cues.append(f"lower-wick rejection ({lw:.2f})")
        elif int(row["macd_rising"]) == 1:
            cues.append("MACD rising")
        tier = "high-conviction Grade A" if grade == "A" else "solid Grade B"
        return (
            f"{'; '.join(cues[:5])}; vol_regime {row['vol_regime']}, event_risk low — "
            f"{tier} 2:1 long setup."
        )

    # SKIP reasoning
    if row["event_risk"] == "high":
        return (
            f"High event_risk ({row['event_detail']}) inside 4.5h holding window; "
            f"1d:{row['d1_trend']}/1h:{row['h1_trend']}, VWAP {vwap:+.2f}% — "
            f"avoid binary gap risk, grade NONE."
        )
    if not row["passes_min_atr"]:
        return (
            f"Compressed volatility (ATR {row['atr14_pct']:.2f}% < {config.TRIPLE_BARRIER['min_atr_pct']:.2f}% floor, "
            f"ToD RVOL {rvol:.1f}x); insufficient range to clear slippage — grade NONE."
        )
    if row["market_regime"] == "bearish":
        return (
            f"Bearish macro regime (SPY:{row['spy_regime']}, QQQ:{row['qqq_regime']}); "
            f"1d:{row['d1_trend']}/1h:{row['h1_trend']}, {s_bench} alpha {s_alpha:+.2f}% — "
            f"avoid counter-trend long, grade NONE."
        )

    issues = []
    if uw >= 0.35:
        issues.append(f"upper-wick rejection ({uw:.2f})")
    if row["rsi14"] >= 70:
        issues.append(f"overextended RSI ({row['rsi14']:.1f})")
    elif row["rsi14"] <= 38:
        issues.append(f"weak RSI ({row['rsi14']:.1f})")
    if vwap < 0:
        issues.append(f"below VWAP ({vwap:+.2f}%)")
    elif vwap > 1.5:
        issues.append(f"stretched above VWAP ({vwap:+.2f}%)")
    if int(row["macd_rising"]) == 0:
        issues.append("MACD fading")
    if s_alpha < -0.15:
        issues.append(f"lagging {s_bench} ({s_alpha:+.2f}%)")
    if rvol < 0.8:
        issues.append(f"thin ToD RVOL ({rvol:.1f}x)")
    if sharpe < 0:
        issues.append(f"negative intraday Sharpe ({sharpe:+.2f})")
    if not issues:
        issues.append(f"mixed momentum (1h:{row['h1_trend']}, Sharpe {sharpe:+.2f}, RVOL {rvol:.1f}x)")

    tag = "trap/exhaustion risk" if skip_bucket == "hard_negative" else "insufficient statistical edge"
    return f"1d:{row['d1_trend']}/1h:{row['h1_trend']}; {', '.join(issues[:4])} — {tag}, grade {grade}."


def make_record(row: dict[str, Any], grade: str, action: str, bucket: str) -> dict[str, Any]:
    payload = {
        "analysis": build_analysis(row, grade, action, skip_bucket=bucket),
        "setup_grade": grade,
        "action": action,
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user_prompt(row)},
            {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "_meta": {
            "symbol": row["symbol"],
            "timestamp": str(row["timestamp"]),
            "grade": grade,
            "action": action,
            "bucket": bucket,
            "tb_label": int(row["tb_label"]),
            "p_hat": round(float(row["p_hat"]), 4),
        },
    }


def select_spaced_indices(
    indices: np.ndarray,
    quota: int,
    min_gap: int,
    rng: np.random.Generator,
    priority_scores: np.ndarray | None = None,
) -> list[int]:
    """Select up to `quota` indices keeping at least `min_gap` bars between picks.

    If priority_scores is provided, sample with higher probability for higher-scoring bars
    (e.g., high p_hat false breakouts for Hard Negatives) while preserving diversity.
    """
    if len(indices) == 0 or quota <= 0:
        return []

    if priority_scores is not None and len(indices) > 1:
        # Soft-rank ordering with controlled jitter so top candidates are favored without determinism lock-in
        scores = priority_scores.astype(np.float64)
        noise = rng.normal(0.0, max(float(np.std(scores)) * 0.35, 1e-4), size=len(scores))
        order = indices[np.argsort(-(scores + noise))]
    else:
        order = rng.permutation(indices)

    chosen: list[int] = []
    blocked: set[int] = set()
    for idx in order:
        idx_int = int(idx)
        if idx_int in blocked:
            continue
        chosen.append(idx_int)
        for offset in range(-min_gap, min_gap + 1):
            blocked.add(idx_int + offset)
        if len(chosen) >= quota:
            break
    return chosen


def sample_split_sft(
    df_split: pd.DataFrame,
    target_total: int,
    buy_ratio: float,
    min_gap: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Sample cleaned 25% BUY (A/B + realized TP) : 75% SKIP (stratified high-value negatives)."""
    buy_target = int(round(target_total * buy_ratio))
    skip_target = target_total - buy_target

    symbols = sorted(df_split["symbol"].unique())
    n_sym = len(symbols)
    records: list[dict[str, Any]] = []

    def per_sym_quota(total_q: int, i: int) -> int:
        return total_q // n_sym + (1 if i < (total_q % n_sym) else 0)

    for sym_i, sym in enumerate(symbols):
        sdf = df_split[df_split["symbol"] == sym].sort_values("timestamp").reset_index(drop=True)
        if len(sdf) < 30:
            continue

        grade = sdf["setup_grade"].to_numpy()
        tb = sdf["tb_label"].to_numpy()
        p_hat = sdf["p_hat"].to_numpy()
        ev_high = (sdf["event_risk"] == "high").to_numpy()
        regime_bear = (sdf["market_regime"] == "bearish").to_numpy()
        low_atr = (~sdf["passes_min_atr"]).to_numpy()
        lucky = sdf["is_lucky_noise"].to_numpy()

        # 1) Clean BUY positives: Grade A or B AND realized TP (+1) -> excludes lucky counter-trend noise
        q_buy = per_sym_quota(buy_target, sym_i)
        a_buy_cands = np.where((grade == "A") & (tb == 1) & (~lucky))[0]
        b_buy_cands = np.where((grade == "B") & (tb == 1) & (~lucky))[0]

        # Prioritize ~55% Grade A and ~45% Grade B (spillover if one bucket is smaller)
        q_a = min(len(a_buy_cands), int(round(q_buy * 0.55)))
        a_picks = select_spaced_indices(a_buy_cands, q_a, min_gap, rng, priority_scores=p_hat[a_buy_cands])
        q_b = q_buy - len(a_picks)
        b_picks = select_spaced_indices(b_buy_cands, q_b, min_gap, rng, priority_scores=p_hat[b_buy_cands])

        # If still short of q_buy (rare in small val/test), top up from remaining A/B TP candidates with smaller gap
        used_buy = set(a_picks + b_picks)
        if len(used_buy) < q_buy:
            rem_ab = np.array([i for i in np.concatenate([a_buy_cands, b_buy_cands]) if i not in used_buy])
            if len(rem_ab) > 0:
                extra = select_spaced_indices(rem_ab, q_buy - len(used_buy), max(1, min_gap // 2), rng)
                for idx in extra:
                    if grade[idx] == "A":
                        a_picks.append(idx)
                    else:
                        b_picks.append(idx)
                    used_buy.add(idx)

        for idx in a_picks:
            records.append(make_record(sdf.iloc[idx].to_dict(), "A", "BUY", "buy_grade_A"))
        for idx in b_picks:
            records.append(make_record(sdf.iloc[idx].to_dict(), "B", "BUY", "buy_grade_B"))

        # 2) Stratified SKIP negatives (exclude lucky noise and already-used buy bars)
        q_skip = per_sym_quota(skip_target, sym_i)
        q_hard = int(round(q_skip * 0.45))   # False breakouts / stop-loss traps (tb == -1)
        q_event = int(round(q_skip * 0.20))  # High event_risk (earnings / FOMC / CPI / NFP)
        q_guard = int(round(q_skip * 0.15))  # Bearish regime or compressed ATR
        q_chop = q_skip - q_hard - q_event - q_guard  # C-grade / timeout chop

        used_skip: set[int] = set(used_buy)

        # 2a) Event risk SKIPs (grade NONE)
        ev_cands = np.where(ev_high)[0]
        ev_cands = np.array([i for i in ev_cands if i not in used_skip], dtype=int)
        ev_picks = select_spaced_indices(ev_cands, q_event, min_gap, rng)
        used_skip.update(ev_picks)

        # 2b) Regime / Vol Guard SKIPs (grade NONE)
        guard_cands = np.where((regime_bear | low_atr) & (~ev_high) & (~lucky))[0]
        guard_cands = np.array([i for i in guard_cands if i not in used_skip], dtype=int)
        guard_picks = select_spaced_indices(guard_cands, q_guard, min_gap, rng)
        used_skip.update(guard_picks)

        # 2c) Hard Negatives: realized SL (-1) prioritized by higher p_hat (deceptive setups that fail)
        # Note: force output grade to C (if originally A/B/C) or NONE so label strictly obeys action=SKIP <-> C/NONE
        hard_cands = np.where((tb == -1) & (~ev_high))[0]
        hard_cands = np.array([i for i in hard_cands if i not in used_skip], dtype=int)
        hard_picks = select_spaced_indices(
            hard_cands, q_hard, min_gap, rng,
            priority_scores=p_hat[hard_cands] if len(hard_cands) else None,
        )
        used_skip.update(hard_picks)

        # 2d) C-grade / Timeout chop (also absorbs any shortfall from smaller buckets)
        rem_skip = q_skip - (len(ev_picks) + len(guard_picks) + len(hard_picks))
        chop_cands = np.where(((grade == "C") | (tb == 0)) & (~ev_high) & (~lucky))[0]
        chop_cands = np.array([i for i in chop_cands if i not in used_skip], dtype=int)
        chop_picks = select_spaced_indices(chop_cands, max(0, rem_skip), min_gap, rng)
        used_skip.update(chop_picks)

        for idx in ev_picks:
            records.append(make_record(sdf.iloc[idx].to_dict(), "NONE", "SKIP", "event_risk"))
        for idx in guard_picks:
            records.append(make_record(sdf.iloc[idx].to_dict(), "NONE", "SKIP", "regime_or_vol_guard"))
        for idx in hard_picks:
            g_out = "NONE" if grade[idx] == "NONE" else "C"
            records.append(make_record(sdf.iloc[idx].to_dict(), g_out, "SKIP", "hard_negative"))
        for idx in chop_picks:
            g_out = "NONE" if grade[idx] == "NONE" else "C"
            records.append(make_record(sdf.iloc[idx].to_dict(), g_out, "SKIP", "chop_or_timeout"))

    rng.shuffle(records)
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps({"messages": rec["messages"]}, ensure_ascii=False) + "\n")


def export_sequential_stream(df_split: pd.DataFrame, split_name: str) -> dict[str, Any]:
    """Export full chronological un-sampled stream for realistic LLM vs Tree backtesting."""
    ordered = df_split.sort_values(["timestamp", "symbol"]).reset_index(drop=True).copy()
    ordered["bar_of_day"] = ordered["close_time_et"].astype(str).map(fixed_bar_of_day)
    prompts = [format_user_prompt(r) for r in ordered.to_dict(orient="records")]
    ordered["user_prompt"] = prompts

    stream_parquet = config.PROCESSED_DIR / f"{split_name}_stream.parquet"
    ordered.to_parquet(stream_parquet, index=False)

    stream_jsonl = config.PROCESSED_DIR / f"{split_name}_stream_prompts.jsonl"
    with open(stream_jsonl, "w", encoding="utf-8") as f:
        for row_idx, r in enumerate(ordered.itertuples(index=False)):
            obj = {
                "row_id": row_idx,
                "timestamp": str(r.timestamp),
                "date_et": str(r.date_et),
                "symbol": r.symbol,
                "p_hat_tree": round(float(r.p_hat), 5),
                "tree_grade": r.setup_grade,
                "tb_label": int(r.tb_label),
                "tb_hit_bars": int(r.tb_hit_bars),
                "tb_fwd_ret_pct": round(float(r.tb_fwd_ret_pct), 5),
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": r.user_prompt},
                ],
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    return {
        "rows": int(len(ordered)),
        "date_range": [str(ordered["date_et"].min()), str(ordered["date_et"].max())] if len(ordered) else [],
        "symbols_covered": int(ordered["symbol"].nunique()),
        "tree_grade_dist": {k: int(v) for k, v in ordered["setup_grade"].value_counts().to_dict().items()},
        "parquet": str(stream_parquet.name),
        "prompts_jsonl": str(stream_jsonl.name),
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    actions = Counter(r["_meta"]["action"] for r in records)
    grades = Counter(r["_meta"]["grade"] for r in records)
    buckets = Counter(r["_meta"]["bucket"] for r in records)
    symbols = Counter(r["_meta"]["symbol"] for r in records)
    timestamps = [r["_meta"]["timestamp"][:10] for r in records]
    char_lens = [sum(len(m["content"]) for m in r["messages"]) for r in records]
    n = len(records)
    return {
        "count": n,
        "date_range": [min(timestamps), max(timestamps)] if timestamps else [],
        "actions": dict(actions),
        "buy_share_pct": round(actions.get("BUY", 0) / n * 100.0, 2) if n else 0.0,
        "grades": dict(grades),
        "buckets": dict(buckets),
        "symbols_covered": len(symbols),
        "avg_chars": round(float(np.mean(char_lens)), 1) if char_lens else 0.0,
        "approx_avg_tokens": round(float(np.mean(char_lens)) / 3.8, 1) if char_lens else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cleaned SFT datasets and sequential backtest streams.")
    parser.add_argument("--train-size", type=int, default=18000, help="Target SFT training samples (16k-20k)")
    parser.add_argument("--val-size", type=int, default=2400, help="Target SFT validation samples")
    parser.add_argument("--test-size", type=int, default=2400, help="Target SFT test samples")
    parser.add_argument("--buy-ratio", type=float, default=0.25, help="BUY ratio in SFT dataset (default 0.25)")
    parser.add_argument("--min-gap", type=int, default=4, help="Min bar spacing between sampled bars per symbol")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    cal_path = config.FEATURES_DIR / "all_bars_calibrated.parquet"
    if not cal_path.exists():
        raise FileNotFoundError(f"Calibrated feature table not found: {cal_path}. Run calibrate_signals.py first.")

    print(f"1) Loading calibrated feature table from {cal_path} ...", flush=True)
    df = pd.read_parquet(cal_path)
    rng = np.random.default_rng(args.seed)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "config": vars(args),
        "sft_splits": {},
        "sequential_streams": {},
        "samples": {},
    }

    print("\n2) Sampling cleaned SFT datasets (25% BUY : 75% SKIP) ...", flush=True)
    for split_name, target_n in [
        ("train", args.train_size),
        ("val", args.val_size),
        ("test", args.test_size),
    ]:
        sub = df[df["split"] == split_name]
        recs = sample_split_sft(sub, target_n, buy_ratio=args.buy_ratio, min_gap=args.min_gap, rng=rng)
        out_path = config.PROCESSED_DIR / f"{split_name}_messages.jsonl"
        write_jsonl(out_path, recs)
        summary = summarize_records(recs)
        report["sft_splits"][split_name] = summary
        print(
            f"   {split_name:5s}: {summary['count']:6,} records | BUY={summary['buy_share_pct']:5.2f}% | "
            f"grades={summary['grades']} | ~{summary['approx_avg_tokens']} tok/sample -> {out_path.name}",
            flush=True,
        )

        if split_name == "train":
            for bkt in ["buy_grade_A", "buy_grade_B", "hard_negative", "event_risk"]:
                for r in recs:
                    if r["_meta"]["bucket"] == bkt:
                        report["samples"][bkt] = r["messages"]
                        break

    print("\n3) Exporting untouched full sequential evaluation streams (val_stream / test_stream) ...", flush=True)
    for split_name in ["val", "test"]:
        sub = df[df["split"] == split_name]
        s_info = export_sequential_stream(sub, split_name)
        report["sequential_streams"][split_name] = s_info
        print(
            f"   {split_name}_stream: {s_info['rows']:,} continuous bars ({s_info['date_range'][0]} -> {s_info['date_range'][1]}) | "
            f"tree grades={s_info['tree_grade_dist']}",
            flush=True,
        )

    report_path = config.PROCESSED_DIR / "dataset_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nDataset report saved -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
