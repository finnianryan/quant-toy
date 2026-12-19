"""Evaluate fine-tuned LLM (Qwen3-4B-Instruct-2507) predictions against the Tabular Tree Baseline.

Reads:
  - LLM predictions JSONL produced by Colab vLLM inference (test_predictions.jsonl)
  - Full sequential stream parquet (data/processed/test_stream.parquet)
  - Calibration report & grade Kelly map (data/calibration/*.json)

Outputs:
  - Side-by-side comparison table (LLM A-only, LLM A+B, Tree A-only, Tree A+B)
  - JSON compliance & grade/action distribution diagnostics
  - Saved JSON report at data/calibration/llm_eval_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from scripts.calibrate_signals import run_sequential_backtest  # noqa: E402


EXPECTED_KEYS = ("analysis", "setup_grade", "action")
VALID_GRADES = {"A", "B", "C", "NONE"}
VALID_ACTIONS = {"BUY", "SKIP"}


def parse_llm_output(raw_text: str) -> tuple[bool, bool, str, str]:
    """Parse raw model JSON output; returns (json_valid, key_order_ok, grade, action)."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()

    try:
        obj = json.loads(text)
    except Exception:
        return False, False, "NONE", "SKIP"

    if not isinstance(obj, dict):
        return False, False, "NONE", "SKIP"

    keys = tuple(obj.keys())
    key_order_ok = keys == EXPECTED_KEYS
    grade = str(obj.get("setup_grade", "NONE")).strip().upper()
    action = str(obj.get("action", "SKIP")).strip().upper()

    if grade not in VALID_GRADES or action not in VALID_ACTIONS:
        return False, key_order_ok, "NONE", "SKIP"

    return True, key_order_ok, grade, action


def load_predictions(pred_path: Path) -> pd.DataFrame:
    """Load prediction JSONL and normalize parsed grade/action columns."""
    records: list[dict[str, Any]] = []
    with open(pred_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "pred_grade" in item and "pred_action" in item and "json_valid" in item:
                json_valid = bool(item["json_valid"])
                key_order_ok = bool(item.get("key_order_ok", json_valid))
                grade = str(item["pred_grade"]).upper()
                action = str(item["pred_action"]).upper()
            else:
                json_valid, key_order_ok, grade, action = parse_llm_output(
                    item.get("raw_output", "")
                )

            # Enforce hard consistency: only BUY signals with grade A/B can enter trades
            effective_grade = grade if (json_valid and action == "BUY" and grade in {"A", "B"}) else "NONE"

            records.append(
                {
                    "row_id": int(item.get("row_id", idx)),
                    "pred_grade_raw": grade,
                    "pred_action": action,
                    "pred_effective_grade": effective_grade,
                    "json_valid": json_valid,
                    "key_order_ok": key_order_ok,
                }
            )
    return pd.DataFrame(records)


def load_sizing_map(cal_report: dict[str, Any]) -> tuple[dict[str, float], str]:
    """Match the exact position sizing mode used by the Tree Baseline backtest."""
    sizing_mode = cal_report.get("backtest_sizing_mode", "diagnostic_5pct_3pct")
    kelly_grades = cal_report.get("grade_kelly_map", {}).get("grades", {})
    pos_map = {
        g: float(kelly_grades.get(g, {}).get("quarter_kelly_position_pct", 0.0))
        for g in ["A", "B", "C", "NONE"]
    }
    if sizing_mode == "diagnostic_5pct_3pct" or pos_map.get("A", 0.0) <= 0:
        pos_map["A"] = 0.05
        pos_map["B"] = 0.03
    return pos_map, sizing_mode


def format_metrics_row(label: str, m: dict[str, Any]) -> str:
    return (
        f"| {label:<22s} | {m.get('trades', 0):>6,d} | "
        f"{m.get('tp_win_rate_pct', 0.0):>6.2f}% | "
        f"{m.get('pos_ret_rate_pct', 0.0):>6.2f}% | "
        f"{m.get('total_compounded_return_pct', 0.0):>+7.2f}% | "
        f"{m.get('max_drawdown_pct', 0.0):>+7.2f}% | "
        f"{m.get('annualized_sharpe', 0.0):>+7.3f} | "
        f"{m.get('profit_factor', 0.0):>6.3f} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential backtest evaluation for fine-tuned LLM predictions.")
    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen3-4B-Instruct-2507",
        help="Model label displayed in the comparison table and saved report.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=config.PROCESSED_DIR / "test_predictions.jsonl",
        help="Path to LLM predictions JSONL file.",
    )
    parser.add_argument(
        "--stream",
        type=Path,
        default=config.PROCESSED_DIR / "test_stream.parquet",
        help="Path to sequential stream parquet (val_stream.parquet or test_stream.parquet).",
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test",
        help="Split name for Tree Baseline comparison.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=config.CALIBRATION_DIR / "llm_eval_report.json",
        help="Path to save evaluation summary JSON.",
    )
    args = parser.parse_args()

    if not args.predictions.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {args.predictions}\n"
            "Run Stage 6 inference in Colab first and download test_predictions.jsonl."
        )
    if not args.stream.exists():
        raise FileNotFoundError(f"Stream parquet not found: {args.stream}")

    stream_df = pd.read_parquet(args.stream).reset_index(drop=True)
    stream_df["row_id"] = stream_df.index

    pred_df = load_predictions(args.predictions)
    if len(pred_df) != len(stream_df):
        print(
            f"[WARN] Row count mismatch: predictions={len(pred_df):,} vs stream={len(stream_df):,}. "
            "Merging on row_id (inner join).",
            flush=True,
        )

    merged = stream_df.merge(pred_df, on="row_id", how="inner")

    # Ensure required columns for run_sequential_backtest exist
    for col in ("p_hat", "expected_r"):
        if col not in merged.columns:
            merged[col] = 0.0

    # Diagnostics
    n_total = len(merged)
    json_valid_rate = float(merged["json_valid"].mean() * 100.0) if n_total else 0.0
    key_order_rate = float(merged["key_order_ok"].mean() * 100.0) if n_total else 0.0
    grade_dist = merged["pred_grade_raw"].value_counts().to_dict()
    action_dist = merged["pred_action"].value_counts().to_dict()

    # Load calibration report for exact Tree Baseline sizing & benchmarks
    cal_report_path = config.CALIBRATION_DIR / "calibration_report.json"
    cal_report = json.loads(cal_report_path.read_text(encoding="utf-8")) if cal_report_path.exists() else {}
    pos_map, sizing_mode = load_sizing_map(cal_report)

    # Run Tree Baseline directly on merged slice (guaranteed identical row universe)
    tree_a = run_sequential_backtest(merged, pos_map, allowed_grades={"A"})
    tree_ab = run_sequential_backtest(merged, pos_map, allowed_grades={"A", "B"})

    # Run 3B LLM sequential backtest (replace setup_grade with LLM effective grade)
    llm_df = merged.copy()
    llm_df["setup_grade"] = llm_df["pred_effective_grade"]
    llm_a = run_sequential_backtest(llm_df, pos_map, allowed_grades={"A"})
    llm_ab = run_sequential_backtest(llm_df, pos_map, allowed_grades={"A", "B"})

    # Print formatted comparison
    print(f"\n=== {args.model_name} vs Tree Baseline Sequential Backtest ({args.split.upper()}, n={n_total:,}) ===")
    print(f"Sizing mode     : {sizing_mode} (A={pos_map['A']*100:.2f}%, B={pos_map['B']*100:.2f}%)")
    print(f"JSON valid rate : {json_valid_rate:.2f}% | Exact key order: {key_order_rate:.2f}%")
    print(f"Pred actions    : {action_dist}")
    print(f"Pred grades     : {grade_dist}\n")

    header = (
        "| Strategy               | Trades |  TP %  | Pos %  | Tot Ret  |  Max DD  |  Sharpe |   PF   |"
    )
    sep = (
        "| :--------------------- | -----: | -----: | -----: | -------: | -------: | ------: | -----: |"
    )
    print(header)
    print(sep)
    print(format_metrics_row("Tree Baseline (A)", tree_a))
    print(format_metrics_row("Tree Baseline (A+B)", tree_ab))
    print(format_metrics_row("LLM (A-only)", llm_a))
    print(format_metrics_row("LLM (A+B)", llm_ab))

    report = {
        "model_name": args.model_name,
        "split": args.split,
        "rows_evaluated": n_total,
        "predictions_file": str(args.predictions),
        "sizing_mode": sizing_mode,
        "grade_pos_map": pos_map,
        "json_valid_rate_pct": round(json_valid_rate, 4),
        "key_order_rate_pct": round(key_order_rate, 4),
        "pred_action_dist": action_dist,
        "pred_grade_dist": grade_dist,
        "tree_baseline_A": tree_a,
        "tree_baseline_AB": tree_ab,
        "llm_A_only": llm_a,
        "llm_AB": llm_ab,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved LLM evaluation report -> {args.out}")


if __name__ == "__main__":
    main()
