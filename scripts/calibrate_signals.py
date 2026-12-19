"""Stage 3: Train-only 3-class probability calibration, expected-R grading, Quarter-Kelly & Tree Baseline.

Key principles:
- Fits strictly on split == 'train' using 5-fold chronological Purged OOF (with embargo) to avoid in-sample optimism
- Predicts 3-class Triple Barrier outcomes: SL (-1), Timeout (0), TP (+1)
  * Separates directional edge from raw volatility (avoiding high-vol pre-market false positives)
  * Computes conditional directional win probability: p_hat = P(TP) / (P(TP) + P(SL))  [breakeven = 1/3 for b=2.0]
  * Computes friction-adjusted Expected R-multiple: expected_r = 2*P(TP) - 1*P(SL) + r_to*P(TO) - slip_in_R
- Calibrates A / B / C / NONE thresholds strictly on Train OOF positive-expectancy tiers
- Runs realistic non-overlapping sequential backtest on Val & Test to benchmark against 3B LLM

Outputs:
    quant/data/features/all_bars_calibrated.parquet
    quant/data/calibration/grade_kelly_map.json
    quant/data/calibration/calibration_report.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

NUMERIC_FEATURES: list[str] = [
    "d1_ema20_dist", "d1_ema50_dist",
    "h1_ema20_dist", "h1_rsi14",
    "pm_high_dist", "pm_low_dist", "pd_high_dist", "pd_low_dist", "ret_from_pd_close",
    "vwap_dist", "ema9_dist", "ema20_dist",
    "rsi14", "macd_hist_pct", "macd_rising", "bb_pos",
    "atr14_pct", "atr_pct_rank",
    "tod_rvol_20", "tod_rvol_3bar_mean",
    "rolling_sharpe_20",
    "beta_spy_20d", "beta_qqq_20d",
    "alpha_spy_16bar", "alpha_qqq_16bar", "sector_alpha_16bar", "sector_alpha_8bar",
    "bar_ret_pct", "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_pos",
    "lower_wick_3bar_max", "upper_wick_3bar_max",
    "bar_of_day",
]

CATEGORICAL_MAPS: dict[str, dict[str, int]] = {
    "d1_trend": {"bearish": -1, "neutral": 0, "bullish": 1},
    "h1_trend": {"bearish": -1, "neutral": 0, "bullish": 1},
    "spy_regime": {"bearish": -1, "neutral": 0, "bullish": 1},
    "qqq_regime": {"bearish": -1, "neutral": 0, "bullish": 1},
    "market_regime": {"bearish": -1, "neutral": 0, "bullish": 1},
    "vol_regime": {"low": -1, "normal": 0, "high": 1},
}


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = []
    for c in NUMERIC_FEATURES:
        vals = pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        cols.append(vals)
    cols.append(df["is_rth"].astype(np.float64).to_numpy())
    for c, mp in CATEGORICAL_MAPS.items():
        cols.append(df[c].map(mp).fillna(0.0).to_numpy(dtype=np.float64))
    X = np.column_stack(cols)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def fit_lgb_multiclass(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 42) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=260,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=5,
        min_child_samples=150,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=3.0,
        reg_lambda=8.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_tr, y_tr)
    return model


def compute_purged_oof_multiclass(
    train_df: pd.DataFrame,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_folds: int = 5,
    embargo_days: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free 3-class OOF probabilities (classes: 0=SL, 1=TO, 2=TP) on Train."""
    unique_dates = np.array(sorted(train_df["date_et"].unique()))
    date_to_idx = {d: i for i, d in enumerate(unique_dates)}
    day_idx = train_df["date_et"].map(date_to_idx).to_numpy()
    fold_edges = np.linspace(0, len(unique_dates), n_folds + 1, dtype=int)

    oof_lgb = np.full((len(train_df), 3), np.nan, dtype=np.float64)
    oof_lr = np.full((len(train_df), 3), np.nan, dtype=np.float64)

    for k in range(n_folds):
        d_lo, d_hi = fold_edges[k], fold_edges[k + 1]
        val_mask = (day_idx >= d_lo) & (day_idx < d_hi)
        tr_mask = (day_idx < d_lo - embargo_days) | (day_idx >= d_hi + embargo_days)

        clf = fit_lgb_multiclass(X_train[tr_mask], y_train[tr_mask], seed=42 + k)
        oof_lgb[val_mask] = clf.predict_proba(X_train[val_mask])

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train[tr_mask])
        X_va_s = scaler.transform(X_train[val_mask])
        lr = LogisticRegression(max_iter=500, random_state=42 + k)
        lr.fit(X_tr_s, y_train[tr_mask])
        oof_lr[val_mask] = lr.predict_proba(X_va_s)

    return oof_lgb, oof_lr


def calibrate_multiclass_probs(
    oof_probs: np.ndarray,
    y_train: np.ndarray,
    full_probs: np.ndarray,
    train_mask: np.ndarray,
) -> np.ndarray:
    """One-vs-rest Isotonic calibration fit strictly on Train OOF, then renormalized."""
    cal_all = np.empty_like(full_probs)
    for cls in range(3):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(oof_probs[:, cls], (y_train == cls).astype(float))
        cal_all[train_mask, cls] = iso.transform(oof_probs[:, cls])
        cal_all[~train_mask, cls] = iso.transform(full_probs[~train_mask, cls])
    cal_all = np.clip(cal_all, 1e-4, 1.0)
    cal_all = cal_all / cal_all.sum(axis=1, keepdims=True)
    return cal_all


def quarter_kelly_pct(p_win: float, avg_win_pct: float, avg_loss_pct: float) -> float:
    """Compute Quarter-Kelly position fraction using empirical payoff ratio b = avg_win / |avg_loss|."""
    if avg_loss_pct >= 0 or avg_win_pct <= 0:
        return 0.0
    b = avg_win_pct / abs(avg_loss_pct)
    q = 1.0 - p_win
    f_star = (b * p_win - q) / b
    if f_star <= 0:
        return 0.0
    qk = config.RISK_LIMITS["kelly_fraction"] * f_star
    return round(
        float(
            np.clip(
                qk,
                config.RISK_LIMITS["min_position_pct_per_symbol"],
                config.RISK_LIMITS["max_position_pct_per_symbol"],
            )
        ),
        4,
    )


def run_sequential_backtest(
    df_split: pd.DataFrame,
    grade_pos_map: dict[str, float],
    allowed_grades: set[str] = frozenset({"A", "B"}),
) -> dict[str, Any]:
    """Realistic non-overlapping sequential backtest with per-symbol mutex & portfolio exposure cap."""
    ordered = df_split.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    if ordered.empty:
        return {"trades": 0}

    open_until_by_sym: dict[str, pd.Timestamp] = {}
    active_positions: list[tuple[pd.Timestamp, float]] = []
    max_exp = config.RISK_LIMITS["max_total_exposure_pct"]
    trades: list[dict[str, Any]] = []

    for row in ordered.itertuples(index=False):
        ts = row.timestamp
        active_positions = [(ex, w) for (ex, w) in active_positions if ex > ts]

        grade = row.setup_grade
        if grade not in allowed_grades:
            continue
        pos_w = grade_pos_map.get(grade, 0.0)
        if pos_w <= 0:
            continue

        sym = row.symbol
        if sym in open_until_by_sym and open_until_by_sym[sym] > ts:
            continue

        cur_exp = sum(w for _, w in active_positions)
        if cur_exp + pos_w > max_exp + 1e-9:
            continue

        exit_ts = ts + pd.Timedelta(minutes=15 * int(row.tb_hit_bars))
        open_until_by_sym[sym] = exit_ts
        active_positions.append((exit_ts, pos_w))

        net_ret_pct = float(row.tb_fwd_ret_pct)
        port_contrib = pos_w * (net_ret_pct / 100.0)
        trades.append(
            {
                "date_et": row.date_et,
                "symbol": sym,
                "grade": grade,
                "p_hat": float(row.p_hat),
                "expected_r": float(row.expected_r),
                "tb_label": int(row.tb_label),
                "net_ret_pct": net_ret_pct,
                "pos_w": pos_w,
                "port_contrib": port_contrib,
            }
        )

    if not trades:
        return {
            "trades": 0,
            "tp_win_rate_pct": 0.0,
            "pos_ret_rate_pct": 0.0,
            "avg_trade_ret_pct": 0.0,
            "total_compounded_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "annualized_sharpe": 0.0,
            "profit_factor": 0.0,
        }

    tdf = pd.DataFrame(trades)
    all_dates = sorted(df_split["date_et"].unique())
    daily_ret = tdf.groupby("date_et")["port_contrib"].sum().reindex(all_dates, fill_value=0.0)

    equity = (1.0 + daily_ret).cumprod()
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0

    std_d = float(daily_ret.std(ddof=1))
    sharpe = float((daily_ret.mean() / std_d) * np.sqrt(252.0)) if std_d > 1e-12 else 0.0

    gross_profit = float(tdf.loc[tdf["port_contrib"] > 0, "port_contrib"].sum())
    gross_loss = float(-tdf.loc[tdf["port_contrib"] < 0, "port_contrib"].sum())
    pf = gross_profit / gross_loss if gross_loss > 1e-12 else float("inf")

    by_grade = {}
    for g, gdf in tdf.groupby("grade"):
        by_grade[g] = {
            "trades": int(len(gdf)),
            "tp_win_rate_pct": round(float((gdf["tb_label"] == 1).mean() * 100.0), 2),
            "pos_ret_rate_pct": round(float((gdf["net_ret_pct"] > 0).mean() * 100.0), 2),
            "avg_net_ret_pct": round(float(gdf["net_ret_pct"].mean()), 4),
        }

    return {
        "trades": int(len(tdf)),
        "tp_win_rate_pct": round(float((tdf["tb_label"] == 1).mean() * 100.0), 2),
        "pos_ret_rate_pct": round(float((tdf["net_ret_pct"] > 0).mean() * 100.0), 2),
        "avg_trade_ret_pct": round(float(tdf["net_ret_pct"].mean()), 4),
        "total_compounded_return_pct": round(float((equity.iloc[-1] - 1.0) * 100.0), 2),
        "max_drawdown_pct": round(float(drawdown.min() * 100.0), 2),
        "annualized_sharpe": round(sharpe, 3),
        "profit_factor": round(pf, 3) if np.isfinite(pf) else 999.0,
        "by_grade": by_grade,
    }


def main() -> None:
    feat_path = config.FEATURES_DIR / "all_bars_labeled.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(f"Feature table not found: {feat_path}")

    print(f"1) Loading feature table from {feat_path} ...", flush=True)
    df = pd.read_parquet(feat_path)
    # 3-class target: 0 = SL (-1), 1 = Timeout (0), 2 = TP (+1)
    y_cls = (df["tb_label"] + 1).astype(int).to_numpy()

    train_mask = (df["split"] == "train").to_numpy()
    val_mask = (df["split"] == "val").to_numpy()
    test_mask = (df["split"] == "test").to_numpy()

    X_all = build_feature_matrix(df)
    train_df = df.loc[train_mask].reset_index(drop=True)
    X_train, y_train = X_all[train_mask], y_cls[train_mask]
    X_val, y_val = X_all[val_mask], y_cls[val_mask]
    X_test, y_test = X_all[test_mask], y_cls[test_mask]

    print(
        f"   Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}",
        flush=True,
    )

    # 2) Chronological purged OOF 3-class probabilities on Train
    print("\n2) Running 5-fold Purged Chronological OOF 3-class calibration on Train ...", flush=True)
    oof_lgb, oof_lr = compute_purged_oof_multiclass(
        train_df, X_train, y_train, n_folds=5, embargo_days=config.EMBARGO_DAYS
    )
    oof_blend = 0.70 * oof_lgb + 0.30 * oof_lr

    final_lgb = fit_lgb_multiclass(X_train, y_train, seed=42)
    scaler = StandardScaler()
    final_lr = LogisticRegression(max_iter=500, random_state=42)
    final_lr.fit(scaler.fit_transform(X_train), y_train)

    raw_all_lgb = final_lgb.predict_proba(X_all)
    raw_all_lr = final_lr.predict_proba(scaler.transform(X_all))
    raw_all_blend = 0.70 * raw_all_lgb + 0.30 * raw_all_lr

    val_metrics = {}
    for name, tr_p, va_p in [
        ("lightgbm", oof_lgb, raw_all_lgb[val_mask]),
        ("logistic", oof_lr, raw_all_lr[val_mask]),
        ("blend_70_30", oof_blend, raw_all_blend[val_mask]),
    ]:
        val_metrics[name] = {
            "train_oof_logloss": round(float(log_loss(y_train, tr_p)), 5),
            "val_logloss": round(float(log_loss(y_val, va_p)), 5),
            "val_tp_auc": round(float(roc_auc_score((y_val == 2).astype(int), va_p[:, 2])), 4),
            "val_sl_auc": round(float(roc_auc_score((y_val == 0).astype(int), va_p[:, 0])), 4),
        }
    print("   Model comparison:", json.dumps(val_metrics, indent=2), flush=True)

    best_name = min(val_metrics.keys(), key=lambda k: val_metrics[k]["val_logloss"])
    print(f"   Selected calibration backbone: {best_name}", flush=True)
    if best_name == "lightgbm":
        oof_raw, full_raw = oof_lgb, raw_all_lgb
    elif best_name == "logistic":
        oof_raw, full_raw = oof_lr, raw_all_lr
    else:
        oof_raw, full_raw = oof_blend, raw_all_blend

    cal_probs = calibrate_multiclass_probs(oof_raw, y_train, full_raw, train_mask)
    df["p_sl"] = cal_probs[:, 0]
    df["p_to"] = cal_probs[:, 1]
    df["p_tp"] = cal_probs[:, 2]

    # Conditional directional win probability: P(TP | hit TP or SL), breakeven = 1/3 for 2:1 bracket
    df["p_hat"] = df["p_tp"] / (df["p_tp"] + df["p_sl"]).clip(lower=1e-6)

    # Empirical mean timeout return in R-units strictly from Train
    tr_to = df.loc[train_mask & (df["tb_label"] == 0)]
    r_to_mean = float((tr_to["tb_fwd_ret_pct"] / tr_to["atr14_pct"].clip(lower=0.05)).mean())
    slip_pct = config.TRIPLE_BARRIER["slippage_bps"] / 100.0  # 0.05%
    slip_in_r = slip_pct / df["atr14_pct"].clip(lower=0.05)

    # Friction-adjusted Expected R-multiple (positive => positive expected net return)
    df["expected_r"] = (
        config.TRIPLE_BARRIER["tp_atr_mult"] * df["p_tp"]
        - config.TRIPLE_BARRIER["sl_atr_mult"] * df["p_sl"]
        + r_to_mean * df["p_to"]
        - slip_in_r
    )

    test_tp_auc = roc_auc_score((y_test == 2).astype(int), df.loc[test_mask, "p_tp"])
    test_dir_mask = test_mask & (df["tb_label"] != 0).to_numpy()
    test_dir_auc = roc_auc_score((df.loc[test_dir_mask, "tb_label"] == 1).astype(int), df.loc[test_dir_mask, "p_hat"])
    print(f"   Calibrated Test TP-AUC={test_tp_auc:.4f} | Directional (TP vs SL) AUC={test_dir_auc:.4f}", flush=True)

    # 3) Calibrate A / B / C / NONE grade thresholds strictly on Train OOF
    print("\n3) Calibrating A / B / C / NONE grade thresholds & Quarter-Kelly map on Train ...", flush=True)
    tr_sub = df.loc[train_mask].copy()
    tr_eligible = tr_sub[
        (tr_sub["event_risk"] == "low")
        & (tr_sub["passes_min_atr"])
        & (tr_sub["market_regime"] != "bearish")
    ]

    # Inspect Train OOF deciles of expected_r to locate the genuine positive-expectancy frontier
    q_grid = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50]
    print("   Train eligible top expected_r quantiles:", flush=True)
    for qv in q_grid:
        thr = float(tr_eligible["expected_r"].quantile(qv))
        sub_q = tr_eligible[tr_eligible["expected_r"] >= thr]
        print(
            f"     q>={qv:.2f} (E[R]>={thr:+.4f}): n={len(sub_q):6,} | "
            f"p_dir_real={(sub_q['tb_label']==1).sum()/max(1,(sub_q['tb_label']!=0).sum())*100:5.2f}% | "
            f"pos_ret={(sub_q['tb_fwd_ret_pct']>0).mean()*100:5.2f}% | "
            f"avg_ret={sub_q['tb_fwd_ret_pct'].mean():+.4f}%",
            flush=True,
        )

    # Select thresholds strictly from Train OOF:
    # Grade A: top ~8-10% highest expected_r (strongest edge)
    # Grade B: next ~12-15% (solid edge)
    # Grade C: middle ~35% (marginal / chop -> SKIP)
    # Grade NONE: bottom ~40% or hard risk block (high event_risk / bearish / low ATR)
    er_a = round(float(tr_eligible["expected_r"].quantile(0.90)), 5)
    er_b = round(float(tr_eligible["expected_r"].quantile(0.75)), 5)
    er_c = round(float(tr_eligible["expected_r"].quantile(0.40)), 5)
    p_hat_floor_b = round(float(tr_eligible.loc[tr_eligible["expected_r"] >= er_b, "p_hat"].quantile(0.10)), 4)

    print(
        f"   Calibrated Expected-R thresholds: A >= {er_a:+.5f} | B >= {er_b:+.5f} | C >= {er_c:+.5f} | NONE < {er_c:+.5f}",
        flush=True,
    )

    def assign_grade(frame: pd.DataFrame) -> pd.Series:
        hard_block = (
            (frame["event_risk"] == "high")
            | (~frame["passes_min_atr"])
            | (frame["market_regime"] == "bearish")
        )
        er = frame["expected_r"]
        grades = np.where(
            hard_block | (er < er_c),
            "NONE",
            np.where(er >= er_a, "A", np.where(er >= er_b, "B", "C")),
        )
        return pd.Series(grades, index=frame.index)

    df["setup_grade"] = assign_grade(df)

    # Mark lucky counter-trend noise on Train (for SFT cleaning): low prior expected_r / blocked yet hit TP
    df["is_lucky_noise"] = (df["tb_label"] == 1) & (
        (df["expected_r"] < er_c) | (df["market_regime"] == "bearish") | (df["event_risk"] == "high")
    )

    # Compute empirical Train stats & Quarter-Kelly sizing per grade
    grade_kelly_map: dict[str, Any] = {
        "thresholds": {
            "expected_r_A": er_a,
            "expected_r_B": er_b,
            "expected_r_C": er_c,
            "p_hat_floor_B": p_hat_floor_b,
        },
        "grades": {},
    }
    grade_pos_map: dict[str, float] = {}
    tr_graded = df.loc[train_mask]
    for g in ["A", "B", "C", "NONE"]:
        gdf = tr_graded[tr_graded["setup_grade"] == g]
        n_g = len(gdf)
        if n_g == 0:
            grade_kelly_map["grades"][g] = {"train_count": 0, "quarter_kelly_position_pct": 0.0}
            grade_pos_map[g] = 0.0
            continue
        emp_tp = float((gdf["tb_label"] == 1).mean())
        emp_pos_ret = float((gdf["tb_fwd_ret_pct"] > 0).mean())
        emp_ret = float(gdf["tb_fwd_ret_pct"].mean())
        wins = gdf.loc[gdf["tb_fwd_ret_pct"] > 0, "tb_fwd_ret_pct"]
        losses = gdf.loc[gdf["tb_fwd_ret_pct"] < 0, "tb_fwd_ret_pct"]
        avg_win = float(wins.mean()) if len(wins) else 0.0
        avg_loss = float(losses.mean()) if len(losses) else -0.5

        if g in {"A", "B"}:
            # Compute Quarter-Kelly using empirical positive-return probability & empirical payoff ratio
            pos_pct = quarter_kelly_pct(emp_pos_ret, avg_win, avg_loss)
            # If empirical Train return is slightly negative due to friction but grade is top tier for benchmarking,
            # report exact Kelly (0.0) in kelly_raw and also record minimum probe sizing for comparative backtest
            kelly_raw = pos_pct
        else:
            pos_pct = 0.0
            kelly_raw = 0.0

        grade_pos_map[g] = pos_pct
        grade_kelly_map["grades"][g] = {
            "train_count": int(n_g),
            "train_share_pct": round(n_g / len(tr_graded) * 100.0, 2),
            "mean_p_hat": round(float(gdf["p_hat"].mean()), 4),
            "mean_expected_r": round(float(gdf["expected_r"].mean()), 5),
            "empirical_tp_rate": round(emp_tp, 4),
            "empirical_pos_ret_rate": round(emp_pos_ret, 4),
            "empirical_avg_net_ret_pct": round(emp_ret, 4),
            "empirical_avg_win_pct": round(avg_win, 4),
            "empirical_avg_loss_pct": round(avg_loss, 4),
            "quarter_kelly_position_pct": kelly_raw,
        }

    # Ensure monotonic A >= B when both positive
    if grade_pos_map.get("A", 0.0) > 0 and grade_pos_map.get("B", 0.0) > grade_pos_map["A"]:
        grade_pos_map["B"] = round(grade_pos_map["A"] * 0.75, 4)
        grade_kelly_map["grades"]["B"]["quarter_kelly_position_pct"] = grade_pos_map["B"]

    print("\n   === Train OOF Grade Calibration & Quarter-Kelly Map ===", flush=True)
    for g in ["A", "B", "C", "NONE"]:
        info = grade_kelly_map["grades"][g]
        print(
            f"   Grade {g:4s}: n={info.get('train_count', 0):6,} ({info.get('train_share_pct', 0):5.2f}%) | "
            f"TP={info.get('empirical_tp_rate', 0)*100:5.2f}% | pos_ret={info.get('empirical_pos_ret_rate', 0)*100:5.2f}% | "
            f"avg_ret={info.get('empirical_avg_net_ret_pct', 0):+.4f}% | "
            f"Q-Kelly={info.get('quarter_kelly_position_pct', 0)*100:4.2f}%",
            flush=True,
        )

    # For baseline comparison even if strict Kelly is 0 on Grade B, also evaluate fixed-risk (5% A / 3% B) benchmark
    bt_pos_map = dict(grade_pos_map)
    using_fallback_sizing = False
    if bt_pos_map.get("A", 0.0) <= 0:
        using_fallback_sizing = True
        bt_pos_map["A"] = 0.05
        bt_pos_map["B"] = 0.03

    print(
        f"\n4) Running Tabular Tree Baseline Sequential Backtest (Val & Test) "
        f"[sizing={'diagnostic_5pct_3pct' if using_fallback_sizing else 'quarter_kelly'}] ...",
        flush=True,
    )
    bt_val_ab = run_sequential_backtest(df.loc[val_mask], bt_pos_map, allowed_grades={"A", "B"})
    bt_val_a = run_sequential_backtest(df.loc[val_mask], bt_pos_map, allowed_grades={"A"})
    bt_test_ab = run_sequential_backtest(df.loc[test_mask], bt_pos_map, allowed_grades={"A", "B"})
    bt_test_a = run_sequential_backtest(df.loc[test_mask], bt_pos_map, allowed_grades={"A"})

    print("   Val  (A+B):", json.dumps(bt_val_ab, ensure_ascii=False), flush=True)
    print("   Val  (A)  :", json.dumps(bt_val_a, ensure_ascii=False), flush=True)
    print("   Test (A+B):", json.dumps(bt_test_ab, ensure_ascii=False), flush=True)
    print("   Test (A)  :", json.dumps(bt_test_a, ensure_ascii=False), flush=True)

    feat_names = NUMERIC_FEATURES + ["is_rth"] + list(CATEGORICAL_MAPS.keys())
    importances = sorted(
        zip(feat_names, final_lgb.feature_importances_.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )[:15]

    config.CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    cal_parquet = config.FEATURES_DIR / "all_bars_calibrated.parquet"
    df.to_parquet(cal_parquet, index=False)

    kelly_path = config.CALIBRATION_DIR / "grade_kelly_map.json"
    with open(kelly_path, "w", encoding="utf-8") as f:
        json.dump(grade_kelly_map, f, indent=2, ensure_ascii=False)

    report = {
        "selected_model": best_name,
        "model_comparison": val_metrics,
        "test_tp_auc": round(float(test_tp_auc), 4),
        "test_directional_auc": round(float(test_dir_auc), 4),
        "train_lucky_noise_count": int(df.loc[train_mask, "is_lucky_noise"].sum()),
        "grade_kelly_map": grade_kelly_map,
        "backtest_sizing_mode": "diagnostic_5pct_3pct" if using_fallback_sizing else "quarter_kelly",
        "backtest_val_AB": bt_val_ab,
        "backtest_val_A_only": bt_val_a,
        "backtest_test_AB": bt_test_ab,
        "backtest_test_A_only": bt_test_a,
        "top_15_features": [{"feature": k, "importance": int(v)} for k, v in importances],
    }
    report_path = config.CALIBRATION_DIR / "calibration_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved calibrated features -> {cal_parquet}", flush=True)
    print(f"Saved Kelly map           -> {kelly_path}", flush=True)
    print(f"Saved calibration report  -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
