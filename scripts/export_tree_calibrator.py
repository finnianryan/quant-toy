"""Export the Train-only fitted Tree calibrator (LightGBM + Logistic + Isotonic) for Stage 7 live inference.

Reuses the exact feature matrix and Train-only fitting logic from `calibrate_signals.py`,
saves `data/calibration/tree_calibrator.joblib`, and verifies 100% parity against
`data/features/all_bars_calibrated.parquet` on the Test split.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from scripts.calibrate_signals import (
    CATEGORICAL_MAPS,
    NUMERIC_FEATURES,
    build_feature_matrix,
    compute_purged_oof_multiclass,
    fit_lgb_multiclass,
)

MODEL_PATH = config.CALIBRATION_DIR / "tree_calibrator.joblib"


def score_dataframe(
    df: pd.DataFrame,
    bundle: dict[str, Any],
    allow_bearish: bool = False,
) -> pd.DataFrame:
    """Apply exported calibrator bundle to a feature DataFrame and attach p_sl/p_to/p_tp/p_hat/expected_r/setup_grade."""
    out = df.copy()
    X = build_feature_matrix(out)

    p_lgb = bundle["lgb_model"].predict_proba(X)
    p_lr = bundle["lr_model"].predict_proba(bundle["scaler"].transform(X))
    backbone = bundle["backbone"]
    if backbone == "lightgbm":
        raw_p = p_lgb
    elif backbone == "logistic":
        raw_p = p_lr
    else:
        raw_p = 0.70 * p_lgb + 0.30 * p_lr

    cal_p = np.empty_like(raw_p)
    for cls in range(3):
        cal_p[:, cls] = bundle["isotonic_models"][cls].transform(raw_p[:, cls])
    cal_p = np.clip(cal_p, 1e-4, 1.0)
    cal_p = cal_p / cal_p.sum(axis=1, keepdims=True)

    out["p_sl"] = cal_p[:, 0]
    out["p_to"] = cal_p[:, 1]
    out["p_tp"] = cal_p[:, 2]
    out["p_hat"] = out["p_tp"] / (out["p_tp"] + out["p_sl"]).clip(lower=1e-6)

    slip_pct = config.TRIPLE_BARRIER["slippage_bps"] / 100.0
    slip_in_r = slip_pct / out["atr14_pct"].clip(lower=0.05)
    out["expected_r"] = (
        config.TRIPLE_BARRIER["tp_atr_mult"] * out["p_tp"]
        - config.TRIPLE_BARRIER["sl_atr_mult"] * out["p_sl"]
        + float(bundle["r_to_mean"]) * out["p_to"]
        - slip_in_r
    )

    thr = bundle["thresholds"]
    hard_block = (out["event_risk"] == "high") | (~out["passes_min_atr"].astype(bool))
    if not allow_bearish:
        hard_block = hard_block | (out["market_regime"] == "bearish")
    er = out["expected_r"]
    out["setup_grade"] = np.where(
        hard_block | (er < thr["expected_r_C"]),
        "NONE",
        np.where(er >= thr["expected_r_A"], "A", np.where(er >= thr["expected_r_B"], "B", "C")),
    )
    return out


def main() -> None:
    feat_path = config.FEATURES_DIR / "all_bars_labeled.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(f"Feature table not found: {feat_path}")

    print(f"1) Loading {feat_path} ...", flush=True)
    df = pd.read_parquet(feat_path)
    y_cls = (df["tb_label"] + 1).astype(int).to_numpy()
    train_mask = (df["split"] == "train").to_numpy()
    val_mask = (df["split"] == "val").to_numpy()

    X_all = build_feature_matrix(df)
    train_df = df.loc[train_mask].reset_index(drop=True)
    X_train, y_train = X_all[train_mask], y_cls[train_mask]
    X_val, y_val = X_all[val_mask], y_cls[val_mask]

    print("2) Fitting Train-only OOF + final LightGBM & Logistic models ...", flush=True)
    oof_lgb, oof_lr = compute_purged_oof_multiclass(
        train_df, X_train, y_train, n_folds=5, embargo_days=config.EMBARGO_DAYS
    )
    oof_blend = 0.70 * oof_lgb + 0.30 * oof_lr

    final_lgb = fit_lgb_multiclass(X_train, y_train, seed=42)
    scaler = StandardScaler()
    final_lr = LogisticRegression(max_iter=500, random_state=42)
    final_lr.fit(scaler.fit_transform(X_train), y_train)

    val_lgb = final_lgb.predict_proba(X_val)
    val_lr = final_lr.predict_proba(scaler.transform(X_val))
    val_blend = 0.70 * val_lgb + 0.30 * val_lr

    val_losses = {
        "lightgbm": float(log_loss(y_val, val_lgb)),
        "logistic": float(log_loss(y_val, val_lr)),
        "blend_70_30": float(log_loss(y_val, val_blend)),
    }
    backbone = min(val_losses.keys(), key=lambda k: val_losses[k])
    oof_raw = oof_lgb if backbone == "lightgbm" else (oof_lr if backbone == "logistic" else oof_blend)

    isotonic_models = []
    for cls in range(3):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(oof_raw[:, cls], (y_train == cls).astype(float))
        isotonic_models.append(iso)

    tr_to = df.loc[train_mask & (df["tb_label"] == 0)]
    r_to_mean = float((tr_to["tb_fwd_ret_pct"] / tr_to["atr14_pct"].clip(lower=0.05)).mean())

    kelly_path = config.CALIBRATION_DIR / "grade_kelly_map.json"
    kelly_map = json.loads(kelly_path.read_text(encoding="utf-8"))
    thresholds = kelly_map["thresholds"]

    bundle = {
        "version": "1.0",
        "backbone": backbone,
        "lgb_model": final_lgb,
        "lr_model": final_lr,
        "scaler": scaler,
        "isotonic_models": isotonic_models,
        "r_to_mean": r_to_mean,
        "thresholds": thresholds,
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_maps": dict(CATEGORICAL_MAPS),
    }

    config.CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    size_kb = MODEL_PATH.stat().st_size / 1024.0
    print(f"3) Saved {MODEL_PATH} ({size_kb:.1f} KB) | backbone={backbone} | r_to_mean={r_to_mean:+.5f}", flush=True)

    # Parity check against existing calibrated parquet on Test split
    cal_path = config.FEATURES_DIR / "all_bars_calibrated.parquet"
    if cal_path.exists():
        ref_df = pd.read_parquet(cal_path)
        ref_test = ref_df.loc[ref_df["split"] == "test"].reset_index(drop=True)
        scored = score_dataframe(ref_test, bundle)
        grade_match = (scored["setup_grade"].values == ref_test["setup_grade"].values).mean() * 100.0
        max_er_diff = float(np.abs(scored["expected_r"].values - ref_test["expected_r"].values).max())
        print(f"4) Parity check on Test (n={len(ref_test):,}): grade_match={grade_match:.4f}% | max_er_diff={max_er_diff:.2e}", flush=True)
        assert grade_match == 100.0, f"Grade parity mismatch: {grade_match:.4f}%"


if __name__ == "__main__":
    main()
