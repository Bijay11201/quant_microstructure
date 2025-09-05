#!/usr/bin/env python3
from __future__ import annotations
import os
import argparse
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)


def compute_forward_abs_ret_bps_steps(df: pd.DataFrame, horizon_steps: int = 1) -> pd.Series:
    mid = df["mid"].astype(float)
    mid_fwd = mid.shift(-int(horizon_steps))
    ret = (mid_fwd - mid) / mid
    abs_bps = ret.abs().replace([np.inf, -np.inf], np.nan) * 1e4
    return abs_bps.fillna(0.0)


def make_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    drop = {"timestamp_ns", "mid"}
    cols = [c for c in df.columns if c not in drop]
    X = df[cols].copy()
    for c in cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
    return X, cols


def rolling_oof_proba(X: pd.DataFrame, y: pd.Series, n_splits: int = 5, xgb_params: dict | None = None) -> pd.Series:
    n = len(X)
    bins = np.linspace(0, n, n_splits + 1, dtype=int)
    proba = pd.Series(np.nan, index=X.index, dtype=float)
    for k in range(1, n_splits + 1):
        val_start, val_end = bins[k - 1], bins[k]
        if val_start == 0:
            continue
        train_idx = np.arange(0, val_start)
        val_idx = np.arange(val_start, val_end)
        # Compute threshold from train only to avoid leakage
        thresh = np.quantile(y.iloc[train_idx], 0.90)  # top 10% extreme moves
        y_train = (y.iloc[train_idx] >= thresh).astype(int)
        # Handle class imbalance
        pos = y_train.sum()
        neg = len(y_train) - int(pos)
        spw = float(neg / max(pos, 1))
        model = XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=2,
            scale_pos_weight=spw,
            use_label_encoder=False,
            eval_metric="logloss",
            **(xgb_params or {})
        )
        model.fit(X.iloc[train_idx], y_train)
        proba.iloc[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
    return proba


def train_alpha_cls(fps_path: str, out_csv: str, horizon_steps: int = 1, n_splits: int = 5) -> str:
    df = pd.read_parquet(fps_path).sort_values("timestamp_ns").reset_index(drop=True)
    if "mid" not in df.columns:
        raise ValueError("fingerprints parquet missing 'mid'")
    y_abs = compute_forward_abs_ret_bps_steps(df, horizon_steps=horizon_steps)
    X, cols = make_features(df)
    proba = rolling_oof_proba(X, y_abs, n_splits=n_splits)
    out = pd.DataFrame({
        "timestamp_ns": df["timestamp_ns"].astype("int64"),
        "pred_prob_cls": proba.astype(float),
    })
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out_csv


def main():
    p = argparse.ArgumentParser(description="Train classification alpha (XGB) to predict probability of top-quantile absolute forward return (OOS by rolling time splits)")
    p.add_argument("--fingerprints", type=str, default=os.path.join(PROJ_DIR, "outputs", "fingerprints.parquet"))
    p.add_argument("--out", type=str, default=os.path.join(PROJ_DIR, "outputs", "alpha_cls.csv"))
    p.add_argument("--horizon-steps", type=int, default=1)
    p.add_argument("--splits", type=int, default=5)
    args = p.parse_args()

    out_csv = train_alpha_cls(args.fingerprints, args.out, horizon_steps=args.horizon_steps, n_splits=args.splits)
    print(out_csv)


if __name__ == "__main__":
    main()
