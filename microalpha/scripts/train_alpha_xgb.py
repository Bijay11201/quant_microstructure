#!/usr/bin/env python3
from __future__ import annotations
import os
import argparse
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)


def compute_forward_ret_bps_steps(df: pd.DataFrame, horizon_steps: int = 1) -> pd.Series:
    mid = df["mid"].astype(float)
    mid_fwd = mid.shift(-int(horizon_steps))
    ret = (mid_fwd - mid) / mid
    ret_bps = ret.replace([np.inf, -np.inf], np.nan) * 1e4
    return ret_bps.fillna(0.0)


def make_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    drop = {"timestamp_ns", "mid"}
    cols = [c for c in df.columns if c not in drop]
    X = df[cols].copy()
    for c in cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
    return X, cols


def time_rolling_oof_preds(X: pd.DataFrame, y: pd.Series, n_splits: int = 5, xgb_params: dict | None = None) -> pd.Series:
    n = len(X)
    # define contiguous bins
    bins = np.linspace(0, n, n_splits + 1, dtype=int)
    preds = pd.Series(np.nan, index=X.index, dtype=float)
    for k in range(1, n_splits + 1):
        val_start, val_end = bins[k - 1], bins[k]
        if val_start == 0:
            # no prior data to train; skip first bin predictions
            continue
        train_idx = np.arange(0, val_start)
        val_idx = np.arange(val_start, val_end)
        model = XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=2,
            **(xgb_params or {})
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds.iloc[val_idx] = model.predict(X.iloc[val_idx])
    return preds


def train_alpha_xgb(fps_path: str, out_csv: str, horizon_steps: int = 1, n_splits: int = 5) -> str:
    df = pd.read_parquet(fps_path).sort_values("timestamp_ns").reset_index(drop=True)
    if "mid" not in df.columns:
        raise ValueError("fingerprints parquet missing 'mid'")
    y = compute_forward_ret_bps_steps(df, horizon_steps=horizon_steps)
    X, cols = make_feature_matrix(df)
    preds = time_rolling_oof_preds(X, y, n_splits=n_splits)
    out = pd.DataFrame({
        "timestamp_ns": df["timestamp_ns"].astype("int64"),
        "pred_bps_ml_xgb": preds.astype(float),
        "abs_pred_bps_ml_xgb": preds.abs().astype(float),
    })
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out_csv


def main():
    p = argparse.ArgumentParser(description="Train XGB alpha with rolling OOF predictions to forecast next-step mid return in bps")
    p.add_argument("--fingerprints", type=str, default=os.path.join(PROJ_DIR, "outputs", "fingerprints.parquet"))
    p.add_argument("--out", type=str, default=os.path.join(PROJ_DIR, "outputs", "alpha_ml_xgb.csv"))
    p.add_argument("--horizon-steps", type=int, default=1)
    p.add_argument("--splits", type=int, default=5)
    args = p.parse_args()

    out_csv = train_alpha_xgb(args.fingerprints, args.out, horizon_steps=args.horizon_steps, n_splits=args.splits)
    print(out_csv)


if __name__ == "__main__":
    main()
