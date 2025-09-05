#!/usr/bin/env python3
from __future__ import annotations
import os
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)


def make_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    drop_cols = {"timestamp_ns", "mid"}
    cols = [c for c in df.columns if c not in drop_cols]
    X = df[cols].copy()
    # Ensure numeric
    for c in cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
    return X, cols


def build_targets(df: pd.DataFrame, horizon_steps: int = 1) -> pd.Series:
    mid = df["mid"].astype(float)
    mid_fwd = mid.shift(-horizon_steps)
    ret_bps = ((mid_fwd - mid) / mid).replace([np.inf, -np.inf], np.nan) * 1e4
    return ret_bps.fillna(0.0)


def train_and_predict(fps_path: str, out_csv: str, horizon_steps: int = 1, train_frac: float = 0.7) -> str:
    df = pd.read_parquet(fps_path).sort_values("timestamp_ns").reset_index(drop=True)
    if "mid" not in df.columns:
        raise ValueError("fingerprints parquet missing mid column required for target")
    X, feat_cols = make_features(df)
    y = build_targets(df, horizon_steps=horizon_steps)

    n = len(df)
    n_train = int(n * train_frac)
    train_idx = np.arange(n_train)
    test_idx = np.arange(n_train, n)

    model = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("ridge", Ridge(alpha=1.0, random_state=42)),
    ])
    model.fit(X.iloc[train_idx], y.iloc[train_idx])

    # Predict only out-of-sample (test period)
    preds = pd.Series(np.nan, index=df.index, dtype=float)
    preds.iloc[test_idx] = model.predict(X.iloc[test_idx])

    out = pd.DataFrame({
        "timestamp_ns": df["timestamp_ns"].astype("int64"),
        "pred_bps_ml": preds.astype(float),
        "abs_pred_bps_ml": preds.abs().astype(float),
    })
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out_csv


def main():
    p = argparse.ArgumentParser(description="Train simple ML alpha on fingerprints to predict next-step mid return in bps (OOS on last 30%)")
    p.add_argument("--fingerprints", type=str, default=os.path.join(PROJ_DIR, "outputs", "fingerprints.parquet"))
    p.add_argument("--out", type=str, default=os.path.join(PROJ_DIR, "outputs", "alpha_ml.csv"))
    p.add_argument("--horizon-steps", type=int, default=1, help="Forward steps to predict (default 1 step)")
    p.add_argument("--train-frac", type=float, default=0.7, help="Fraction of time used for training")
    args = p.parse_args()

    out_csv = train_and_predict(args.fingerprints, args.out, horizon_steps=args.horizon_steps, train_frac=args.train_frac)
    print(out_csv)


if __name__ == "__main__":
    main()
