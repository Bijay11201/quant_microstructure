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


def compute_forward_ret_bps_steps(df: pd.DataFrame, horizon_steps: int = 1) -> pd.Series:
    mid = df["mid"].astype(float)
    mid_fwd = mid.shift(-int(horizon_steps))
    ret = (mid_fwd - mid) / mid
    ret_bps = ret.replace([np.inf, -np.inf], np.nan) * 1e4
    return ret_bps.fillna(0.0)


def make_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    drop = {"timestamp_ns", "mid", "cluster"}
    cols = [c for c in df.columns if c not in drop]
    X = df[cols].copy()
    for c in cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
    return X, cols


def rolling_oof_preds_time(X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> pd.Series:
    n = len(X)
    bins = np.linspace(0, n, n_splits + 1, dtype=int)
    preds = pd.Series(np.nan, index=X.index, dtype=float)
    for k in range(1, n_splits + 1):
        val_start, val_end = bins[k - 1], bins[k]
        if val_start == 0:
            continue
        train_idx = np.arange(0, val_start)
        val_idx = np.arange(val_start, val_end)
        model = Pipeline([
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("ridge", Ridge(alpha=1.0, random_state=42)),
        ])
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds.iloc[val_idx] = model.predict(X.iloc[val_idx])
    return preds


def per_cluster_train_and_predict(fps_path: str, clusters_csv: str, out_csv: str, horizon_steps: int = 1, n_splits: int = 5) -> str:
    df = pd.read_parquet(fps_path).sort_values("timestamp_ns").reset_index(drop=True)
    cl = pd.read_csv(clusters_csv)
    # Avoid duplicate cluster columns on merge
    if "cluster" in df.columns:
        df = df.drop(columns=["cluster"])  # authoritative from clusters CSV
    df = df.merge(cl[["timestamp_ns", "cluster"]], on="timestamp_ns", how="inner")
    # If suffixes still occurred, normalize to a single 'cluster'
    if "cluster_x" in df.columns and "cluster_y" in df.columns:
        df = df.drop(columns=["cluster_x"]).rename(columns={"cluster_y": "cluster"})
    # Enforce integer cluster when possible
    if "cluster" in df.columns:
        try:
            df["cluster"] = pd.to_numeric(df["cluster"], errors="coerce").astype("Int64")
        except Exception:
            pass
    if "mid" not in df.columns:
        raise ValueError("fingerprints parquet missing 'mid'")

    preds_all = pd.Series(np.nan, index=df.index, dtype=float)
    for c in sorted(df["cluster"].dropna().unique()):
        sub = df[df["cluster"] == c].copy().reset_index()
        if len(sub) < max(50, n_splits * 10):
            # Too few samples to train; skip
            continue
        y = compute_forward_ret_bps_steps(sub, horizon_steps=horizon_steps)
        X, _ = make_feature_matrix(sub)
        preds = rolling_oof_preds_time(X, y, n_splits=n_splits)
        preds_all.loc[sub["index"].values] = preds.values

    # Build per-cluster z-scores and ranks
    df["pred_bps_ml_pc"] = preds_all.astype(float)
    out_rows = []
    for c in sorted(df["cluster"].dropna().unique()):
        mask = (df["cluster"] == c)
        pc = df.loc[mask, "pred_bps_ml_pc"].astype(float)
        med = float(np.nanmedian(pc.values)) if len(pc) else 0.0
        iqr = float(np.nanpercentile(pc.values, 75) - np.nanpercentile(pc.values, 25)) if len(pc) else 1.0
        scale = iqr if (iqr and np.isfinite(iqr) and iqr > 1e-12) else (float(np.nanstd(pc.values)) or 1.0)
        z = (pc - med) / (scale if (scale and np.isfinite(scale) and scale > 1e-12) else 1.0)
        r = pc.rank(pct=True, method="average")
        abs_r = (r - 0.5).abs() * 2.0
        df.loc[mask, "pred_z_pc"] = z.astype(float)
        df.loc[mask, "abs_pred_z_pc"] = z.abs().astype(float)
        df.loc[mask, "pred_rank_pc"] = r.astype(float)
        df.loc[mask, "abs_pred_rank_pc"] = abs_r.astype(float)

    out = df[["timestamp_ns", "pred_bps_ml_pc", "abs_pred_z_pc", "pred_z_pc", "pred_rank_pc", "abs_pred_rank_pc"]].copy()
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out_csv


def main():
    p = argparse.ArgumentParser(description="Train per-cluster ML alpha (Ridge) with rolling OOF; emit per-cluster z and rank fields")
    p.add_argument("--fingerprints", type=str, default=os.path.join(PROJ_DIR, "outputs", "fingerprints.parquet"))
    p.add_argument("--clusters-csv", type=str, default=os.path.join(PROJ_DIR, "outputs", "fingerprints_clusters.csv"))
    p.add_argument("--out", type=str, default=os.path.join(PROJ_DIR, "outputs", "alpha_ml_pc.csv"))
    p.add_argument("--horizon-steps", type=int, default=1)
    p.add_argument("--splits", type=int, default=5)
    args = p.parse_args()

    out_csv = per_cluster_train_and_predict(args.fingerprints, args.clusters_csv, args.out, horizon_steps=args.horizon_steps, n_splits=args.splits)
    print(out_csv)


if __name__ == "__main__":
    main()
