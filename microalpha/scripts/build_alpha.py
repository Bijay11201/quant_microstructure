#!/usr/bin/env python3
from __future__ import annotations
import os
import sys
import argparse
import pandas as pd
import numpy as np

THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)


def build_alpha(
    fps_path: str,
    out_csv: str,
    window: int = 5,
    clip_bps: float | None = 0.5,
    use_book_features: bool = True,
) -> str:
    if not os.path.exists(fps_path):
        raise FileNotFoundError(f"fingerprints parquet not found: {fps_path}")
    df = pd.read_parquet(fps_path)
    if "timestamp_ns" not in df.columns:
        raise ValueError("fingerprints parquet missing 'timestamp_ns'")
    if "mid" not in df.columns:
        # Allow fallback: if mid not present, alpha cannot be computed meaningfully
        # Return a zero alpha file
        ts = df["timestamp_ns"].astype("int64")
        out = pd.DataFrame({
            "timestamp_ns": ts,
            "pred_bps": np.zeros(len(ts), dtype=float),
            "abs_pred_bps": np.zeros(len(ts), dtype=float),
        })
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        out.to_csv(out_csv, index=False)
        return out_csv

    # Sort to ensure correct time order
    df = df.sort_values("timestamp_ns").reset_index(drop=True)

    # Base: simple micro-momentum from mid returns (bps)
    mid = df["mid"].astype(float)
    mid_prev = mid.shift(1)
    ret_bps = ((mid - mid_prev) / mid_prev).replace([np.inf, -np.inf], np.nan) * 1e4
    if window and window > 1:
        mom_bps = ret_bps.rolling(window=window, min_periods=1).mean()
    else:
        mom_bps = ret_bps

    # Optional: order book features for additional predictive power
    extra_bps = pd.Series(0.0, index=df.index)
    if use_book_features:
        # Top-of-book depth imbalance
        b0 = df.get("depth_B_b0", pd.Series(0.0, index=df.index)).astype(float)
        s0 = df.get("depth_S_b0", pd.Series(0.0, index=df.index)).astype(float)
        denom = (b0 + s0).replace(0.0, np.nan)
        imb0 = ((b0 - s0) / denom).fillna(0.0)
        # Recent microstructure rates
        add_rate = df.get("recent_add_rate", pd.Series(0.0, index=df.index)).astype(float)
        cancel_rate = df.get("recent_cancel_rate", pd.Series(0.0, index=df.index)).astype(float)
        # Volatility proxy to scale down signals in choppy regime
        vol = df.get("mid_vol", pd.Series(0.0, index=df.index)).astype(float)
        vol_s = (vol - np.nanmedian(vol)) / (np.nanpercentile(vol, 75) - np.nanpercentile(vol, 25) + 1e-12)

        # Linear blend -> bps proxy
        # Coefficients are heuristic; can be learned later
        extra_bps = (
            10.0 * imb0  # imbalance: 10 bps per full skew
            + 2.0 * (add_rate - cancel_rate)  # pressure from adds vs cancels
            - 1.0 * vol_s  # penalize high-vol regimes
        )

    pred = mom_bps.fillna(0.0) + extra_bps.fillna(0.0)
    if clip_bps is not None and clip_bps > 0:
        pred = pred.clip(lower=-clip_bps, upper=clip_bps)

    # Standardize to z-scores for robust gating
    med = float(np.nanmedian(pred.values)) if len(pred) else 0.0
    iqr = float(np.nanpercentile(pred.values, 75) - np.nanpercentile(pred.values, 25)) if len(pred) else 1.0
    scale = iqr if iqr and np.isfinite(iqr) and iqr > 1e-12 else (float(np.nanstd(pred.values)) or 1.0)
    pred_z = (pred - med) / (scale if scale and np.isfinite(scale) and scale > 1e-12 else 1.0)

    # Rank-transform for thresholding when magnitudes are tiny or clipped
    pred_rank = pred.rank(pct=True, method="average")  # in (0,1]
    abs_pred_rank = (pred_rank - 0.5).abs() * 2.0       # in [0,1]

    out = pd.DataFrame({
        "timestamp_ns": df["timestamp_ns"].astype("int64"),
        "pred_bps": pred.astype(float),
        "abs_pred_bps": pred.abs().astype(float),
        "pred_z": pred_z.astype(float),
        "abs_pred_z": pred_z.abs().astype(float),
        "pred_rank": pred_rank.astype(float),
        "abs_pred_rank": abs_pred_rank.astype(float),
    })
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out_csv


def main():
    p = argparse.ArgumentParser(description="Build ex-ante alpha (pred_bps) from fingerprints using momentum and book features")
    p.add_argument("--fingerprints", type=str, default=os.path.join(PROJ_DIR, "outputs", "fingerprints.parquet"))
    p.add_argument("--out", type=str, default=os.path.join(PROJ_DIR, "outputs", "alpha_basic.csv"))
    p.add_argument("--window", type=int, default=5, help="Rolling window for momentum smoothing")
    p.add_argument("--clip-bps", type=float, default=0.5, help="Clip prediction to +/- this many bps")
    p.add_argument("--no-book", action="store_true", help="Disable order book derived features")
    args = p.parse_args()

    out_csv = build_alpha(
        args.fingerprints,
        args.out,
        window=args.window,
        clip_bps=args.clip_bps,
        use_book_features=not args.no_book,
    )
    print(out_csv)


if __name__ == "__main__":
    main()
