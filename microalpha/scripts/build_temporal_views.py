#!/usr/bin/env python
from __future__ import annotations
import os
import sys
import argparse
import pandas as pd

# Ensure local src/ is importable when running from repo
THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(PROJ_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def bucket_ts_ns(s: pd.Series, bin_ms: int) -> pd.Series:
    bin_ns = int(bin_ms * 1e6)
    return (s.astype("int64") // bin_ns) * bin_ns


def main():
    parser = argparse.ArgumentParser(description="Build temporal monitoring time series (liquidity, cancel rate) per cluster")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (default: microalpha/outputs)")
    parser.add_argument("--fingerprints", type=str, default=None, help="Path to fingerprints.parquet")
    parser.add_argument("--clusters-csv", type=str, default=None, help="Path to fingerprints_clusters.csv")
    parser.add_argument("--bin-ms", type=int, default=1000, help="Time bucket size in ms")
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(__file__))
    out_dir = args.out_dir or os.path.join(proj_root, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    fps_path = args.fingerprints or os.path.join(out_dir, "fingerprints.parquet")
    clusters_path = args.clusters_csv or os.path.join(out_dir, "fingerprints_clusters.csv")

    if not os.path.exists(fps_path) or not os.path.exists(clusters_path):
        raise FileNotFoundError("Missing fingerprints.parquet or fingerprints_clusters.csv. Run run_fingerprints.py first.")

    fps = pd.read_parquet(fps_path)
    cl = pd.read_csv(clusters_path)

    # Avoid duplicate cluster column
    if "cluster" in fps.columns:
        fps = fps.drop(columns=["cluster"]) 
    df = fps.merge(cl[["timestamp_ns", "cluster"]], on="timestamp_ns", how="inner")

    # Compute total depth from depth_* columns
    depth_cols = [c for c in df.columns if c.startswith("depth_")]
    df["total_depth"] = df[depth_cols].sum(axis=1) if depth_cols else 0.0

    # Bucket timestamps
    df["bucket_ns"] = bucket_ts_ns(df["timestamp_ns"], args.bin_ms)

    # Liquidity (mean total_depth per bucket per cluster)
    liq = df.groupby(["bucket_ns", "cluster"]) ["total_depth"].mean().unstack("cluster").fillna(0.0)
    liq_path = os.path.join(out_dir, "cluster_liquidity_ts.csv")
    liq.to_csv(liq_path)

    # Cancel rate (mean recent_cancel_rate per bucket per cluster)
    if "recent_cancel_rate" in df.columns:
        cr = df.groupby(["bucket_ns", "cluster"]) ["recent_cancel_rate"].mean().unstack("cluster").fillna(0.0)
        cr_path = os.path.join(out_dir, "cluster_cancel_rate_ts.csv")
        cr.to_csv(cr_path)
    else:
        cr_path = None

    print({
        "outputs": {
            "cluster_liquidity_ts": liq_path,
            "cluster_cancel_rate_ts": cr_path,
        }
    })


if __name__ == "__main__":
    main()
