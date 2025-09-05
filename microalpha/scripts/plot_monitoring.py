#!/usr/bin/env python
from __future__ import annotations
import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Ensure local src/ is importable when running from repo (not strictly needed here)
THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(PROJ_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def plot_cluster_time(props_csv: str, out_path: str, title: str = "Cluster Composition Over Time"):
    df = pd.read_csv(props_csv)
    # Expect index-like first column to be bucket_ns when saved without index=False
    if "bucket_ns" not in df.columns:
        # file likely saved with index, so first col is bucket_ns
        df = pd.read_csv(props_csv, index_col=0)
        df = df.reset_index().rename(columns={df.columns[0]: "bucket_ns"})
    # Ensure bucket_ns present
    if "bucket_ns" not in df.columns:
        raise ValueError("cluster_time_props.csv missing 'bucket_ns' column")

    # Identify cluster columns (non bucket_ns, non total if present)
    cluster_cols = [c for c in df.columns if c not in ("bucket_ns", "total")]
    df = df.sort_values("bucket_ns")
    # Convert to ms for readability and datetime index for ticks
    dt_index = pd.to_datetime(df["bucket_ns"], unit="ns")

    plt.figure(figsize=(10, 5))
    # Stacked area chart of proportions
    y = df[cluster_cols].values.T
    labels = cluster_cols
    plt.stackplot(dt_index, y, labels=labels)
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Proportion")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_liquidity_heat(heat_csv: str, out_path: str, title: str = "Liquidity Heat by Cluster"):
    heat = pd.read_csv(heat_csv)
    # cluster likely index when saved; restore if needed
    if "cluster" not in heat.columns:
        heat = pd.read_csv(heat_csv, index_col=0)
        heat = heat.reset_index().rename(columns={heat.columns[0]: "cluster"})

    depth_cols = [c for c in heat.columns if c.startswith("depth_")]
    if not depth_cols:
        raise ValueError("No depth_* columns found in liquidity heat CSV")

    # Order depth columns by numeric bin if available
    def depth_key(c):
        try:
            return int(c.split("_")[-1])
        except Exception:
            return 0
    depth_cols = sorted(depth_cols, key=depth_key)

    clusters = sorted(heat["cluster"].unique())
    mat = heat.set_index("cluster")[depth_cols].reindex(clusters).values

    plt.figure(figsize=(12, max(3, 0.4 * len(clusters))))
    im = plt.imshow(mat, aspect="auto", cmap="viridis")
    plt.colorbar(im, label="Mean depth")
    plt.yticks(ticks=np.arange(len(clusters)), labels=clusters)
    plt.xticks(ticks=np.arange(len(depth_cols)), labels=depth_cols, rotation=60, ha="right")
    plt.title(title)
    plt.xlabel("Depth bins")
    plt.ylabel("Cluster")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot monitoring views for Stage-1 fingerprints")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (default: microalpha/outputs)")
    parser.add_argument("--props-csv", type=str, default=None, help="Path to cluster_time_props.csv")
    parser.add_argument("--heat-csv", type=str, default=None, help="Path to liquidity_heat_by_cluster.csv")
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(__file__))
    out_dir = args.out_dir or os.path.join(proj_root, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    props_csv = args.props_csv or os.path.join(out_dir, "cluster_time_props.csv")
    heat_csv = args.heat_csv or os.path.join(out_dir, "liquidity_heat_by_cluster.csv")

    cluster_time_png = os.path.join(out_dir, "cluster_time.png")
    liquidity_heat_png = os.path.join(out_dir, "liquidity_heat.png")

    plot_cluster_time(props_csv, cluster_time_png)
    plot_liquidity_heat(heat_csv, liquidity_heat_png)

    print(f"Saved cluster composition to {cluster_time_png}")
    print(f"Saved liquidity heatmap to {liquidity_heat_png}")


if __name__ == "__main__":
    main()
