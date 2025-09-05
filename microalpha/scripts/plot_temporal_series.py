#!/usr/bin/env python
from __future__ import annotations
import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt


def plot_timeseries(csv_path: str, title: str, out_path: str):
    df = pd.read_csv(csv_path, index_col=0)
    # Index is bucket_ns; convert to relative seconds for readability
    idx = pd.to_datetime(df.index.astype('int64'))
    # If ns timestamps are synthetic epoch-less, just plot index numbers
    try:
        x = (idx - idx.min()).total_seconds()
        x_label = 'time (s)'
    except Exception:
        x = range(len(df))
        x_label = 'time'
    plt.figure(figsize=(10, 5))
    for col in df.columns:
        plt.plot(x, df[col], label=f'cluster {col}')
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel('value')
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot per-cluster temporal time series for liquidity and cancel rates")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(__file__))
    out_dir = args.out_dir or os.path.join(proj_root, "outputs")

    liq_csv = os.path.join(out_dir, "cluster_liquidity_ts.csv")
    cr_csv = os.path.join(out_dir, "cluster_cancel_rate_ts.csv")

    if os.path.exists(liq_csv):
        plot_timeseries(liq_csv, "Per-cluster Liquidity (mean total depth)", os.path.join(out_dir, "cluster_liquidity_ts.png"))
        print(f"Saved liquidity time series plot to {os.path.join(out_dir, 'cluster_liquidity_ts.png')}\n")
    else:
        print("Liquidity CSV not found; run scripts/build_temporal_views.py first.")

    if os.path.exists(cr_csv):
        plot_timeseries(cr_csv, "Per-cluster Cancel Rate (mean recent_cancel_rate)", os.path.join(out_dir, "cluster_cancel_rate_ts.png"))
        print(f"Saved cancel rate time series plot to {os.path.join(out_dir, 'cluster_cancel_rate_ts.png')}\n")
    else:
        print("Cancel rate CSV not found or recent_cancel_rate missing in features.")


if __name__ == "__main__":
    main()
