#!/usr/bin/env python3
from __future__ import annotations
import os
import argparse
import pandas as pd
import numpy as np

THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)


def derive_thresholds_per_cluster(alpha_csv: str, alpha_col: str, clusters_csv: str, out_csv: str, target_gate_rate: float = 0.05) -> str:
    alpha = pd.read_csv(alpha_csv)
    if 'timestamp_ns' not in alpha.columns:
        raise ValueError('alpha_csv must have timestamp_ns')
    if alpha_col not in alpha.columns:
        raise ValueError(f'alpha_csv missing {alpha_col}')
    cl = pd.read_csv(clusters_csv)
    if 'timestamp_ns' not in cl.columns or 'cluster' not in cl.columns:
        raise ValueError('clusters_csv must have timestamp_ns and cluster')
    df = cl[['timestamp_ns', 'cluster']].merge(alpha[['timestamp_ns', alpha_col]], on='timestamp_ns', how='inner')
    # Use absolute value for per-cluster quantiles (for two-sided gating)
    vals = df[alpha_col].astype(float)
    if alpha_col.startswith('pred_'):
        abs_col = 'abs_' + alpha_col
        df[abs_col] = vals.abs()
    else:
        abs_col = alpha_col
        df[abs_col] = vals.abs()
    # Per-cluster threshold: q = 1 - target_gate_rate within each cluster
    q = 1.0 - float(target_gate_rate)
    thr_df = (df.groupby('cluster')[abs_col]
                .quantile(q)
                .reset_index()
                .rename(columns={abs_col: 'alpha_threshold'}))
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    thr_df.to_csv(out_csv, index=False)
    return out_csv


def main():
    p = argparse.ArgumentParser(description='Derive per-cluster alpha thresholds to target a gate rate')
    p.add_argument('--alpha-csv', type=str, default=os.path.join(PROJ_DIR, 'outputs', 'alpha_basic.csv'))
    p.add_argument('--alpha-col', type=str, default='pred_z')
    p.add_argument('--clusters-csv', type=str, default=os.path.join(PROJ_DIR, 'outputs', 'fingerprints_clusters.csv'))
    p.add_argument('--out', type=str, default=os.path.join(PROJ_DIR, 'outputs', 'alpha_thresholds.csv'))
    p.add_argument('--target-gate-rate', type=float, default=0.05)
    args = p.parse_args()

    out_csv = derive_thresholds_per_cluster(args.alpha_csv, args.alpha_col, args.clusters_csv, args.out, target_gate_rate=args.target_gate_rate)
    print(out_csv)


if __name__ == '__main__':
    main()
