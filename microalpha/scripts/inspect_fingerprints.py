#!/usr/bin/env python
from __future__ import annotations
import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif

# Ensure local src/ is importable when running from repo
THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(PROJ_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def main():
    parser = argparse.ArgumentParser(description="Inspect fingerprint clusters and top features")
    parser.add_argument("--fingerprints", type=str, default=None,
                        help="Path to fingerprints.parquet; defaults to microalpha/outputs/")
    parser.add_argument("--clusters-csv", type=str, default=None,
                        help="Path to fingerprints_clusters.csv; defaults to microalpha/outputs/")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Output directory; defaults to microalpha/outputs/")
    parser.add_argument("--top-k", type=int, default=20, help="Top K features to output by ANOVA F-score")
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(__file__))
    out_dir = args.out_dir or os.path.join(proj_root, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    fps_path = args.fingerprints or os.path.join(out_dir, "fingerprints.parquet")
    clusters_path = args.clusters_csv or os.path.join(out_dir, "fingerprints_clusters.csv")

    if not os.path.exists(fps_path):
        raise FileNotFoundError(f"Fingerprints not found at {fps_path}. Run scripts/run_fingerprints.py first.")
    if not os.path.exists(clusters_path):
        raise FileNotFoundError(f"Clusters CSV not found at {clusters_path}. Run scripts/run_fingerprints.py first.")

    fps = pd.read_parquet(fps_path)
    # Ensure no duplicate 'cluster' column before merge
    if "cluster" in fps.columns:
        fps = fps.drop(columns=["cluster"])
    cl = pd.read_csv(clusters_path)
    df = fps.merge(cl[["timestamp_ns", "cluster"]], on="timestamp_ns", how="inner")
    # Standardize cluster column in case of suffixing from merge (cluster_x/cluster_y)
    if "cluster" not in df.columns:
        if "cluster_y" in df.columns:
            df["cluster"] = df["cluster_y"]
        elif "cluster_x" in df.columns:
            df["cluster"] = df["cluster_x"]
        else:
            # Fallback: pick any column that contains 'cluster'
            alt = [c for c in df.columns if "cluster" in c.lower()]
            if alt:
                df["cluster"] = df[alt[0]]
            else:
                raise KeyError(f"'cluster' column not found after merge. Available columns: {list(df.columns)}")
    # Clean up any temporary suffix columns
    for c in ["cluster_x", "cluster_y"]:
        if c in df.columns:
            df = df.drop(columns=c)

    # Per-cluster summary (means of all fingerprint features)
    non_feat_cols = ["timestamp_ns", "cluster"]
    feat_cols = [c for c in df.columns if c not in non_feat_cols and not c.startswith("embed_")]
    cluster_summary = df.groupby("cluster")[feat_cols].mean().reset_index()
    cluster_counts = df["cluster"].value_counts().rename_axis("cluster").reset_index(name="count")
    cluster_summary = cluster_counts.merge(cluster_summary, on="cluster", how="left")

    # Rank features by ANOVA F-score with the cluster label
    X = df[feat_cols].values
    y = df["cluster"].values
    # f_classif can handle multi-class labels; ignore NaNs if any
    mask = np.isfinite(X).all(axis=1)
    X = X[mask]
    y = y[mask]
    f_scores, pvals = f_classif(X, y)
    imp = pd.DataFrame({"feature": feat_cols, "f_score": f_scores, "p_value": pvals})
    imp = imp.sort_values(["f_score", "feature"], ascending=[False, True]).reset_index(drop=True)

    # Save outputs
    cluster_summary_path = os.path.join(out_dir, "cluster_profile.csv")
    feat_importance_path = os.path.join(out_dir, "fingerprint_feature_importance.csv")
    cluster_summary.to_csv(cluster_summary_path, index=False)
    imp.head(args.top_k).to_csv(feat_importance_path, index=False)

    summary = {
        "n_rows": int(df.shape[0]),
        "n_clusters": int(df["cluster"].nunique()),
        "top_k": int(args.top_k),
        "outputs": {
            "cluster_profile": cluster_summary_path,
            "feature_importance": feat_importance_path,
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
