#!/usr/bin/env python
from __future__ import annotations
import os
import sys
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure local src/ is importable when running from repo
THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(PROJ_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clusters-csv", type=str, default=None,
                        help="Path to fingerprints_clusters.csv; defaults to microalpha/outputs/")
    parser.add_argument("--out", type=str, default=None,
                        help="Output image path; defaults to microalpha/outputs/fingerprints_scatter.png")
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(__file__))
    out_dir = os.path.join(proj_root, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    clusters_csv = args.clusters_csv or os.path.join(out_dir, "fingerprints_clusters.csv")
    out_img = args.out or os.path.join(out_dir, "fingerprints_scatter.png")

    if not os.path.exists(clusters_csv):
        raise FileNotFoundError(f"Clusters CSV not found at {clusters_csv}. Run scripts/run_fingerprints.py first.")

    df = pd.read_csv(clusters_csv)
    embed_cols = [c for c in df.columns if c.startswith("embed_")]
    if len(embed_cols) < 2:
        raise ValueError("Need at least two embedding dimensions for scatter plot.")

    x, y = embed_cols[0], embed_cols[1]

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(df[x], df[y], c=df["cluster"], cmap="tab10", s=12, alpha=0.8, linewidths=0)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.title("Fingerprint Embeddings (PCA) Colored by Cluster")
    # Legend for clusters
    handles, labels = scatter.legend_elements(prop="colors", alpha=0.8)
    plt.legend(handles, [f"cluster {i}" for i in sorted(df["cluster"].unique())], title="Clusters", loc="best")
    plt.tight_layout()
    plt.savefig(out_img, dpi=150)
    print(f"Saved scatter plot to {out_img}")


if __name__ == "__main__":
    main()
