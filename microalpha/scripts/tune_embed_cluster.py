#!/usr/bin/env python
from __future__ import annotations
import os
import sys
import argparse
import itertools
import json
import numpy as np
import pandas as pd
from sklearn.manifold import trustworthiness

# Ensure local src/ is importable when running from repo
THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(PROJ_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from microalpha.fingerprints import reduce_embed_cluster  # type: ignore


def heuristics(Z: np.ndarray, labels: np.ndarray) -> dict:
    n = len(labels)
    if n == 0:
        return {"n_clusters": 0, "frac_noise": 1.0, "entropy": 0.0, "trust": 0.0}
    # Effective clusters excluding noise (-1)
    valid = labels >= 0
    uniq, counts = np.unique(labels[valid], return_counts=True)
    n_clusters = len(uniq)
    frac_noise = float(np.mean(~valid))
    # Entropy of cluster size distribution (normalized by log K)
    if n_clusters > 1:
        p = counts / counts.sum()
        ent = -float(np.sum(p * np.log(p + 1e-12)))
        ent_norm = ent / float(np.log(n_clusters))
    else:
        ent_norm = 0.0
    # Trustworthiness on first 2 dims if available
    try:
        k = min(10, max(2, Z.shape[0] // 10))
        tw = float(trustworthiness(Z, Z, n_neighbors=k))  # embedding vs itself (approx proxy)
    except Exception:
        tw = 0.0
    return {
        "n_clusters": int(n_clusters),
        "frac_noise": float(frac_noise),
        "entropy": float(ent_norm),
        "trust": float(tw),
    }


def main():
    parser = argparse.ArgumentParser(description="Parameter tuning for UMAP/HDBSCAN on fingerprints")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--fingerprints", type=str, default=None)
    parser.add_argument("--embed", type=str, default="umap", choices=["pca", "umap"])
    parser.add_argument("--cluster", type=str, default="hdbscan", choices=["kmeans", "hdbscan"])
    parser.add_argument("--n-components", type=int, default=8)
    parser.add_argument("--umap-n-neighbors", type=str, default="10,15,30")
    parser.add_argument("--umap-min-dist", type=str, default="0.05,0.1,0.3")
    parser.add_argument("--hdbscan-min-cluster-size", type=str, default="5,10,20")
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(__file__))
    out_dir = args.out_dir or os.path.join(proj_root, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    fps_path = args.fingerprints or os.path.join(out_dir, "fingerprints.parquet")
    if not os.path.exists(fps_path):
        raise FileNotFoundError(f"Fingerprints not found at {fps_path}. Run scripts/run_fingerprints.py first.")
    fps = pd.read_parquet(fps_path)

    # Parse grids
    def parse_grid(s: str, cast):
        return [cast(x.strip()) for x in s.split(",") if x.strip()]

    umap_n_neighbors_grid = parse_grid(args.umap_n_neighbors, int)
    umap_min_dist_grid = parse_grid(args.umap_min_dist, float)
    hdb_min_cluster_grid = parse_grid(args.hdbscan_min_cluster_size, int)

    rows = []
    for nn, md, mcs in itertools.product(umap_n_neighbors_grid, umap_min_dist_grid, hdb_min_cluster_grid):
        try:
            out = reduce_embed_cluster(
                fps,
                embed=args.embed,
                cluster=args.cluster,
                n_components=args.n_components,
                umap_n_neighbors=nn,
                umap_min_dist=md,
                hdbscan_min_cluster_size=mcs,
            )
            Z_cols = [c for c in out.columns if c.startswith("embed_")]
            Z = out[Z_cols].values
            labels = out["cluster"].values
            h = heuristics(Z, labels)
            rows.append({
                "umap_n_neighbors": nn,
                "umap_min_dist": md,
                "hdbscan_min_cluster_size": mcs,
                **h,
            })
        except Exception as e:
            rows.append({
                "umap_n_neighbors": nn,
                "umap_min_dist": md,
                "hdbscan_min_cluster_size": mcs,
                "error": str(e),
            })

    report = pd.DataFrame(rows)
    report_path = os.path.join(out_dir, "tuning_report.csv")
    report.to_csv(report_path, index=False)

    # Simple heuristic for best rows: maximize (trust + entropy) - frac_noise
    if not report.empty and "error" not in report.columns:
        score = report["trust"].fillna(0) + report["entropy"].fillna(0) - report["frac_noise"].fillna(0)
        report["score"] = score
        best = report.sort_values("score", ascending=False).head(5)
        best_path = os.path.join(out_dir, "tuning_best.csv")
        best.to_csv(best_path, index=False)
    else:
        best_path = None

    print(json.dumps({
        "outputs": {
            "tuning_report": report_path,
            "tuning_best": best_path,
        }
    }, indent=2))


if __name__ == "__main__":
    main()
