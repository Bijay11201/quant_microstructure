#!/usr/bin/env python
from __future__ import annotations
import os
import sys
import argparse
import json
import pandas as pd

# Ensure local src/ is importable when running from repo
THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(PROJ_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from microalpha.synthetic import generate_synthetic_l3
from microalpha.replayer import EventReplayer
from microalpha.features import compute_features_for_snapshot
from microalpha.fingerprints import (
    build_snapshot_fingerprints,
    reduce_and_cluster,
    reduce_embed_cluster,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--window-ms", type=int, default=500)
    parser.add_argument("--tick-ms", type=int, default=100, help="Decision tick spacing in ms")
    parser.add_argument("--n-components", type=int, default=8)
    parser.add_argument("--n-clusters", type=int, default=8)
    parser.add_argument("--embed", type=str, default="pca", choices=["pca", "umap"], help="Embedding method")
    parser.add_argument("--cluster", type=str, default="kmeans", choices=["kmeans", "hdbscan"], help="Clustering method")
    parser.add_argument("--bin-ms", type=int, default=1000, help="Time bucket size for monitoring CSVs")
    # Optional method-specific hyperparameters
    parser.add_argument("--umap-n-neighbors", type=int, default=15, help="UMAP n_neighbors")
    parser.add_argument("--umap-min-dist", type=float, default=0.1, help="UMAP min_dist")
    parser.add_argument("--hdbscan-min-cluster-size", type=int, default=10, help="HDBSCAN min_cluster_size")
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(__file__))
    data_dir = os.path.join(proj_root, "data")
    out_dir = os.path.join(proj_root, "outputs")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    print("[1/4] Generate synthetic L3 events...")
    df = generate_synthetic_l3(seconds=args.seconds)

    print("[2/4] Replay events and collect features at coarse ticks...")
    rep = EventReplayer(tick_size=0.01).replay_df(df)

    # attach mid series back to df for feature window stats
    mid_df = pd.Series(rep.mid_series, name="mid").reset_index()
    mid_df.columns = ["timestamp_ns", "mid"]
    df = df.merge(mid_df, on="timestamp_ns", how="left", suffixes=("_x", "_y"))
    if "mid_x" in df.columns or "mid_y" in df.columns:
        df["mid"] = df.get("mid_x").combine_first(df.get("mid_y"))
        df = df.drop(columns=[c for c in ["mid_x", "mid_y"] if c in df.columns])

    start = int(df["timestamp_ns"].min())
    end = int(df["timestamp_ns"].max())
    step_ns = int(args.tick_ms * 1e6)
    ticks = list(range(start, end + 1, step_ns))

    feat_rows = []
    for t in ticks:
        alive = [
            oid for oid, b in rep.order_birth_ns.items()
            if b <= t and (oid not in rep.order_cancel_ns or rep.order_cancel_ns[oid] > t) and (oid not in rep.order_full_exec_ns or rep.order_full_exec_ns[oid] > t)
        ]
        if not alive:
            continue
        feats = compute_features_for_snapshot(rep.book, t, alive, df, window_ms=args.window_ms)
        if not feats.empty:
            feat_rows.append(feats)

    features_df = pd.concat(feat_rows, ignore_index=True) if feat_rows else pd.DataFrame()
    if features_df.empty:
        print("No features generated; try increasing seconds.")
        return

    print("[3/4] Build fingerprints, reduce and cluster...")
    fps = build_snapshot_fingerprints(features_df)
    # Flexible embed/cluster with fallbacks
    fps2 = reduce_embed_cluster(
        fps,
        embed=args.embed,
        cluster=args.cluster,
        n_components=args.n_components,
        n_clusters=args.n_clusters,
        umap_n_neighbors=args.umap_n_neighbors,
        umap_min_dist=args.umap_min_dist,
        hdbscan_min_cluster_size=args.hdbscan_min_cluster_size,
    )

    print("[4/4] Write outputs and summary...")
    fps_path = os.path.join(out_dir, "fingerprints.parquet")
    clusters_path = os.path.join(out_dir, "fingerprints_clusters.csv")
    fps2.to_parquet(fps_path)
    fps2[["timestamp_ns", "cluster"] + [c for c in fps2.columns if c.startswith("embed_")]].to_csv(clusters_path, index=False)

    # Monitoring CSVs
    # Cluster composition over time
    def _bucket_ns(ts_ns: pd.Series, bin_ms: int) -> pd.Series:
        bin_ns = int(bin_ms * 1e6)
        return (ts_ns.astype("int64") // bin_ns) * bin_ns

    comp = fps2[["timestamp_ns", "cluster"]].copy()
    comp["bucket_ns"] = _bucket_ns(comp["timestamp_ns"], args.bin_ms)
    comp_counts = comp.groupby(["bucket_ns", "cluster"]).size().unstack("cluster").fillna(0).astype(int)
    comp_counts["total"] = comp_counts.sum(axis=1)
    comp_prop = comp_counts.div(comp_counts["total"], axis=0).fillna(0)
    comp_counts.to_csv(os.path.join(out_dir, "cluster_time_counts.csv"))
    comp_prop.to_csv(os.path.join(out_dir, "cluster_time_props.csv"))

    # Liquidity heat per cluster (mean depth features)
    depth_cols = [c for c in fps.columns if c.startswith("depth_")]
    fps_join = fps.merge(fps2[["timestamp_ns", "cluster"]], on="timestamp_ns", how="inner")
    heat = fps_join.groupby("cluster")[depth_cols].mean()
    heat.to_csv(os.path.join(out_dir, "liquidity_heat_by_cluster.csv"))

    summary = {
        "n_snapshots": int(fps2.shape[0]),
        "n_features": int(len([c for c in fps.columns if c != "timestamp_ns"])),
        "n_components": int(len([c for c in fps2.columns if c.startswith("embed_")])),
        "n_clusters": int(fps2["cluster"].nunique()),
        "outputs": {
            "fingerprints": fps_path,
            "clusters": clusters_path,
            "cluster_time_counts": os.path.join(out_dir, "cluster_time_counts.csv"),
            "cluster_time_props": os.path.join(out_dir, "cluster_time_props.csv"),
            "liquidity_heat": os.path.join(out_dir, "liquidity_heat_by_cluster.csv"),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
