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
from microalpha.infer_survival import load_model
from microalpha.decision_engine import decide_orders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--window-ms", type=int, default=500)
    parser.add_argument("--p-cancel-threshold", type=float, default=0.6)
    parser.add_argument("--model-path", type=str, default=None, help="Path to XGBoost model JSON")
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(__file__))
    data_dir = os.path.join(proj_root, "data")
    model_dir = os.path.join(proj_root, "models")
    out_dir = os.path.join(proj_root, "outputs")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    print("[1/4] Generate synthetic L3 events...")
    df = generate_synthetic_l3(seconds=args.seconds)

    print("[2/4] Replay events and build snapshot features...")
    rep = EventReplayer(tick_size=0.01).replay_df(df)

    # attach mid series back to df for feature window stats
    mid_df = pd.Series(rep.mid_series, name="mid").reset_index()
    mid_df.columns = ["timestamp_ns", "mid"]
    df = df.merge(mid_df, on="timestamp_ns", how="left", suffixes=("_x", "_y"))
    if "mid_x" in df.columns or "mid_y" in df.columns:
        df["mid"] = df.get("mid_x").combine_first(df.get("mid_y"))
        df = df.drop(columns=[c for c in ["mid_x", "mid_y"] if c in df.columns])

    # Sample decision ticks every 50ms
    start = int(df["timestamp_ns"].min())
    end = int(df["timestamp_ns"].max())
    step_ns = int(50e6)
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

    print("[3/4] Load model and score...")
    model_path = args.model_path or os.path.join(model_dir, "survival_xgb.json")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run scripts/run_demo.py first.")
    model = load_model(model_path)

    decisions_df, heatmap_df = decide_orders(features_df, model, p_cancel_threshold=args.p_cancel_threshold)

    print("[4/4] Write outputs and summary...")
    dec_path = os.path.join(out_dir, "engine_decisions.parquet")
    hm_path = os.path.join(out_dir, "heatmap.csv")
    decisions_df.to_parquet(dec_path)
    heatmap_df.to_csv(hm_path, index=False)

    # Simple summary
    action_counts = decisions_df["action"].value_counts().to_dict()
    summary = {
        "n_snapshots": int(len(features_df)),
        "n_orders_scored": int(len(decisions_df)),
        "action_counts": action_counts,
        "model_path": model_path,
        "outputs": {"decisions": dec_path, "heatmap": hm_path},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
