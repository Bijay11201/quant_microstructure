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
from microalpha.labels import label_cancel_within_horizon
from microalpha.train_survival import train_and_eval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--horizon-ms", type=int, default=200)
    parser.add_argument("--window-ms", type=int, default=500)
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(__file__))
    data_dir = os.path.join(proj_root, "data")
    os.makedirs(data_dir, exist_ok=True)

    print("[1/5] Generate synthetic L3 events...")
    df = generate_synthetic_l3(seconds=args.seconds)
    df_path = os.path.join(data_dir, "synth_events.parquet")
    df.to_parquet(df_path)

    print("[2/5] Replay events and track lifecycles...")
    rep = EventReplayer(tick_size=0.01).replay_df(df)

    # attach mid series back to df for feature window stats
    mid_df = pd.Series(rep.mid_series, name="mid").reset_index()
    mid_df.columns = ["timestamp_ns", "mid"]
    df = df.merge(mid_df, on="timestamp_ns", how="left", suffixes=("_x", "_y"))
    # Coalesce existing synthetic mid and computed mid into a single 'mid'
    if "mid_x" in df.columns or "mid_y" in df.columns:
        df["mid"] = df.get("mid_x").combine_first(df.get("mid_y"))
        df = df.drop(columns=[c for c in ["mid_x", "mid_y"] if c in df.columns])

    print("[3/5] Build snapshot features at periodic decision ticks...")
    # Sample decision ticks every X ms
    start = int(df["timestamp_ns"].min())
    end = int(df["timestamp_ns"].max())
    step_ns = int(50e6)  # 50ms
    ticks = list(range(start, end + 1, step_ns))

    feat_rows = []
    for t in ticks:
        # orders currently in the book at time t are those with birth <= t and not yet canceled/fully executed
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

    print("[4/5] Label cancel-within-horizon and train model...")
    labeled = label_cancel_within_horizon(features_df, rep.order_cancel_ns, rep.order_full_exec_ns, args.horizon_ms)

    model_dir = os.path.join(proj_root, "models")
    model_path, metrics = train_and_eval(labeled, model_dir)

    print("Model:", model_path)
    print("Metrics:", json.dumps(metrics, indent=2))

    # Save calibration data (pred vs true) for plotting elsewhere
    # Note: train_and_eval splits; for brevity, just recompute on all labeled
    from xgboost import XGBClassifier
    m = XGBClassifier()
    m.load_model(model_path)
    from microalpha.infer_survival import predict_survival
    preds = predict_survival(labeled, m)
    out_dir = os.path.join(proj_root, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    calib = preds[["y_cancel", "p_cancel"]]
    calib.to_csv(os.path.join(out_dir, "calibration.csv"), index=False)

    print("[5/5] Done. Outputs in:")
    print(" -", model_dir)
    print(" -", out_dir)


if __name__ == "__main__":
    main()
