#!/usr/bin/env python3
from __future__ import annotations
import os
import argparse
import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)


def build_combo(alpha_pc_csv: str, alpha_cls_csv: str, out_csv: str, z_scale: float = 1.0) -> str:
    pc = pd.read_csv(alpha_pc_csv)[["timestamp_ns", "pred_z_pc"]]
    cls = pd.read_csv(alpha_cls_csv)[["timestamp_ns", "pred_prob_cls"]]
    df = pc.merge(cls, on="timestamp_ns", how="inner").dropna()
    abs_z = df["pred_z_pc"].astype(float).abs()
    # squash z to [0,1)
    z_term = np.tanh(abs_z / max(z_scale, 1e-6))
    p = df["pred_prob_cls"].astype(float).clip(0.0, 1.0)
    combo = p * z_term
    out = pd.DataFrame({
        "timestamp_ns": df["timestamp_ns"].astype("int64"),
        "combo_score": combo.astype(float),
        "pred_z_pc": df["pred_z_pc"].astype(float),
        "pred_prob_cls": p.astype(float),
    })
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out_csv


def main():
    p = argparse.ArgumentParser(description="Combine per-cluster z alpha and classification prob into a single gating score (p * tanh(|z|/z_scale))")
    p.add_argument("--alpha-pc", type=str, default=os.path.join(PROJ_DIR, "outputs", "alpha_ml_pc.csv"))
    p.add_argument("--alpha-cls", type=str, default=os.path.join(PROJ_DIR, "outputs", "alpha_cls.csv"))
    p.add_argument("--out", type=str, default=os.path.join(PROJ_DIR, "outputs", "alpha_combo.csv"))
    p.add_argument("--z-scale", type=float, default=1.0)
    args = p.parse_args()

    out_csv = build_combo(args.alpha_pc, args.alpha_cls, args.out, z_scale=args.z_scale)
    print(out_csv)


if __name__ == "__main__":
    main()
