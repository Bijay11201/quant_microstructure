#!/usr/bin/env python3
from __future__ import annotations
import os
import argparse
import json
import numpy as np
import pandas as pd


def summarize_gate(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {"mean_improvement_ticks": float("nan"), "gate_rate": 0.0}
    return {
        "mean_improvement_ticks": float(np.nanmean(df["improvement_ticks"].astype(float).values)),
        "gate_rate": float(len(df) / len(df.index.unique())),
    }


def optimize_thresholds(res_csv: str, alpha_col: str = "pred_bps", min_gate: float = 0.02, max_gate: float = 0.50, q_grid: list[float] | None = None) -> tuple[pd.DataFrame, dict]:
    res = pd.read_csv(res_csv)
    if alpha_col not in res.columns:
        raise ValueError(f"results missing alpha column {alpha_col}; re-run backtest merging alpha first")
    pred = res[alpha_col].astype(float)
    abs_pred = pred.abs()

    # Prepare per-cluster optimization
    clusters = sorted(res["cluster"].dropna().unique())
    q_grid = q_grid or [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99]
    records = []
    overall_best = None

    for c in clusters:
        sub = res[res["cluster"] == c].copy()
        if len(sub) < 50:
            continue
        ap = sub[alpha_col].astype(float).abs()
        # Candidate thresholds from quantiles within cluster
        thrs = sorted(set(np.quantile(ap.dropna().values, q_grid)))
        best = {"cluster": int(c), "alpha_threshold": float("nan"), "mean_improvement_ticks": float("nan"), "gate_rate": 0.0}
        for thr in thrs:
            mask = ap >= thr
            gate_rate = float(mask.mean())
            if gate_rate < min_gate or gate_rate > max_gate:
                continue
            s = summarize_gate(sub[mask])
            if not np.isfinite(best["mean_improvement_ticks"]) or s["mean_improvement_ticks"] > best["mean_improvement_ticks"]:
                best = {"cluster": int(c), "alpha_threshold": float(thr), **s}
        records.append(best)

    thr_df = pd.DataFrame(records)

    # Also compute an overall best threshold ignoring clusters (for reference)
    thrs_all = sorted(set(np.quantile(abs_pred.dropna().values, q_grid)))
    best_all = {"alpha_threshold": float("nan"), "mean_improvement_ticks": float("nan"), "gate_rate": 0.0}
    for thr in thrs_all:
        mask = abs_pred >= thr
        gate_rate = float(mask.mean())
        if gate_rate < min_gate or gate_rate > max_gate:
            continue
        s = summarize_gate(res[mask])
        if not np.isfinite(best_all["mean_improvement_ticks"]) or s["mean_improvement_ticks"] > best_all["mean_improvement_ticks"]:
            best_all = {"alpha_threshold": float(thr), **s}

    return thr_df, {"overall": best_all}


def main():
    p = argparse.ArgumentParser(description="Optimize per-cluster two-sided alpha thresholds offline using a single ungated backtest results CSV")
    p.add_argument("--results-csv", type=str, required=True)
    p.add_argument("--alpha-col", type=str, default="pred_bps")
    p.add_argument("--min-gate", type=float, default=0.02)
    p.add_argument("--max-gate", type=float, default=0.50)
    p.add_argument("--out-csv", type=str, required=True)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    thr_df, meta = optimize_thresholds(args.results_csv, alpha_col=args.alpha_col, min_gate=args.min_gate, max_gate=args.max_gate)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    thr_df.to_csv(args.out_csv, index=False)
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(meta, f, indent=2)
    print(args.out_csv)


if __name__ == "__main__":
    main()
