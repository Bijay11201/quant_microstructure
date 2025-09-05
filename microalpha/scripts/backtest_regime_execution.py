#!/usr/bin/env python
from __future__ import annotations
import os
import sys
import argparse
import json
import numpy as np
import pandas as pd

# Ensure local src/ is importable when running from repo
THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(PROJ_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def load_merged(out_dir: str, fps_path: str | None, clusters_path: str | None) -> pd.DataFrame:
    fps_path = fps_path or os.path.join(out_dir, "fingerprints.parquet")
    clusters_path = clusters_path or os.path.join(out_dir, "fingerprints_clusters.csv")
    if not (os.path.exists(fps_path) and os.path.exists(clusters_path)):
        raise FileNotFoundError("Missing fingerprints.parquet or fingerprints_clusters.csv. Run run_fingerprints.py first.")
    fps = pd.read_parquet(fps_path)
    cl = pd.read_csv(clusters_path)
    # Ensure no duplicate cluster column before merge
    if "cluster" in fps.columns:
        fps = fps.drop(columns=["cluster"])  # cluster from clusters CSV is authoritative
    df = fps.merge(cl[["timestamp_ns", "cluster"]], on="timestamp_ns", how="inner")
    return df


def compute_near_depth(df: pd.DataFrame, near_bins: tuple[int, ...] = (0, 1)) -> pd.DataFrame:
    # Sum near-book depth on both sides across selected bins
    def sum_cols(prefix: str, side: str) -> pd.Series:
        cols = [f"{prefix}_{side}_b{b}" for b in near_bins if f"{prefix}_{side}_b{b}" in df.columns]
        if not cols:
            return pd.Series(0.0, index=df.index)
        return df[cols].sum(axis=1)

    df = df.copy()
    df["near_depth_bid"] = sum_cols("depth", "B")
    df["near_depth_ask"] = sum_cols("depth", "S")
    df["total_depth_near"] = df["near_depth_bid"] + df["near_depth_ask"]
    return df


def normalize_series(s: pd.Series, eps: float = 1e-9) -> pd.Series:
    med = np.nanmedian(s.values)
    iqr = np.nanpercentile(s.values, 75) - np.nanpercentile(s.values, 25)
    scale = iqr if iqr > eps else (np.nanstd(s.values) or 1.0)
    return (s - (med if np.isfinite(med) else 0.0)) / (scale if scale > eps else 1.0)


def backtest_costs(
    df: pd.DataFrame,
    child_qty: float = 1000.0,
    spread_ticks: float = 1.0,
    alpha_impact: float = 1.0,
    beta_adverse: float = 1.0,
    baseline_aggr: float = 0.7,
    k_risk_to_aggr: float = 0.5,
    near_bins: tuple[int, ...] = (0, 1),
    tick_size: float = 0.01,
    forward_ms: int = 200,
    gamma_real: float = 1.0,
    alpha_aggr_eta: float = 0.0,
    alpha_aggr_thr: float = 0.0,
) -> pd.DataFrame:
    """
    Compute proxy execution costs (in ticks) for baseline vs. regime-aware policies.

    cost_ticks = A * spread_ticks + alpha * (q / depth_near_side) + beta * recent_cancel_rate

    - A in [0,1] is "aggressiveness" (1 = market order paying full spread cost)
    - Regime-aware reduces A when risk (low depth, high cancel) is high; increases A when risk is low
    - Impact uses near-book depth on the taking side (ask for buy, bid for sell)

    We compute both buy and sell costs and average them per snapshot for simplicity.
    """
    df = compute_near_depth(df, near_bins=near_bins).copy()
    # Risk score: high when (low depth) and (high cancel rate)
    depth_norm = normalize_series(df["total_depth_near"].replace(0, np.nan).fillna(np.nanmedian(df["total_depth_near"])) )
    cancel = df.get("recent_cancel_rate", pd.Series(0.0, index=df.index))
    cancel_norm = normalize_series(cancel)
    risk = (-depth_norm) + cancel_norm  # low depth -> higher risk

    # Per-row policy overrides if provided (via merged policy CSV)
    # Expected optional columns: policy_baseline_aggr, policy_k_risk_to_aggr, policy_spread_mult,
    # policy_alpha_impact_mult, policy_beta_adverse_mult, policy_child_qty_mult, policy_A_min, policy_A_max
    base_aggr_vals = df.get("policy_baseline_aggr", pd.Series(baseline_aggr, index=df.index)).astype(float).values
    k_vals = df.get("policy_k_risk_to_aggr", pd.Series(k_risk_to_aggr, index=df.index)).astype(float).values
    spread_mult = df.get("policy_spread_mult", pd.Series(1.0, index=df.index)).astype(float).values
    alpha_mult = df.get("policy_alpha_impact_mult", pd.Series(1.0, index=df.index)).astype(float).values
    beta_mult = df.get("policy_beta_adverse_mult", pd.Series(1.0, index=df.index)).astype(float).values
    child_mult = df.get("policy_child_qty_mult", pd.Series(1.0, index=df.index)).astype(float).values
    A_min = df.get("policy_A_min", pd.Series(0.0, index=df.index)).astype(float).values
    A_max = df.get("policy_A_max", pd.Series(1.0, index=df.index)).astype(float).values

    # Regime-aware aggressiveness with bounds
    A_base = np.clip(base_aggr_vals, A_min, A_max)
    A_reg = np.clip(A_base - k_vals * risk.values, A_min, A_max)

    eps = 1e-6

    # Optional: realized slippage via forward mid move
    # If mid not available, set forward move to 0
    if "mid" in df.columns:
        ts = df["timestamp_ns"].astype("int64").values
        fwd_ns = ts + int(forward_ms * 1e6)
        mid_now = df["mid"].astype(float).values
        mid_map = dict(zip(df["timestamp_ns"].astype("int64").values, mid_now))
        mid_fwd = np.array([mid_map.get(int(t), np.nan) for t in fwd_ns], dtype=float)
        fwd_move_ticks = np.where(np.isfinite(mid_now) & np.isfinite(mid_fwd), (mid_fwd - mid_now) / max(tick_size, 1e-12), 0.0)
    else:
        fwd_move_ticks = np.zeros(len(df), dtype=float)

    # Per-row parameters
    spread_row = spread_ticks * spread_mult
    child_qty_row = child_qty * child_mult
    # Buy: take from ask depth
    impact_buy = alpha_impact * alpha_mult * (child_qty_row / np.maximum(df["near_depth_ask"].values, eps))
    adverse = beta_adverse * beta_mult * cancel.values
    # Realized adverse selection: if mid moves up, buy is adversely affected
    exposure_base = (1.0 - A_base)
    # Alpha-aware aggressiveness adjustments based on df['pred_bps'] if present
    A_reg_buy = A_reg.copy() if isinstance(A_reg, np.ndarray) else np.array(A_reg, dtype=float)
    A_reg_sell = A_reg.copy() if isinstance(A_reg, np.ndarray) else np.array(A_reg, dtype=float)
    if alpha_aggr_eta and ("pred_bps" in df.columns):
        pred = df["pred_bps"].astype(float).values
        # For buys: positive alpha -> increase aggressiveness
        boost_buy = np.maximum(pred - float(alpha_aggr_thr), 0.0)
        # For sells: negative alpha (down move) -> increase aggressiveness
        boost_sell = np.maximum(-pred - float(alpha_aggr_thr), 0.0)
        A_reg_buy = np.clip(A_reg_buy + float(alpha_aggr_eta) * boost_buy, A_min, A_max)
        A_reg_sell = np.clip(A_reg_sell + float(alpha_aggr_eta) * boost_sell, A_min, A_max)
    # We'll adjust A_reg_buy/A_reg_sell downstream in main() if alpha provided
    slip_buy_base = gamma_real * exposure_base * np.maximum(fwd_move_ticks, 0.0)
    # Placeholders; will recompute after potential alpha-aware adjustment below
    slip_buy_reg = gamma_real * (1.0 - A_reg_buy) * np.maximum(fwd_move_ticks, 0.0)
    cost_buy_baseline = A_base * spread_row + impact_buy + adverse + slip_buy_base
    cost_buy_regime = A_reg_buy * spread_row + impact_buy + adverse + slip_buy_reg

    # Sell: take from bid depth
    impact_sell = alpha_impact * alpha_mult * (child_qty_row / np.maximum(df["near_depth_bid"].values, eps))
    # Realized adverse selection: if mid moves down, sell is adversely affected
    slip_sell_base = gamma_real * exposure_base * np.maximum(-fwd_move_ticks, 0.0)
    slip_sell_reg = gamma_real * (1.0 - A_reg_sell) * np.maximum(-fwd_move_ticks, 0.0)
    cost_sell_baseline = A_base * spread_row + impact_sell + adverse + slip_sell_base
    cost_sell_regime = A_reg_sell * spread_row + impact_sell + adverse + slip_sell_reg

    # Average costs per snapshot
    cost_baseline = 0.5 * (cost_buy_baseline + cost_sell_baseline)
    cost_regime = 0.5 * (cost_buy_regime + cost_sell_regime)

    out = df[["timestamp_ns", "cluster"]].copy()
    out["risk_score"] = risk
    out["A_regime"] = A_reg
    out["A_regime_buy"] = A_reg_buy
    out["A_regime_sell"] = A_reg_sell
    out["cost_baseline_ticks"] = cost_baseline
    out["cost_regime_ticks"] = cost_regime
    # Side-specific costs and improvements
    out["cost_buy_baseline_ticks"] = cost_buy_baseline
    out["cost_buy_regime_ticks"] = cost_buy_regime
    out["cost_sell_baseline_ticks"] = cost_sell_baseline
    out["cost_sell_regime_ticks"] = cost_sell_regime
    out["improvement_buy_ticks"] = cost_buy_baseline - cost_buy_regime
    out["improvement_sell_ticks"] = cost_sell_baseline - cost_sell_regime
    out["improvement_ticks"] = out["cost_baseline_ticks"] - out["cost_regime_ticks"]
    # Diagnostics
    out["forward_move_ticks"] = fwd_move_ticks
    out["slip_buy_base"] = slip_buy_base if 'slip_buy_base' in locals() else 0.0
    out["slip_buy_reg"] = slip_buy_reg if 'slip_buy_reg' in locals() else 0.0
    out["slip_sell_base"] = slip_sell_base if 'slip_sell_base' in locals() else 0.0
    out["slip_sell_reg"] = slip_sell_reg if 'slip_sell_reg' in locals() else 0.0
    # Additional diagnostics for calibration
    out["total_depth_near"] = df.get("total_depth_near", pd.Series(np.nan, index=df.index))
    if "mid" in df.columns:
        out["mid"] = df["mid"].astype(float)
    else:
        out["mid"] = np.nan
    if "pred_bps" in df.columns:
        out["pred_bps"] = df["pred_bps"].astype(float)
    return out


def summarize_results(res: pd.DataFrame, tick_size: float) -> dict:
    mean_base = float(np.nanmean(res["cost_baseline_ticks"]))
    mean_reg = float(np.nanmean(res["cost_regime_ticks"]))
    imp = float(mean_base - mean_reg)
    pct = float(imp / mean_base) if mean_base else 0.0
    by_cluster = (
        res.groupby("cluster")[ ["cost_baseline_ticks", "cost_regime_ticks", "improvement_ticks"] ].mean().reset_index().to_dict(orient="records")
    )
    # Calibration diagnostics
    median_A = float(np.nanmedian(res.get("A_regime", pd.Series(dtype=float))))
    std_A = float(np.nanstd(res.get("A_regime", pd.Series(dtype=float))))
    med_depth = float(np.nanmedian(res.get("total_depth_near", pd.Series(dtype=float))))
    # child_qty not in res; report ratio using proxy if available via impact terms computed upstream; otherwise NA
    # We can approximate typical q/depth using percentiles of (1 / total_depth_near)
    inv_depth_med = float(np.nanmedian(1.0 / res.get("total_depth_near", pd.Series(np.nan)))) if med_depth and np.isfinite(med_depth) and med_depth != 0 else float("nan")
    med_mid = float(np.nanmedian(res.get("mid", pd.Series(dtype=float))))
    mean_imp_ticks = float(np.nanmean(res["improvement_ticks"]))
    mean_imp_bps_est = float(mean_imp_ticks * (tick_size / med_mid) * 10_000.0) if med_mid and np.isfinite(med_mid) and med_mid != 0 else float("nan")
    diag = {
        "A_regime_median": median_A,
        "A_regime_std": std_A,
        "total_depth_near_median": med_depth,
        "inv_total_depth_near_median": inv_depth_med,
        "mid_median": med_mid,
        "mean_improvement_ticks": mean_imp_ticks,
        "mean_improvement_bps_est": mean_imp_bps_est,
    }
    return {
        "mean_cost_baseline_ticks": mean_base,
        "mean_cost_regime_ticks": mean_reg,
        "mean_improvement_ticks": imp,
        "mean_improvement_pct": pct,
        "by_cluster": by_cluster,
        "calibration": diag,
    }


def main():
    parser = argparse.ArgumentParser(description="Backtest harness to estimate slippage reduction under regime-aware execution")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--fingerprints", type=str, default=None)
    parser.add_argument("--clusters-csv", type=str, default=None)
    parser.add_argument("--child-qty", type=float, default=1000.0, help="Child order quantity (arbitrary units)")
    parser.add_argument("--spread-ticks", type=float, default=1.0, help="Assumed spread cost when fully aggressive")
    parser.add_argument("--alpha-impact", type=float, default=1.0, help="Scale for impact term q/depth")
    parser.add_argument("--beta-adverse", type=float, default=1.0, help="Scale for adverse selection term (cancel rate)")
    parser.add_argument("--baseline-aggr", type=float, default=0.7, help="Baseline aggressiveness in [0,1]")
    parser.add_argument("--k-risk-to-aggr", type=float, default=0.5, help="How strongly risk reduces aggressiveness")
    parser.add_argument("--near-bins", type=str, default="0,1", help="Comma-separated depth bins considered 'near' book")
    parser.add_argument("--tick-size", type=float, default=0.01, help="Tick size for converting mid moves to ticks")
    parser.add_argument("--forward-ms", type=int, default=200, help="Forward horizon in ms for realized slippage")
    parser.add_argument("--gamma-real", type=float, default=1.0, help="Scale for realized slippage penalty")
    # Per-cluster policy mapping
    parser.add_argument("--policy-csv", type=str, default=None, help="CSV with per-cluster policy overrides. Columns: cluster, policy_baseline_aggr, policy_k_risk_to_aggr, policy_spread_mult, policy_alpha_impact_mult, policy_beta_adverse_mult, policy_child_qty_mult, policy_A_min, policy_A_max")
    # Predictive alpha gating
    parser.add_argument("--alpha-csv", type=str, default=None, help="CSV with columns [timestamp_ns,pred_bps] containing predictive alpha per snapshot")
    parser.add_argument("--alpha-col", type=str, default="pred_bps", help="Column name in alpha CSV for prediction in bps")
    parser.add_argument("--alpha-threshold", type=float, default=None, help="Trade only when pred_bps >= threshold; results include improvement_ticks_gated")
    parser.add_argument("--alpha-threshold-csv", type=str, default=None, help="CSV with per-cluster alpha thresholds. Columns: cluster, alpha_threshold")
    parser.add_argument("--alpha-aggr-eta", type=float, default=0.0, help="Scale for alpha-aware aggressiveness boost (A += eta * max(pred_bps - aggr_thr, 0) for buys; A += eta * max(-pred_bps - aggr_thr, 0) for sells)")
    parser.add_argument("--alpha-aggr-thr", type=float, default=0.0, help="Threshold in bps before alpha affects aggressiveness")
    parser.add_argument("--gate-eval-only", action="store_true", help="If set, evaluate and save results only for gated snapshots (pred >= threshold)")
    parser.add_argument("--alpha-two-sided", action="store_true", help="Use two-sided gating: gate if pred_bps >= thr or pred_bps <= -thr; also evaluate directional improvement using buy for +alpha and sell for -alpha")
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(__file__))
    out_dir = args.out_dir or os.path.join(proj_root, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    near_bins = tuple(int(x.strip()) for x in args.near_bins.split(",") if x.strip())

    df = load_merged(out_dir, args.fingerprints, args.clusters_csv)
    # Optional: merge policy per cluster
    if args.policy_csv and os.path.exists(args.policy_csv):
        pol = pd.read_csv(args.policy_csv)
        if "cluster" not in pol.columns:
            raise ValueError("policy-csv must contain 'cluster' column")
        # Keep only expected policy columns to avoid accidental collisions
        expected_cols = {
            "policy_baseline_aggr",
            "policy_k_risk_to_aggr",
            "policy_spread_mult",
            "policy_alpha_impact_mult",
            "policy_beta_adverse_mult",
            "policy_child_qty_mult",
            "policy_A_min",
            "policy_A_max",
        }
        keep_cols = ["cluster"] + [c for c in pol.columns if c in expected_cols]
        pol = pol[keep_cols].copy()
        df = df.merge(pol, on="cluster", how="left")
    # Optional: merge alpha predictions BEFORE costing to enable alpha-aware aggressiveness
    if args.alpha_csv and os.path.exists(args.alpha_csv):
        alpha_df = pd.read_csv(args.alpha_csv)
        if "timestamp_ns" not in alpha_df.columns:
            raise ValueError("alpha-csv must contain timestamp_ns column")
        if args.alpha_col not in alpha_df.columns:
            raise ValueError(f"alpha-csv missing column {args.alpha_col}")
        alpha_df = alpha_df[["timestamp_ns", args.alpha_col]].copy().rename(columns={args.alpha_col: "pred_bps"})
        df = df.merge(alpha_df, on="timestamp_ns", how="left")
    res = backtest_costs(
        df,
        child_qty=args.child_qty,
        spread_ticks=args.spread_ticks,
        alpha_impact=args.alpha_impact,
        beta_adverse=args.beta_adverse,
        baseline_aggr=args.baseline_aggr,
        k_risk_to_aggr=args.k_risk_to_aggr,
        near_bins=near_bins,
        tick_size=args.tick_size,
        forward_ms=args.forward_ms,
        gamma_real=args.gamma_real,
        alpha_aggr_eta=args.alpha_aggr_eta,
        alpha_aggr_thr=args.alpha_aggr_thr,
    )

    # Optional: predictive alpha gating
    gating_info = None
    res_eval = res  # by default evaluate on all snapshots
    if args.alpha_csv and os.path.exists(args.alpha_csv):
        try:
            # 'pred_bps' should already be present in res from upstream merge
            if "pred_bps" not in res.columns:
                alpha_df = pd.read_csv(args.alpha_csv)[["timestamp_ns", args.alpha_col]].copy().rename(columns={args.alpha_col: "pred_bps"})
                res = res.merge(alpha_df, on="timestamp_ns", how="left")
            pred_vals = res["pred_bps"].astype(float)
            thr = None
            gate = None
            if args.alpha_threshold_csv and os.path.exists(args.alpha_threshold_csv):
                thr_df = pd.read_csv(args.alpha_threshold_csv)
                if not {"cluster", "alpha_threshold"}.issubset(set(thr_df.columns)):
                    raise ValueError("alpha-threshold-csv must have columns: cluster, alpha_threshold")
                res = res.merge(thr_df[["cluster", "alpha_threshold"]], on="cluster", how="left")
                thr_series = res["alpha_threshold"].astype(float)
                if args.alpha_two_sided:
                    gate = (pred_vals >= thr_series) | (pred_vals <= -thr_series)
                else:
                    gate = (pred_vals >= thr_series)
            elif args.alpha_threshold is not None:
                thr = float(args.alpha_threshold)
                if args.alpha_two_sided:
                    gate = (pred_vals >= thr) | (pred_vals <= -thr)
                else:
                    gate = (pred_vals >= thr)
            res["gate"] = gate.astype(int)
            res["improvement_ticks_gated"] = np.where(gate.values, res["improvement_ticks"].values, 0.0)
            gate_rate = float(np.nanmean(gate.values))
            # Conditional summary on gated snapshots
            cond_summary = summarize_results(res[gate.values].copy(), tick_size=args.tick_size) if gate_rate > 0 else {
                "mean_cost_baseline_ticks": float("nan"),
                "mean_cost_regime_ticks": float("nan"),
                "mean_improvement_ticks": float("nan"),
                "mean_improvement_pct": float("nan"),
                "by_cluster": [],
                "calibration": {},
            }
            # Directional evaluation using side-specific costs when two-sided gating is enabled
            dir_info = None
            if args.alpha_two_sided and gate_rate > 0:
                res_gate = res[gate.values].copy()
                pv = pred_vals[gate.values]
                # Build directional costs
                if args.alpha_threshold_csv and os.path.exists(args.alpha_threshold_csv):
                    thr_gate = res_gate["alpha_threshold"].astype(float).values
                    buy_mask = (pv >= thr_gate)
                    sell_mask = (pv <= -thr_gate)
                else:
                    tscalar = (thr if thr is not None else 0.0)
                    buy_mask = (pv >= tscalar)
                    sell_mask = (pv <= -tscalar)
                base_dir = np.where(buy_mask, res_gate["cost_buy_baseline_ticks"], res_gate["cost_sell_baseline_ticks"]).astype(float)
                reg_dir = np.where(buy_mask, res_gate["cost_buy_regime_ticks"], res_gate["cost_sell_regime_ticks"]).astype(float)
                res_dir = res_gate.copy()
                res_dir["cost_baseline_ticks"] = base_dir
                res_dir["cost_regime_ticks"] = reg_dir
                res_dir["improvement_ticks"] = base_dir - reg_dir
                dir_summary = summarize_results(res_dir, tick_size=args.tick_size)
                dir_info = {
                    "gate_rate": gate_rate,
                    "directional_mean_improvement_ticks": float(np.nanmean(res_dir["improvement_ticks"].values)),
                    "directional_summary": dir_summary,
                }
            gating_info = {
                "alpha_threshold": thr,
                "alpha_threshold_csv": args.alpha_threshold_csv,
                "gate_rate": gate_rate,
                "improvement_ticks_gated_mean": float(np.nanmean(res["improvement_ticks_gated"].values)),
                "conditional_summary": cond_summary,
                "two_sided": bool(args.alpha_two_sided),
                "directional": dir_info,
            }
        except Exception as e:
            gating_info = {"error": str(e)}
    if args.gate_eval_only:
        # Restrict evaluation and outputs to gated snapshots only
        res_eval = res[gate.values].copy()
    # Save results and summary
    res_path = os.path.join(out_dir, "backtest_results.csv")
    res_eval.to_csv(res_path, index=False)
    summary = summarize_results(res_eval, tick_size=args.tick_size)
    if gating_info is not None:
        summary["gating"] = gating_info
    summ_path = os.path.join(out_dir, "backtest_summary.json")
    with open(summ_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "outputs": {
            "results_csv": res_path,
            "summary_json": summ_path,
        },
        "summary": summary,
    }, indent=2))


if __name__ == "__main__":
    main()
