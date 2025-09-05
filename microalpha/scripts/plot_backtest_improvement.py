#!/usr/bin/env python
from __future__ import annotations
import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure local src/ is importable when running from repo
THIS_DIR = os.path.dirname(__file__)
PROJ_DIR = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(PROJ_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def ensure_out_dir(out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def load_data(out_dir: str, results_csv: str | None, summary_json: str | None) -> tuple[pd.DataFrame, dict]:
    results_csv = results_csv or os.path.join(out_dir, "backtest_results.csv")
    summary_json = summary_json or os.path.join(out_dir, "backtest_summary.json")
    if not os.path.exists(results_csv):
        raise FileNotFoundError(f"Missing results csv at {results_csv}. Run backtest_regime_execution.py first.")
    df = pd.read_csv(results_csv)
    summary = {}
    if os.path.exists(summary_json):
        with open(summary_json, "r") as f:
            summary = json.load(f)
    return df, summary


def maybe_load_mid_series(out_dir: str, fps_path: str | None, mid_column: str) -> pd.Series | None:
    """
    Try to load a mid price series aligned by timestamp_ns from fingerprints.parquet.
    Returns a Series indexed by timestamp_ns if available, else None.
    """
    fps_path = fps_path or os.path.join(out_dir, "fingerprints.parquet")
    if not os.path.exists(fps_path):
        return None
    try:
        fps = pd.read_parquet(fps_path, columns=["timestamp_ns", mid_column])
    except Exception:
        return None
    if mid_column not in fps.columns:
        return None
    s = fps.set_index("timestamp_ns")[mid_column]
    return s


def add_time_axis(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "timestamp_ns" in df.columns:
        t0 = df["timestamp_ns"].min()
        df["time_s"] = (df["timestamp_ns"] - t0) / 1e9
    else:
        df["time_s"] = np.arange(len(df), dtype=float)
    return df


def _load_cluster_weights(path: str | None) -> dict | None:
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cluster weights file not found: {path}")
    # Try JSON first
    try:
        with open(path, "r") as f:
            data = json.load(f)
        # normalize keys to strings
        return {str(k): float(v) for k, v in data.items()}
    except Exception:
        pass
    # Fallback: CSV with columns [cluster, weight]
    dfw = pd.read_csv(path)
    if not {"cluster", "weight"}.issubset(dfw.columns):
        raise ValueError("Cluster weights CSV must have columns: cluster, weight")
    return {str(r["cluster"]): float(r["weight"]) for _, r in dfw.iterrows()}


def add_bps_and_usd(
    df: pd.DataFrame,
    tick_size: float,
    mid_series: pd.Series | None,
    mid_constant: float,
    notional: float,
    cluster_weights: dict | None = None,
    top_pct: float | None = None,
    improvement_col: str = "improvement_ticks",
) -> pd.DataFrame:
    """
    Compute per-snapshot improvement in bps and USD using:
      bps_i = improvement_ticks_i * (tick_size / mid_i) * 10_000
      usd_i = (bps_i / 10_000) * (notional / N)  # evenly distribute notional
    """
    df = df.copy()
    if mid_series is not None and "timestamp_ns" in df.columns:
        mid_map = mid_series
        mids = df["timestamp_ns"].map(mid_map)
        # Fallback to constant where missing
        mids = mids.fillna(mid_constant)
    else:
        mids = pd.Series(mid_constant, index=df.index)

    # Avoid division by zero
    mids = mids.replace(0, np.nan)
    # Choose improvement column (prefer gated if available)
    if improvement_col not in df.columns:
        improvement_col = "improvement_ticks"
    df["improvement_bps"] = df[improvement_col] * (tick_size / mids.values) * 10_000.0

    # Notional allocation
    if top_pct is not None and 0.0 < float(top_pct) <= 1.0:
        # Concentrate notional evenly across top-X% snapshots by realized improvement (bps)
        N = max(len(df), 1)
        k = max(1, int(np.ceil(N * float(top_pct))))
        top_idx = df["improvement_bps"].nlargest(k).index
        df["snap_notional"] = 0.0
        df.loc[top_idx, "snap_notional"] = notional / k
    elif cluster_weights is None or "cluster" not in df.columns:
        N = max(len(df), 1)
        per_snap_notional = notional / N
        df["snap_notional"] = per_snap_notional
    else:
        # Normalize weights to sum to 1
        total_w = sum(max(float(w), 0.0) for w in cluster_weights.values()) or 1.0
        w_norm = {str(k): max(float(v), 0.0) / total_w for k, v in cluster_weights.items()}
        # Count snapshots per cluster
        counts = df.groupby("cluster").size().to_dict()
        # Map per-snapshot notional: notional * w[c] / count[c]
        def per_snap(c):
            c_key = str(c)
            w = w_norm.get(c_key, 0.0)
            denom = counts.get(c, 1)
            return notional * (w / max(denom, 1))
        df["snap_notional"] = df["cluster"].map(per_snap)

    df["improvement_usd"] = (df["improvement_bps"] / 10_000.0) * df["snap_notional"]
    return df


def maybe_load_heatmap(path: str | None) -> pd.DataFrame | None:
    if not path or not os.path.exists(path):
        return None
    try:
        hm = pd.read_csv(path)
        # Expect columns: price, side, expected_persistent_liquidity, avg_p_survive
        if not {"price", "avg_p_survive"}.issubset(hm.columns):
            return None
        # Average across sides if present
        hm_agg = hm.groupby("price")["avg_p_survive"].mean().reset_index()
        return hm_agg
    except Exception:
        return None


def apply_turnover_model(
    df: pd.DataFrame,
    mode: str,
    heatmap_df: pd.DataFrame | None,
    mid_series: pd.Series | None,
    tick_size: float,
    p_passive_default: float,
) -> tuple[pd.DataFrame, float]:
    """
    mode='scalar' -> no per-row change; caller will apply scalar multiplier.
    mode='model' -> compute per-snapshot turnover weight using A_regime and heatmap.
    Returns (df_with_turnover_w, mean_turnover_w)
    """
    df = df.copy()
    if mode != "model":
        df["turnover_w"] = 1.0
        return df, 1.0

    # Need A_regime for probability model. If missing, assume 0.7 baseline.
    A = df.get("A_regime", pd.Series(0.7, index=df.index)).astype(float)

    # Estimate passive fill probability from heatmap if available
    if heatmap_df is not None and mid_series is not None and "timestamp_ns" in df.columns:
        mid_map = mid_series
        mids = df["timestamp_ns"].map(mid_map).ffill().bfill().fillna(100.0)
        # Snap to tick grid to match heatmap price grid
        grid = np.round(mids.values / tick_size) * tick_size
        # Build mapping from price to survival
        hm_map = dict(zip(heatmap_df["price"].values, heatmap_df["avg_p_survive"].values))
        # Floating point matching: round to 8 decimals
        grid_round = np.round(grid.astype(float), 8)
        surv = np.array([hm_map.get(val, np.nan) for val in grid_round])
        # Compute passive probability; if survival missing, fall back to provided passive default directly
        p_passive_from_hm = np.clip(1.0 - surv, 0.0, 1.0)
        p_passive = np.where(np.isfinite(p_passive_from_hm), p_passive_from_hm, float(p_passive_default))
    else:
        p_passive = np.full(len(df), float(p_passive_default), dtype=float)

    # Model: p_fill = A * 1.0 (market) + (1-A) * p_passive (passive)
    p_fill = np.clip(A.values * 1.0 + (1.0 - A.values) * p_passive, 0.0, 1.0)
    df["turnover_w"] = p_fill
    mean_turnover = float(np.nanmean(p_fill))
    # Apply turnover weight to USD locally (probabilistic fill)
    df["improvement_usd"] = df["improvement_usd"] * df["turnover_w"]
    return df, mean_turnover


def plot_timeseries(df: pd.DataFrame, out_path: str, roll_n: int = 50) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(df["time_s"], df["improvement_ticks"], color="#2c7fb8", alpha=0.35, label="improvement (ticks)")
    if roll_n > 1 and len(df) >= roll_n:
        roll = df["improvement_ticks"].rolling(roll_n, min_periods=max(5, roll_n//5)).mean()
        plt.plot(df["time_s"], roll, color="#f03b20", linewidth=2.0, label=f"rolling mean (n={roll_n})")
    plt.axhline(0.0, color="black", linewidth=1.0, linestyle=":")
    plt.xlabel("time (s)")
    plt.ylabel("improvement (ticks)")
    plt.title("Regime-aware improvement over time")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_histogram(df: pd.DataFrame, out_path: str, bins: int = 60) -> None:
    plt.figure(figsize=(6, 4))
    plt.hist(df["improvement_ticks"], bins=bins, color="#41ab5d", alpha=0.8, edgecolor="white")
    plt.axvline(0.0, color="black", linewidth=1.0, linestyle=":")
    plt.xlabel("improvement (ticks)")
    plt.ylabel("count")
    plt.title("Distribution of per-snapshot improvement (ticks)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_cumulative(df: pd.DataFrame, out_path: str) -> None:
    plt.figure(figsize=(10, 4))
    cum = df["improvement_ticks"].cumsum()
    plt.plot(df["time_s"], cum, color="#756bb1", linewidth=1.8)
    plt.axhline(0.0, color="black", linewidth=1.0, linestyle=":")
    plt.xlabel("time (s)")
    plt.ylabel("cumulative improvement (ticks)")
    plt.title("Cumulative regime-aware improvement")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_by_cluster(df: pd.DataFrame, out_path: str) -> None:
    grp = df.groupby("cluster")["improvement_ticks"]
    stats = grp.agg(["mean", "std", "count"]).reset_index()
    stats["sem"] = stats["std"] / np.sqrt(stats["count"].clip(lower=1))
    stats["ci95"] = 1.96 * stats["sem"]

    plt.figure(figsize=(8, 4))
    x = np.arange(len(stats))
    plt.bar(x, stats["mean"], yerr=stats["ci95"], color="#fb6a4a", alpha=0.85, capsize=3)
    plt.xticks(x, [str(c) for c in stats["cluster"]])
    plt.axhline(0.0, color="black", linewidth=1.0, linestyle=":")
    plt.xlabel("cluster")
    plt.ylabel("mean improvement (ticks)")
    plt.title("Mean improvement by cluster (95% CI)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_timeseries_bps(df: pd.DataFrame, out_path: str, roll_n: int = 50) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(df["time_s"], df["improvement_bps"], color="#238b45", alpha=0.5, label="improvement (bps)")
    if roll_n > 1 and len(df) >= roll_n:
        roll = df["improvement_bps"].rolling(roll_n, min_periods=max(5, roll_n//5)).mean()
        plt.plot(df["time_s"], roll, color="#e6550d", linewidth=2.0, label=f"rolling mean (n={roll_n})")
    plt.axhline(0.0, color="black", linewidth=1.0, linestyle=":")
    plt.xlabel("time (s)")
    plt.ylabel("improvement (bps)")
    plt.title("Regime-aware improvement over time (bps)")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_cumulative_usd(df: pd.DataFrame, out_path: str) -> None:
    plt.figure(figsize=(10, 4))
    cum_usd = df["improvement_usd"].cumsum()
    plt.plot(df["time_s"], cum_usd, color="#6a51a3", linewidth=1.8)
    plt.axhline(0.0, color="black", linewidth=1.0, linestyle=":")
    plt.xlabel("time (s)")
    plt.ylabel("cumulative PnL (USD)")
    plt.title("Cumulative regime-aware improvement (USD)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_by_cluster_bps(df: pd.DataFrame, out_path: str) -> None:
    grp = df.groupby("cluster")["improvement_bps"]
    stats = grp.agg(["mean", "std", "count"]).reset_index()
    stats["sem"] = stats["std"] / np.sqrt(stats["count"].clip(lower=1))
    stats["ci95"] = 1.96 * stats["sem"]

    plt.figure(figsize=(8, 4))
    x = np.arange(len(stats))
    plt.bar(x, stats["mean"], yerr=stats["ci95"], color="#fd8d3c", alpha=0.85, capsize=3)
    plt.xticks(x, [str(c) for c in stats["cluster"]])
    plt.axhline(0.0, color="black", linewidth=1.0, linestyle=":")
    plt.xlabel("cluster")
    plt.ylabel("mean improvement (bps)")
    plt.title("Mean improvement by cluster (bps, 95% CI)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_by_cluster_usd(df: pd.DataFrame, out_path: str) -> None:
    grp = df.groupby("cluster")["improvement_usd"]
    totals = grp.sum().reset_index()

    plt.figure(figsize=(8, 4))
    x = np.arange(len(totals))
    plt.bar(x, totals["improvement_usd"], color="#3182bd", alpha=0.85)
    plt.xticks(x, [str(c) for c in totals["cluster"]])
    plt.axhline(0.0, color="black", linewidth=1.0, linestyle=":")
    plt.xlabel("cluster")
    plt.ylabel("total improvement (USD)")
    plt.title("Total regime-aware improvement by cluster (USD)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot charts showing backtest improvement from regime-aware execution (ticks, bps, USD)")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (default: microalpha/outputs)")
    parser.add_argument("--results-csv", type=str, default=None, help="Path to backtest_results.csv")
    parser.add_argument("--summary-json", type=str, default=None, help="Path to backtest_summary.json")
    parser.add_argument("--roll-n", type=int, default=50, help="Rolling window for timeseries smoothing")
    parser.add_argument("--bins", type=int, default=60, help="Histogram bins")
    parser.add_argument("--tick-size", type=float, default=0.01, help="Tick size for conversion to bps")
    parser.add_argument("--mid-constant", type=float, default=100.0, help="Constant mid price to use if mid series not available")
    parser.add_argument("--fingerprints", type=str, default=None, help="Path to fingerprints.parquet (to read mid column)")
    parser.add_argument("--mid-column", type=str, default="mid", help="Mid price column name in fingerprints.parquet")
    parser.add_argument("--notional", type=float, default=100_000_000.0, help="Total notional in USD to attribute across snapshots")
    parser.add_argument("--cluster-weights", type=str, default=None, help="Path to JSON or CSV with cluster weights {cluster: weight}")
    parser.add_argument("--top-pct", type=float, default=None, help="Concentrate notional on the top-X fraction (0-1] of snapshots by realized improvement (bps); overrides cluster weights [scenario-only]")
    parser.add_argument("--turnover-x", type=float, default=1.0, help="Scale USD PnL by assumed turnover (scalar, optimistic)")
    parser.add_argument("--turnover-mode", type=str, default="scalar", choices=["scalar", "model"], help="Turnover application mode: scalar or model-based per-snapshot probability")
    parser.add_argument("--heatmap", type=str, default=None, help="Path to heatmap.csv to estimate passive fill probability")
    parser.add_argument("--p-passive-default", type=float, default=0.05, help="Fallback passive fill probability when heatmap missing")
    parser.add_argument("--bootstrap-n", type=int, default=0, help="Number of bootstrap resamples for USD CI (0 to disable)")
    parser.add_argument("--bootstrap-alpha", type=float, default=0.05, help="Alpha for bootstrap confidence intervals")
    parser.add_argument("--time-split-ratio", type=float, default=None, help="If set (0-1), compute summaries on early/late split by time order")
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(__file__))
    out_dir = ensure_out_dir(args.out_dir or os.path.join(proj_root, "outputs"))

    df, summary = load_data(out_dir, args.results_csv, args.summary_json)
    df = add_time_axis(df)

    # Load mid series (optional) and compute bps & USD
    mid_series = maybe_load_mid_series(out_dir, args.fingerprints, args.mid_column)
    weights = _load_cluster_weights(args.cluster_weights)
    # Choose improvement column (prefer gated if present)
    improvement_col = "improvement_ticks_gated" if "improvement_ticks_gated" in df.columns else "improvement_ticks"
    df = add_bps_and_usd(
        df,
        tick_size=args.tick_size,
        mid_series=mid_series,
        mid_constant=args.mid_constant,
        notional=args.notional,
        cluster_weights=weights,
        top_pct=args.top_pct,
        improvement_col=improvement_col,
    )
    # Apply turnover (scalar or model)
    heatmap_df = maybe_load_heatmap(args.heatmap or os.path.join(out_dir, "heatmap.csv"))
    if args.turnover_mode == "model":
        df, mean_turnover = apply_turnover_model(df, mode="model", heatmap_df=heatmap_df, mid_series=mid_series, tick_size=args.tick_size, p_passive_default=args.p_passive_default)
        scalar_turnover = float(args.turnover_x)
    else:
        mean_turnover = 1.0
        scalar_turnover = float(args.turnover_x)
        if scalar_turnover and scalar_turnover != 1.0:
            df["improvement_usd"] = df["improvement_usd"] * scalar_turnover

    # Define output plot paths
    paths = {
        "timeseries": os.path.join(out_dir, "backtest_improvement_timeseries.png"),
        "hist": os.path.join(out_dir, "backtest_improvement_hist.png"),
        "cumulative": os.path.join(out_dir, "backtest_improvement_cumulative.png"),
        "by_cluster": os.path.join(out_dir, "backtest_improvement_by_cluster.png"),
        "timeseries_bps": os.path.join(out_dir, "backtest_improvement_timeseries_bps.png"),
        "by_cluster_bps": os.path.join(out_dir, "backtest_improvement_by_cluster_bps.png"),
        "by_cluster_usd": os.path.join(out_dir, "backtest_improvement_by_cluster_usd.png"),
        "cumulative_usd": os.path.join(out_dir, "backtest_improvement_cumulative_usd.png"),
    }

    # Generate plots (ticks)
    plot_timeseries(df, paths["timeseries"], roll_n=args.roll_n)
    plot_histogram(df, paths["hist"], bins=args.bins)
    plot_cumulative(df, paths["cumulative"])
    if "cluster" in df.columns:
        plot_by_cluster(df, paths["by_cluster"])

    # Generate plots (bps and USD)
    plot_timeseries_bps(df, paths["timeseries_bps"], roll_n=args.roll_n)
    if "cluster" in df.columns:
        plot_by_cluster_bps(df, paths["by_cluster_bps"])
        plot_by_cluster_usd(df, paths["by_cluster_usd"])
    plot_cumulative_usd(df, paths["cumulative_usd"])

    # Optional: bootstrap CI for total USD (and by-cluster if available)
    ci_info = {}
    if args.bootstrap_n and args.bootstrap_n > 0:
        rng = np.random.default_rng(seed=42)
        N = len(df)
        totals = []
        for _ in range(int(args.bootstrap_n)):
            idx = rng.integers(0, N, size=N)
            totals.append(float(np.nansum(df["improvement_usd"].values[idx])))
        lo = float(np.nanpercentile(totals, 100 * (args.bootstrap_alpha / 2)))
        hi = float(np.nanpercentile(totals, 100 * (1 - args.bootstrap_alpha / 2)))
        ci_info["overall"] = {"mean": float(np.nanmean(totals)), "low": lo, "high": hi, "alpha": args.bootstrap_alpha, "n": int(args.bootstrap_n)}
        # By-cluster CI
        if "cluster" in df.columns:
            ci_info["by_cluster"] = {}
            clusters = sorted(df["cluster"].dropna().unique().tolist())
            for c in clusters:
                mask = (df["cluster"] == c).values
                cluster_totals = []
                for _ in range(int(args.bootstrap_n)):
                    idx = rng.integers(0, N, size=N)
                    cluster_totals.append(float(np.nansum(df["improvement_usd"].values[idx][mask[idx]])))
                lo_c = float(np.nanpercentile(cluster_totals, 100 * (args.bootstrap_alpha / 2)))
                hi_c = float(np.nanpercentile(cluster_totals, 100 * (1 - args.bootstrap_alpha / 2)))
                ci_info["by_cluster"][str(c)] = {"mean": float(np.nanmean(cluster_totals)), "low": lo_c, "high": hi_c}

    # Optional: time split summaries
    split_info = None
    if args.time_split_ratio and 0.0 < float(args.time_split_ratio) < 1.0:
        N = len(df)
        k = int(np.floor(N * float(args.time_split_ratio)))
        early = df.iloc[:k]
        late = df.iloc[k:]
        split_info = {
            "ratio": float(args.time_split_ratio),
            "early_total_usd": float(np.nansum(early["improvement_usd"])),
            "late_total_usd": float(np.nansum(late["improvement_usd"])),
            "early_mean_bps": float(np.nanmean(early["improvement_bps"])),
            "late_mean_bps": float(np.nanmean(late["improvement_bps"])),
        }

    # Print a small summary to stdout for convenience
    mean_imp_ticks = float(np.nanmean(df["improvement_ticks"]))
    mean_imp_bps = float(np.nanmean(df["improvement_bps"]))
    total_usd = float(np.nansum(df["improvement_usd"]))
    print(json.dumps({
        "plots": paths,
        "mean_improvement_ticks": mean_imp_ticks,
        "mean_improvement_bps": mean_imp_bps,
        "total_pnl_usd": total_usd,
        "turnover": {"mode": args.turnover_mode, "scalar": scalar_turnover, "mean_model": mean_turnover},
        "summary": summary,
        "bootstrap": ci_info,
        "time_split": split_info,
    }, indent=2))


if __name__ == "__main__":
    main()
