#!/usr/bin/env python3
from __future__ import annotations
import os
import json
import argparse
import itertools
import subprocess
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
PROJ_DIR = THIS_DIR.parent


def run_backtest(args_list: list[str]) -> dict:
    cmd = [str(PROJ_DIR / '.venv' / 'bin' / 'python'), str(THIS_DIR / 'backtest_regime_execution.py')] + args_list
    pr = subprocess.run(cmd, cwd=str(PROJ_DIR), capture_output=True, text=True)
    if pr.returncode != 0:
        return {"error": pr.stderr.strip(), "stdout": pr.stdout.strip(), "cmd": " ".join(cmd)}
    try:
        out = json.loads(pr.stdout.strip())
        summ_path = out["outputs"]["summary_json"]
        with open(PROJ_DIR / summ_path, 'r') as f:
            summary = json.load(f)
        out["summary"] = summary
        return out
    except Exception as e:
        return {"error": str(e), "stdout": pr.stdout.strip(), "cmd": " ".join(cmd)}


def main():
    p = argparse.ArgumentParser(description="Sweep alpha gating and slippage params to maximize conditional bps")
    p.add_argument('--fingerprints', default=str(PROJ_DIR / 'outputs' / 'fingerprints.parquet'))
    p.add_argument('--clusters-csv', default=str(PROJ_DIR / 'outputs' / 'fingerprints_clusters.csv'))
    p.add_argument('--policy-csv', default=str(PROJ_DIR / 'outputs' / 'policy_overrides_v6.csv'))
    p.add_argument('--alpha-csv', default=str(PROJ_DIR / 'outputs' / 'alpha_basic.csv'))
    p.add_argument('--alpha-col', default='abs_pred_z')
    p.add_argument('--out-dir', default=str(PROJ_DIR / 'outputs' / 'sweep'))
    args = p.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    thresholds = [0.5, 1.0, 2.0, 3.0, 5.0]
    forward_list = [100, 200, 300]
    gamma_list = [0.5, 1.0, 1.5]
    near_bins_opts = ['0', '0,1']

    rows = []
    for thr, fwd, gam, near in itertools.product(thresholds, forward_list, gamma_list, near_bins_opts):
        odir = Path(args.out_dir) / f"z_thr{thr}_f{fwd}_g{gam}_near{near.replace(',', '')}"
        bt_args = [
            '--out-dir', str(odir),
            '--fingerprints', args.fingerprints,
            '--clusters-csv', args.clusters_csv,
            '--policy-csv', args.policy_csv,
            '--near-bins', near,
            '--alpha-csv', args.alpha_csv,
            '--alpha-col', args.alpha_col,
            '--alpha-threshold', str(thr),
            '--alpha-two-sided',
            '--gate-eval-only',
            '--forward-ms', str(fwd),
            '--gamma-real', str(gam),
        ]
        out = run_backtest(bt_args)
        record = {
            'thr': thr,
            'forward_ms': fwd,
            'gamma_real': gam,
            'near_bins': near,
            'out_dir': str(odir),
            'error': out.get('error'),
        }
        summ = out.get('summary') or {}
        gating = summ.get('gating') or {}
        cond = gating.get('conditional_summary') or {}
        record.update({
            'gate_rate': gating.get('gate_rate'),
            'mean_impr_ticks_cond': cond.get('mean_improvement_ticks'),
            'mean_impr_bps_cond': (cond.get('calibration') or {}).get('mean_improvement_bps_est'),
        })
        rows.append(record)
        print(json.dumps(record))

    # Write CSV summary
    import csv
    csv_path = Path(args.out_dir) / 'sweep_results.csv'
    cols = ['thr', 'forward_ms', 'gamma_real', 'near_bins', 'gate_rate', 'mean_impr_ticks_cond', 'mean_impr_bps_cond', 'out_dir', 'error']
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(str(csv_path))


if __name__ == '__main__':
    main()
