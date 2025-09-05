# MicroAlpha: Market Microstructure and Execution Research

This repository contains research code for market microstructure analysis and execution optimization, focusing on alpha generation and regime-aware execution strategies.

## Project Structure

```
microalpha/
├── scripts/                  # Main Python scripts
│   ├── backtest_regime_execution.py  # Backtesting framework
│   ├── train_alpha.py                # Basic alpha generation
│   ├── train_alpha_xgb.py            # XGBoost-based alpha
│   ├── train_alpha_per_cluster.py    # Per-cluster alpha models
│   ├── train_alpha_cls.py            # Classification-based alpha
│   ├── build_alpha.py                # Alpha signal processing
│   ├── build_gate_combo.py           # Combined alpha scoring
│   ├── derive_alpha_thresholds.py    # Threshold optimization
│   └── optimize_thresholds_offline.py# Offline threshold optimization
├── outputs/                  # Output directory (not versioned)
│   └── best_result/          # Best performing configuration
│       ├── best_backtest_results.csv
│       ├── best_backtest_summary.json
│       └── best_metadata.json
└── README.md                 # This file
```

## Getting Started

1. **Prerequisites**
   - Python 3.8+
   - Required packages: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `pyarrow`

2. **Installation**
   ```bash
   # Create and activate virtual environment
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   
   # Install dependencies
   pip install -r requirements.txt
   ```

3. **Running the Backtester**
   ```bash
   python microalpha/scripts/backtest_regime_execution.py \
       --fingerprints microalpha/outputs/fingerprints.parquet \
       --clusters-csv microalpha/outputs/fingerprints_clusters.csv \
       --policy-csv microalpha/outputs/policy_overrides_v6.csv \
       --alpha-csv microalpha/outputs/alpha_combo.csv \
       --alpha-col combo_score \
       --alpha-threshold 0.008 \
       --gate-eval-only \
       --out-dir results/
   ```

## Best Results

The current best configuration achieves:
- **Improvement**: 0.239 bps (conditional on gating)
- **Gate Rate**: 6.07%
- **Key Components**:
  - Combined score: `pred_prob_cls * tanh(|pred_z_pc|)`
  - Threshold: 0.008 (90th percentile)
  - Single-sided gating

## License

This project is proprietary and confidential. All rights reserved.

## Contact

For inquiries, please contact the repository owner.
