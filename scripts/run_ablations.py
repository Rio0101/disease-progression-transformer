#!/usr/bin/env python3
"""
Run ablation studies across all configs in the ablations directory.

Usage:
    python scripts/run_ablations.py \\
        --base-config configs/base.yaml \\
        --ablation-dir configs/ablations/ \\
        --data-dir data/processed \\
        --output-dir ablation_results/
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.evaluation.ablation import AblationRunner


def main():
    parser = argparse.ArgumentParser(description="Run ablation studies")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--ablation-dir", default="configs/ablations")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output-dir", default="ablation_results")
    args = parser.parse_args()

    runner = AblationRunner(
        base_config_path=args.base_config,
        ablation_config_dir=args.ablation_dir,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )

    results_df = runner.run_all()
    print("\nAblation comparison table:")
    print(runner.compare_models(results_df))

    plot_path = os.path.join(args.output_dir, "ablation_comparison.png")
    runner.plot_ablation_comparison(results_df, plot_path)


if __name__ == "__main__":
    main()
