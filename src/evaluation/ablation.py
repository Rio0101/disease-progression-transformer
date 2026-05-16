"""
Ablation study runner: train and evaluate multiple model configurations.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import pandas as pd


class AblationRunner:
    """
    Run ablation studies by training each config in ablation_config_dir
    against the base_config, then collecting results into a comparison table.

    Args:
        base_config_path:   Path to the base YAML configuration.
        ablation_config_dir: Directory containing override YAML files for ablations.
        data_dir:            Directory with preprocessed data splits.
        output_dir:          Directory to write ablation results.
    """

    def __init__(
        self,
        base_config_path: str,
        ablation_config_dir: str,
        data_dir: str,
        output_dir: str,
    ):
        self.base_config_path = base_config_path
        self.ablation_config_dir = Path(ablation_config_dir)
        self.data_dir = data_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_all(self) -> pd.DataFrame:
        """
        Run each ablation config sequentially and collect metrics.

        Returns:
            DataFrame with columns: config_name, c_index, auroc_365d, stage_6m_acc, ...
        """
        import subprocess
        import sys

        ablation_files = sorted(self.ablation_config_dir.glob("*.yaml"))
        records = []

        # Run baseline first
        configs_to_run = [("base", None)] + [
            (f.stem, str(f)) for f in ablation_files
        ]

        for name, override_path in configs_to_run:
            print(f"\n{'='*60}")
            print(f"Running ablation: {name}")
            print(f"{'='*60}")

            run_output_dir = self.output_dir / name
            run_output_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                sys.executable, "scripts/train.py",
                "--config", self.base_config_path,
                "--data-dir", self.data_dir,
                "--output-dir", str(run_output_dir),
                "--experiment-name", f"ablation_{name}",
            ]
            if override_path:
                cmd += ["--override", override_path]

            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
                if result.returncode != 0:
                    print(f"WARNING: ablation {name} failed:\n{result.stderr[-500:]}")
                    records.append({"config_name": name, "status": "FAILED"})
                    continue

                # Load best metrics from checkpoint
                metrics = self._load_metrics_from_dir(run_output_dir)
                metrics["config_name"] = name
                metrics["status"] = "OK"
                records.append(metrics)

            except subprocess.TimeoutExpired:
                print(f"WARNING: ablation {name} timed out")
                records.append({"config_name": name, "status": "TIMEOUT"})

        df = pd.DataFrame(records)
        df.to_csv(self.output_dir / "ablation_results.csv", index=False)
        print(f"\nAblation results saved to {self.output_dir / 'ablation_results.csv'}")
        return df

    def _load_metrics_from_dir(self, run_dir: Path) -> dict:
        """Load best metrics from a training run directory."""
        import torch

        best_path = run_dir / "best.pt"
        if best_path.exists():
            try:
                checkpoint = torch.load(best_path, map_location="cpu")
                return checkpoint.get("metrics", {})
            except Exception:
                pass

        # Try metrics log
        log_path = run_dir / "metrics.jsonl"
        if log_path.exists():
            import json
            records = []
            with open(log_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
            if records:
                # Return the record with best c_index
                best = max(records, key=lambda r: r.get("val_c_index", 0.0))
                return best

        return {}

    def compare_models(self, results_df: pd.DataFrame) -> str:
        """
        Generate a markdown comparison table of ablation results.

        Args:
            results_df: DataFrame from run_all().

        Returns:
            Markdown-formatted table string.
        """
        cols = ["config_name", "val_c_index", "val_auroc_365d", "val_stage_6m_acc"]
        available = [c for c in cols if c in results_df.columns]
        df = results_df[available].copy()
        df = df.sort_values("val_c_index", ascending=False) if "val_c_index" in df else df

        lines = []
        if available:
            header = " | ".join(available)
            lines.append(f"| {header} |")
            lines.append("|" + "|".join(["---"] * len(available)) + "|")
            for _, row in df.iterrows():
                vals = []
                for c in available:
                    v = row[c]
                    if isinstance(v, float):
                        vals.append(f"{v:.4f}")
                    else:
                        vals.append(str(v))
                lines.append("| " + " | ".join(vals) + " |")

        return "\n".join(lines)

    def plot_ablation_comparison(self, results_df: pd.DataFrame, output_path: str) -> None:
        """
        Plot a bar chart comparing C-index across ablation configurations.

        Args:
            results_df:  DataFrame from run_all().
            output_path: Path to save the figure.
        """
        import matplotlib.pyplot as plt

        if "val_c_index" not in results_df.columns:
            return

        df = results_df.dropna(subset=["val_c_index"]).copy()
        df = df.sort_values("val_c_index", ascending=True)

        fig, ax = plt.subplots(figsize=(10, max(4, len(df) * 0.5)))
        colors = ["steelblue" if r != "base" else "darkorange"
                  for r in df.get("config_name", df.index)]
        bars = ax.barh(df.get("config_name", df.index.astype(str)), df["val_c_index"],
                       color=colors)
        ax.axvline(x=0.5, color="red", linestyle="--", alpha=0.5, label="Random (0.5)")
        ax.set_xlabel("C-index")
        ax.set_title("Ablation Study — C-index Comparison")
        ax.legend()

        # Add value labels
        for bar, val in zip(bars, df["val_c_index"]):
            ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=9)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Ablation comparison plot saved to {output_path}")
