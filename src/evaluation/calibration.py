"""
Calibration analysis for survival and classification predictions.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


class CalibrationAnalyzer:
    """
    Tools for evaluating and visualizing prediction calibration.

    Provides:
      - Expected Calibration Error (ECE)
      - Reliability diagram data
      - Calibration plotting
      - Isotonic calibration
    """

    def compute_ece(self, y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
        """
        Compute Expected Calibration Error (ECE).

        ECE = sum_b |B_b| / N * |acc(b) - conf(b)|
        where B_b is the set of samples in bin b, acc(b) is the fraction of
        positive samples in the bin, and conf(b) is the mean predicted probability.

        Args:
            y_true: (N,) binary ground truth labels
            y_prob: (N,) predicted probabilities
            n_bins: Number of calibration bins

        Returns:
            ECE scalar (lower = better calibrated; 0 = perfect).
        """
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        bin_indices = np.digitize(y_prob, bins) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)

        N = len(y_true)
        ece = 0.0

        for b in range(n_bins):
            mask = bin_indices == b
            if mask.sum() == 0:
                continue
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            ece += (mask.sum() / N) * abs(acc - conf)

        return float(ece)

    def reliability_diagram_data(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10,
    ) -> pd.DataFrame:
        """
        Compute data for a reliability (calibration) diagram.

        Returns:
            DataFrame with columns: bin_center, mean_predicted, fraction_positive, count
        """
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        bin_indices = np.digitize(y_prob, bins) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)

        records = []
        for b in range(n_bins):
            mask = bin_indices == b
            count = int(mask.sum())
            if count == 0:
                records.append({
                    "bin_center": bin_centers[b],
                    "mean_predicted": bin_centers[b],
                    "fraction_positive": float("nan"),
                    "count": 0,
                })
            else:
                records.append({
                    "bin_center": float(bin_centers[b]),
                    "mean_predicted": float(y_prob[mask].mean()),
                    "fraction_positive": float(y_true[mask].mean()),
                    "count": count,
                })

        return pd.DataFrame(records)

    def plot_calibration(
        self,
        data: pd.DataFrame,
        output_path: str,
        model_name: str = "",
    ) -> None:
        """
        Plot a reliability diagram from calibration data.

        Args:
            data:        DataFrame from reliability_diagram_data().
            output_path: Path to save the figure.
            model_name:  Label for the model in the plot title.
        """
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 6))
        valid = data.dropna(subset=["fraction_positive"])

        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        ax.plot(
            valid["mean_predicted"],
            valid["fraction_positive"],
            "o-",
            color="steelblue",
            label=model_name or "Model",
        )
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title(f"Reliability Diagram{' — ' + model_name if model_name else ''}")
        ax.legend()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_multiple_calibrations(
        self,
        data_dict: Dict[str, pd.DataFrame],
        output_path: str,
    ) -> None:
        """
        Plot reliability diagrams for multiple models on the same axes.

        Args:
            data_dict:   Mapping from model_name → calibration DataFrame.
            output_path: Path to save the figure.
        """
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", linewidth=1.5)

        colors = plt.cm.tab10.colors
        for i, (name, data) in enumerate(data_dict.items()):
            valid = data.dropna(subset=["fraction_positive"])
            ax.plot(
                valid["mean_predicted"],
                valid["fraction_positive"],
                "o-",
                color=colors[i % len(colors)],
                label=name,
            )

        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title("Reliability Diagram — Model Comparison")
        ax.legend()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def isotonic_calibration(
        self,
        y_prob_train: np.ndarray,
        y_true_train: np.ndarray,
        y_prob_test: np.ndarray,
    ) -> np.ndarray:
        """
        Apply isotonic regression calibration fitted on training data.

        Args:
            y_prob_train: (N_train,) uncalibrated probabilities for fitting
            y_true_train: (N_train,) binary labels for fitting
            y_prob_test:  (N_test,)  uncalibrated probabilities to calibrate

        Returns:
            (N_test,) calibrated probabilities.
        """
        from sklearn.isotonic import IsotonicRegression

        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(y_prob_train, y_true_train)
        return ir.predict(y_prob_test).astype(np.float32)
