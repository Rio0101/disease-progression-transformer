"""
Standard evaluation and training visualization plots.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def plot_survival_curves(
    time_grid: np.ndarray,
    survival_probs_dict: Dict[str, np.ndarray],
    output_path: str,
) -> None:
    """
    Plot survival curves for multiple models or patient groups.

    Args:
        time_grid:            (T,) array of time points.
        survival_probs_dict:  Mapping from label → (T,) array of survival probabilities.
        output_path:          Path to save the figure.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10.colors

    for i, (label, surv_probs) in enumerate(survival_probs_dict.items()):
        ax.step(time_grid, surv_probs, where="post",
                color=colors[i % len(colors)], label=label, linewidth=2)

    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Survival Probability")
    ax.set_title("Predicted Survival Curves")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, time_grid[-1])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_time_dependent_auroc(
    auroc_dict: Dict[str, Dict[float, float]],
    output_path: str,
) -> None:
    """
    Plot time-dependent AUROC curves for one or more models.

    Args:
        auroc_dict:   Mapping from model_name → {time: auroc_value}.
        output_path:  Path to save the figure.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10.colors
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="Random")

    for i, (model_name, time_auroc) in enumerate(auroc_dict.items()):
        times = sorted(time_auroc.keys())
        aurocs = [time_auroc[t] for t in times]
        aurocs_clean = [a for a in aurocs if not np.isnan(a)]
        times_clean = [t for t, a in zip(times, aurocs) if not np.isnan(a)]
        ax.plot(times_clean, aurocs_clean, "o-",
                color=colors[i % len(colors)], label=model_name, linewidth=2, markersize=6)

    ax.set_xlabel("Evaluation Time (days)")
    ax.set_ylabel("Time-Dependent AUROC")
    ax.set_title("Incident/Dynamic AUROC Over Time")
    ax.legend()
    ax.set_ylim(0.4, 1.0)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curves(
    train_losses: List[float],
    val_losses: List[float],
    output_path: str,
    metric_name: str = "Loss",
) -> None:
    """
    Plot training and validation learning curves over epochs.

    Args:
        train_losses: List of per-epoch training loss (or metric) values.
        val_losses:   List of per-epoch validation loss (or metric) values.
        output_path:  Path to save the figure.
        metric_name:  Label for the y-axis.
    """
    import matplotlib.pyplot as plt

    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, "b-o", label=f"Train {metric_name}", markersize=4)
    ax.plot(epochs[:len(val_losses)], val_losses, "r-o",
            label=f"Val {metric_name}", markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric_name)
    ax.set_title(f"Learning Curves — {metric_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_curve(data: pd.DataFrame, output_path: str) -> None:
    """
    Plot a calibration reliability diagram from a DataFrame.

    Args:
        data:         DataFrame with columns mean_predicted, fraction_positive.
        output_path:  Path to save the figure.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    valid = data.dropna(subset=["fraction_positive"])

    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", linewidth=1.5)
    ax.plot(valid["mean_predicted"], valid["fraction_positive"],
            "o-", color="steelblue", label="Model", markersize=6)

    ax.fill_between(
        valid["mean_predicted"],
        valid["fraction_positive"],
        valid["mean_predicted"],
        alpha=0.15,
        color="steelblue",
    )

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Reliability Diagram")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
