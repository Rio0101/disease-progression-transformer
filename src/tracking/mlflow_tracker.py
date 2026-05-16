"""
MLflow experiment tracking utilities for the disease-progression-transformer project.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


def setup_experiment(name: str, tracking_uri: str = "mlruns") -> str:
    """
    Initialize or retrieve an MLflow experiment by name.

    Args:
        name:         Experiment name.
        tracking_uri: MLflow tracking URI (local directory or remote server).

    Returns:
        Experiment ID string.
    """
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(name)
    else:
        experiment_id = experiment.experiment_id

    mlflow.set_experiment(name)
    return experiment_id


def log_config(config: dict, run_id: Optional[str] = None) -> None:
    """
    Log a nested configuration dictionary as MLflow parameters.

    Flattens nested dicts with dot notation (e.g. model.d_model).

    Args:
        config: Configuration dictionary (may be nested).
        run_id: Optional MLflow run ID; if None, uses the active run.
    """
    import mlflow

    def _flatten(d: dict, prefix: str = "") -> Dict[str, str]:
        result = {}
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                result.update(_flatten(v, prefix=key))
            else:
                result[key] = str(v)
        return result

    flat = _flatten(config)
    # MLflow param keys have a 250 char limit; values have 500 char limit
    flat = {k[:250]: str(v)[:500] for k, v in flat.items()}

    if run_id:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_params(flat)
    else:
        mlflow.log_params(flat)


def log_epoch_metrics(
    epoch: int,
    train_metrics: dict,
    val_metrics: dict,
) -> None:
    """
    Log training and validation metrics for a given epoch.

    Args:
        epoch:        Current epoch number (1-indexed).
        train_metrics: Dict of training metric name → float value.
        val_metrics:   Dict of validation metric name → float value.
    """
    import mlflow

    combined = {**train_metrics, **val_metrics}
    numeric = {}
    for k, v in combined.items():
        try:
            numeric[k] = float(v)
        except (TypeError, ValueError):
            pass

    mlflow.log_metrics(numeric, step=epoch)


def log_model_artifact(model, model_name: str, output_dir: str) -> None:
    """
    Save a PyTorch model's state dict and log it as an MLflow artifact.

    Args:
        model:       Trained nn.Module.
        model_name:  Filename for the saved model (e.g. "best_model.pt").
        output_dir:  Local directory to save the file before logging.
    """
    import torch
    import mlflow

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    save_path = os.path.join(output_dir, model_name)
    torch.save(model.state_dict(), save_path)
    mlflow.log_artifact(save_path, artifact_path="models")


def log_plot(figure_path: str, artifact_dir: str = "plots") -> None:
    """
    Log a saved figure as an MLflow artifact.

    Args:
        figure_path:  Path to the saved figure file.
        artifact_dir: Artifact subdirectory in MLflow.
    """
    import mlflow

    if os.path.exists(figure_path):
        mlflow.log_artifact(figure_path, artifact_path=artifact_dir)


def log_evaluation_report(metrics: dict) -> None:
    """
    Log all evaluation metrics to the active MLflow run.

    Args:
        metrics: Flat dict of metric_name → float value.
    """
    import mlflow

    numeric = {}
    for k, v in metrics.items():
        try:
            numeric[k] = float(v)
        except (TypeError, ValueError):
            pass

    if numeric:
        mlflow.log_metrics(numeric)


def compare_runs(experiment_name: str, metric: str = "c_index") -> pd.DataFrame:
    """
    Retrieve and compare all runs in an MLflow experiment sorted by a metric.

    Args:
        experiment_name: MLflow experiment name.
        metric:          Metric to sort by (descending).

    Returns:
        DataFrame with one row per run, sorted by the metric descending.
    """
    import mlflow

    try:
        runs = mlflow.search_runs(
            experiment_names=[experiment_name],
            order_by=[f"metrics.val_{metric} DESC"],
        )
        return runs
    except Exception as e:
        print(f"Could not retrieve MLflow runs: {e}")
        return pd.DataFrame()
