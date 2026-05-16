"""
Training callbacks: early stopping, model checkpointing, and metrics logging.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn


class EarlyStopping:
    """
    Stop training when a monitored metric stops improving.

    Args:
        patience: Number of epochs with no improvement before stopping.
        metric:   Name of metric to monitor (must be in the metrics dict).
        mode:     "max" if higher is better (e.g. C-index), "min" if lower is better.
    """

    def __init__(self, patience: int, metric: str, mode: str = "max"):
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.best_value = float("-inf") if mode == "max" else float("inf")
        self.counter = 0
        self.should_stop = False

    def on_epoch_end(self, epoch: int, metrics: dict) -> bool:
        """
        Update state based on new metric value.

        Returns:
            True if training should stop, False otherwise.
        """
        if self.metric not in metrics:
            return False

        value = metrics[self.metric]

        if self.mode == "max":
            improved = value > self.best_value
        else:
            improved = value < self.best_value

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True

        return False


class ModelCheckpoint:
    """
    Save model checkpoints when a metric improves, keeping only the top-k.

    Args:
        save_dir: Directory to save checkpoints in.
        metric:   Metric name to monitor.
        mode:     "max" or "min".
        save_top_k: Maximum number of checkpoints to retain.
    """

    def __init__(
        self,
        save_dir: str,
        metric: str,
        mode: str = "max",
        save_top_k: int = 3,
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.metric = metric
        self.mode = mode
        self.save_top_k = save_top_k
        # List of (metric_value, filepath) sorted by metric
        self._saved: List[tuple] = []

    def on_epoch_end(
        self,
        epoch: int,
        metrics: dict,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> Optional[str]:
        """
        Save a checkpoint if this epoch's metric is among the top-k.

        Returns:
            Path to saved checkpoint, or None if not saved.
        """
        if self.metric not in metrics:
            return None

        value = metrics[self.metric]
        filepath = self.save_dir / f"checkpoint_epoch{epoch:03d}_{self.metric}{value:.4f}.pt"

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "metrics": metrics,
        }
        if optimizer is not None:
            state["optimizer_state_dict"] = optimizer.state_dict()

        torch.save(state, filepath)
        self._saved.append((value, str(filepath)))

        # Sort: best first
        reverse = self.mode == "max"
        self._saved.sort(key=lambda x: x[0], reverse=reverse)

        # Remove worst checkpoints beyond top-k
        while len(self._saved) > self.save_top_k:
            _, worst_path = self._saved.pop()  # last = worst
            if os.path.exists(worst_path):
                os.remove(worst_path)

        # Always save the best as "best.pt"
        best_path = self.save_dir / "best.pt"
        best_checkpoint_path = self._saved[0][1]
        if os.path.exists(best_checkpoint_path):
            import shutil
            shutil.copy2(best_checkpoint_path, best_path)

        return str(filepath)

    @property
    def best_model_path(self) -> Optional[str]:
        """Return path to the best checkpoint."""
        if not self._saved:
            return None
        return str(self.save_dir / "best.pt")


class MetricsLogger:
    """
    Append per-epoch metrics to a JSON-lines log file.

    Args:
        log_file: Path to the output log file (JSON-lines format).
    """

    def __init__(self, log_file: str):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(self, epoch: int, metrics: dict) -> None:
        """Append metrics for this epoch to the log file."""
        record = {"epoch": epoch, **metrics}
        with open(self.log_file, "a") as f:
            f.write(json.dumps(record) + "\n")

    def load(self) -> List[dict]:
        """Load all logged epoch records from disk."""
        if not self.log_file.exists():
            return []
        records = []
        with open(self.log_file, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
