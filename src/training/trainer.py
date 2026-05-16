"""
ClinicalTrainer: training loop with mixed precision, gradient accumulation, and callbacks.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluation.metrics import compute_all_metrics
from src.training.callbacks import EarlyStopping, MetricsLogger, ModelCheckpoint
from src.utils.helpers import format_time


class ClinicalTrainer:
    """
    Full training loop for clinical sequence models.

    Features:
      - Mixed precision training (CUDA only)
      - Gradient accumulation
      - Gradient clipping
      - EarlyStopping, ModelCheckpoint, MetricsLogger callbacks
      - Optional MLflow tracking
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        loss_fn: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        mlflow_tracker=None,
        callbacks: Optional[List] = None,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.mlflow_tracker = mlflow_tracker
        self.callbacks = callbacks or []
        self.device = device or torch.device("cpu")

        train_cfg = config.get("training", config)
        self.accumulation_steps = int(train_cfg.get("accumulation_steps", 1))
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.log_every = int(train_cfg.get("log_every", 50))
        self.mixed_precision = bool(train_cfg.get("mixed_precision", False))

        # Mixed precision only works on CUDA
        self.use_amp = self.mixed_precision and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.model.to(self.device)

        # History
        self.train_history: List[dict] = []
        self.val_history: List[dict] = []
        self.best_metrics: dict = {}

    def _move_batch(self, batch: dict) -> dict:
        """Move all tensor values in batch to the training device."""
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    def train_epoch(self) -> dict:
        """
        Run one training epoch.

        Returns:
            Dict of average losses over the epoch.
        """
        self.model.train()
        total_losses: Dict[str, float] = {}
        n_batches = 0
        self.optimizer.zero_grad()

        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        for step, batch in enumerate(pbar):
            batch = self._move_batch(batch)

            # Forward pass with optional mixed precision
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                output = self.model(batch)
                predictions = {
                    "survival": output.survival_logits,
                    "stage_6m": output.stage_6m_logits,
                    "stage_12m": output.stage_12m_logits,
                }
                targets = {
                    "time_to_event": batch["time_to_event"],
                    "event_occurred": batch["event_occurred"],
                    "stage_6m": batch["stage_6m"],
                    "stage_12m": batch["stage_12m"],
                }
                loss_dict = self.loss_fn(predictions, targets)
                loss = loss_dict["total"] / self.accumulation_steps

            # Backward
            self.scaler.scale(loss).backward()

            # Accumulate losses for logging
            for k, v in loss_dict.items():
                total_losses[k] = total_losses.get(k, 0.0) + v.item()
            n_batches += 1

            # Optimizer step after accumulation
            if (step + 1) % self.accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                if self.scheduler is not None and hasattr(self.scheduler, "step") and \
                        not isinstance(self.scheduler,
                                       torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step()

            if step % self.log_every == 0:
                pbar.set_postfix({"loss": f"{loss_dict['total'].item():.4f}"})

        # Handle remaining gradients if n_batches is not divisible by accumulation_steps
        if n_batches % self.accumulation_steps != 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()

        avg_losses = {f"train_{k}": v / max(n_batches, 1) for k, v in total_losses.items()}
        return avg_losses

    def eval_epoch(self) -> dict:
        """
        Evaluate on validation set.

        Returns:
            Dict with all evaluation metrics prefixed with "val_".
        """
        predictions_np, targets_np = self._collect_predictions(self.val_loader)
        metrics = compute_all_metrics(predictions_np, targets_np)
        return {f"val_{k}": v for k, v in metrics.items()}

    def fit(self, num_epochs: int) -> dict:
        """
        Run the full training loop.

        Args:
            num_epochs: Maximum number of epochs to train.

        Returns:
            Best validation metrics dict.
        """
        print(f"Training for up to {num_epochs} epochs on {self.device}")
        start_time = time.time()

        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()

            # Training
            train_metrics = self.train_epoch()
            self.train_history.append(train_metrics)

            # Validation
            val_metrics = self.eval_epoch()
            self.val_history.append(val_metrics)

            # Combine metrics for callbacks
            all_metrics = {**train_metrics, **val_metrics}

            # Update ReduceLROnPlateau if applicable
            if self.scheduler is not None and isinstance(
                self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                monitor = val_metrics.get("val_c_index", val_metrics.get("val_total", 0.0))
                self.scheduler.step(monitor)

            # Run callbacks
            should_stop = False
            for cb in self.callbacks:
                if hasattr(cb, "on_epoch_end"):
                    from src.training.callbacks import ModelCheckpoint
                    if isinstance(cb, ModelCheckpoint):
                        result = cb.on_epoch_end(epoch, all_metrics, self.model, self.optimizer)
                    else:
                        result = cb.on_epoch_end(epoch, all_metrics)
                    if isinstance(cb, EarlyStopping) and result:
                        should_stop = True

            # MLflow logging
            if self.mlflow_tracker is not None:
                try:
                    from src.tracking.mlflow_tracker import log_epoch_metrics
                    log_epoch_metrics(epoch, train_metrics, val_metrics)
                except Exception:
                    pass

            elapsed = time.time() - epoch_start
            c_idx = val_metrics.get("val_c_index", 0.0)
            train_loss = train_metrics.get("train_total", 0.0)
            print(
                f"Epoch {epoch:3d}/{num_epochs} | "
                f"loss: {train_loss:.4f} | "
                f"val_c_index: {c_idx:.4f} | "
                f"time: {format_time(elapsed)}"
            )

            # Track best metrics
            if not self.best_metrics or c_idx > self.best_metrics.get("val_c_index", -1):
                self.best_metrics = dict(all_metrics)

            if should_stop:
                print(f"Early stopping triggered at epoch {epoch}")
                break

        total_time = time.time() - start_time
        print(f"Training complete in {format_time(total_time)}")
        return self.best_metrics

    def _collect_predictions(
        self,
        loader: DataLoader,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Run the model over an entire DataLoader and collect numpy predictions/targets.

        Returns:
            (predictions, targets) dicts of numpy arrays.
        """
        self.model.eval()
        all_surv, all_stage6, all_stage12 = [], [], []
        all_tte, all_event, all_s6, all_s12 = [], [], [], []

        with torch.no_grad():
            for batch in loader:
                batch = self._move_batch(batch)
                output = self.model(batch)

                all_surv.append(output.survival_logits.cpu().numpy())
                all_stage6.append(output.stage_6m_logits.cpu().numpy())
                all_stage12.append(output.stage_12m_logits.cpu().numpy())
                all_tte.append(batch["time_to_event"].cpu().numpy())
                all_event.append(batch["event_occurred"].cpu().numpy())
                all_s6.append(batch["stage_6m"].cpu().numpy())
                all_s12.append(batch["stage_12m"].cpu().numpy())

        predictions = {
            "survival": np.concatenate(all_surv),
            "stage_6m": np.concatenate(all_stage6),
            "stage_12m": np.concatenate(all_stage12),
        }
        targets = {
            "time_to_event": np.concatenate(all_tte),
            "event_occurred": np.concatenate(all_event),
            "stage_6m": np.concatenate(all_s6),
            "stage_12m": np.concatenate(all_s12),
        }
        return predictions, targets
