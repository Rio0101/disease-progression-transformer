"""
Multi-task loss combining survival analysis with disease stage classification.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.losses.survival import cox_ph_loss, deephit_loss, survival_cross_entropy_loss


class MultiTaskLoss(nn.Module):
    """
    Weighted combination of survival loss and disease stage classification losses.

    Optionally applies Kendall et al. (2018) uncertainty-based task weighting,
    where each task's weight is learned via a log-variance parameter:
        L_total = sum_i [ (1 / (2 * sigma_i^2)) * L_i + log(sigma_i) ]

    Args:
        task_weights: Dict mapping task name to float weight.
                      e.g. {"survival": 1.0, "stage_6m": 0.5, "stage_12m": 0.5}
        loss_type:    Survival loss type: "cox", "survival_ce", or "deephit".
        use_uncertainty_weighting: If True, learn log-variances per task.
    """

    def __init__(
        self,
        task_weights: Dict[str, float],
        loss_type: str = "cox",
        use_uncertainty_weighting: bool = False,
    ):
        super().__init__()
        self.task_weights = task_weights
        self.loss_type = loss_type
        self.use_uncertainty_weighting = use_uncertainty_weighting

        if use_uncertainty_weighting:
            # Learnable log-variances per task (initialized to 0 → sigma^2 = 1)
            self.log_var_survival = nn.Parameter(torch.zeros(1))
            self.log_var_stage_6m = nn.Parameter(torch.zeros(1))
            self.log_var_stage_12m = nn.Parameter(torch.zeros(1))

    def _survival_loss(self, pred: Tensor, targets: Dict[str, Tensor]) -> Tensor:
        time_to_event = targets["time_to_event"]
        event_occurred = targets["event_occurred"]

        if self.loss_type == "cox":
            return cox_ph_loss(pred, time_to_event, event_occurred)
        elif self.loss_type == "survival_ce":
            # pred should be hazard logits for bins; apply sigmoid
            return survival_cross_entropy_loss(
                torch.sigmoid(pred),
                targets.get("time_bins", (time_to_event / 30).long().clamp(0, pred.size(-1) - 1)),
                event_occurred,
            )
        elif self.loss_type == "deephit":
            return deephit_loss(
                torch.sigmoid(pred),
                targets.get("time_bins", (time_to_event / 30).long().clamp(0, pred.size(-1) - 1)),
                event_occurred,
            )
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type!r}")

    def forward(
        self,
        predictions: Dict[str, Tensor],
        targets: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """
        Compute per-task losses and their weighted sum.

        Args:
            predictions: dict with keys "survival", "stage_6m", "stage_12m"
            targets: dict with keys "time_to_event", "event_occurred",
                     "stage_6m", "stage_12m"

        Returns:
            dict with keys "total", "survival", "stage_6m", "stage_12m"
        """
        # --- Individual losses ---
        surv_loss = self._survival_loss(predictions["survival"], targets)
        stage6_loss = F.cross_entropy(predictions["stage_6m"], targets["stage_6m"])
        stage12_loss = F.cross_entropy(predictions["stage_12m"], targets["stage_12m"])

        if self.use_uncertainty_weighting:
            # Kendall et al. uncertainty weighting
            # L_total = sum_i [ exp(-log_var_i) * L_i + log_var_i ]
            precision_surv = torch.exp(-self.log_var_survival)
            precision_6m = torch.exp(-self.log_var_stage_6m)
            precision_12m = torch.exp(-self.log_var_stage_12m)

            total = (
                precision_surv * surv_loss + self.log_var_survival
                + precision_6m * stage6_loss + self.log_var_stage_6m
                + precision_12m * stage12_loss + self.log_var_stage_12m
            ).squeeze()
        else:
            # Fixed task weights
            w_surv = self.task_weights.get("survival", 1.0)
            w_6m = self.task_weights.get("stage_6m", 0.5)
            w_12m = self.task_weights.get("stage_12m", 0.5)
            total = w_surv * surv_loss + w_6m * stage6_loss + w_12m * stage12_loss

        return {
            "total": total,
            "survival": surv_loss,
            "stage_6m": stage6_loss,
            "stage_12m": stage12_loss,
        }
