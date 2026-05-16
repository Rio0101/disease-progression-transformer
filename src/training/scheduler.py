"""
Learning rate schedulers for clinical transformer training.
"""

from __future__ import annotations

import math

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau


class WarmupCosineScheduler(torch.optim.lr_scheduler.LambdaLR):
    """
    Linear warmup followed by cosine annealing decay.

    During warmup (step < warmup_steps):
        lr = base_lr * (step / warmup_steps)

    After warmup (step >= warmup_steps):
        lr = base_lr * [min_lr_ratio + 0.5*(1-min_lr_ratio)*(1+cos(pi*progress))]
    where progress = (step - warmup_steps) / (total_steps - warmup_steps).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.0,
    ):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

        super().__init__(optimizer, lr_lambda)


class WarmupConstantScheduler(torch.optim.lr_scheduler.LambdaLR):
    """Linear warmup followed by constant learning rate."""

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int):
        self.warmup_steps = warmup_steps

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            return 1.0

        super().__init__(optimizer, lr_lambda)


def get_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    **kwargs,
) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Build a learning rate scheduler by name.

    Args:
        optimizer: The optimizer to schedule.
        scheduler_type: One of "warmup_cosine", "cosine", "reduce_on_plateau",
                        "warmup_constant".
        **kwargs: Additional arguments forwarded to the scheduler constructor.

    Returns:
        Configured scheduler instance.
    """
    if scheduler_type == "warmup_cosine":
        return WarmupCosineScheduler(
            optimizer,
            warmup_steps=kwargs.get("warmup_steps", 200),
            total_steps=kwargs.get("total_steps", 5000),
            min_lr_ratio=kwargs.get("min_lr_ratio", 0.0),
        )
    elif scheduler_type == "cosine":
        return CosineAnnealingLR(
            optimizer,
            T_max=kwargs.get("T_max", 50),
            eta_min=kwargs.get("eta_min", 0.0),
        )
    elif scheduler_type == "reduce_on_plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode=kwargs.get("mode", "max"),
            factor=kwargs.get("factor", 0.5),
            patience=kwargs.get("patience", 5),
            verbose=True,
        )
    elif scheduler_type == "warmup_constant":
        return WarmupConstantScheduler(
            optimizer,
            warmup_steps=kwargs.get("warmup_steps", 200),
        )
    else:
        raise ValueError(
            f"Unknown scheduler_type: {scheduler_type!r}. "
            f"Supported: 'warmup_cosine', 'cosine', 'reduce_on_plateau', 'warmup_constant'."
        )
