"""
Shared utilities and data structures for the disease-progression-transformer project.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml


@dataclass
class PatientSequence:
    """Holds a single patient's clinical event sequence and labels."""

    patient_id: str
    event_codes: List[int]
    event_types: List[int]
    event_times: List[float]
    lab_values: List[float]
    seq_len: int
    time_to_event: float
    event_occurred: bool
    stage_6m: int
    stage_12m: int


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across torch, numpy, and Python."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Return total, trainable, and non-trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "non_trainable": total - trainable,
    }


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins on conflicts)."""
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(path: str, override_path: Optional[str] = None) -> dict:
    """
    Load a YAML config file and optionally deep-merge an override YAML on top.

    Args:
        path: Path to the base config YAML file.
        override_path: Optional path to an override YAML file whose values
                       are merged on top of the base config.

    Returns:
        Merged configuration dictionary.
    """
    with open(path, "r") as f:
        config = yaml.safe_load(f) or {}

    if override_path is not None:
        with open(override_path, "r") as f:
            override = yaml.safe_load(f) or {}
        config = _deep_merge(config, override)

    return config


def save_checkpoint(state: dict, path: str) -> None:
    """Save a checkpoint dictionary to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> dict:
    """
    Load a checkpoint from disk and restore model (and optionally optimizer) state.

    Returns:
        The full checkpoint dict (including epoch, metrics, etc.).
    """
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def format_time(seconds: float) -> str:
    """Format elapsed seconds into a human-readable string (e.g. '2h 03m 15s')."""
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    elif m > 0:
        return f"{m}m {s:02d}s"
    else:
        return f"{s}s"
