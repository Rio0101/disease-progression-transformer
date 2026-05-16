"""
Temporal encoding modules that map actual event timestamps to d_model vectors.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


class SinusoidalTemporalEncoding(nn.Module):
    """
    Sinusoidal encoding using actual time values (in days), not positional indices.

    For each dimension i:
      PE(t, 2i)   = sin(t / max_time^(2i / d_model))
      PE(t, 2i+1) = cos(t / max_time^(2i / d_model))
    """

    def __init__(self, d_model: int, max_time: float = 3650.0):
        super().__init__()
        self.d_model = d_model
        self.max_time = max_time

        # Precompute the inverse frequency terms: (d_model//2,)
        half_d = d_model // 2
        inv_freq = 1.0 / (max_time ** (torch.arange(0, half_d).float() * 2.0 / d_model))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, event_times: Tensor) -> Tensor:
        """
        Args:
            event_times: (B, L) float tensor of event times in days.

        Returns:
            (B, L, d_model) sinusoidal encoding.
        """
        # event_times: (B, L) → unsqueeze → (B, L, 1)
        t = event_times.unsqueeze(-1)  # (B, L, 1)
        # inv_freq: (half_d,) → reshape to (1, 1, half_d)
        inv_freq = self.inv_freq.unsqueeze(0).unsqueeze(0)  # (1, 1, half_d)
        # angles: (B, L, half_d)
        angles = t * inv_freq
        sin_enc = torch.sin(angles)
        cos_enc = torch.cos(angles)
        # Interleave sin/cos: (B, L, d_model)
        encoding = torch.cat([sin_enc, cos_enc], dim=-1)
        # If d_model is odd, trim the last dimension
        return encoding[..., :self.d_model]


class LearnedTemporalEncoding(nn.Module):
    """
    Learned temporal encoding via a small MLP:  1 → d_model//2 → d_model with GELU.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )

    def forward(self, event_times: Tensor) -> Tensor:
        """
        Args:
            event_times: (B, L) float tensor of event times.

        Returns:
            (B, L, d_model) encoding.
        """
        # Normalize time to [0, 1] range before passing through MLP
        t_norm = event_times.unsqueeze(-1) / 730.0  # (B, L, 1), 730 = max days
        return self.mlp(t_norm)  # (B, L, d_model)


class TemporalEncoding(nn.Module):
    """
    Wrapper that selects between sinusoidal, learned, or no temporal encoding.

    encoding_type options:
      "sinusoidal" — fixed sinusoidal based on actual time values
      "learned"    — small MLP
      "none"       — returns zeros (for ablation studies)
    """

    def __init__(self, d_model: int, encoding_type: str = "sinusoidal", **kwargs):
        super().__init__()
        self.encoding_type = encoding_type
        if encoding_type == "sinusoidal":
            max_time = kwargs.get("max_time", 3650.0)
            self.encoder = SinusoidalTemporalEncoding(d_model, max_time=max_time)
        elif encoding_type == "learned":
            self.encoder = LearnedTemporalEncoding(d_model)
        elif encoding_type == "none":
            self.encoder = None
        else:
            raise ValueError(f"Unknown temporal encoding type: {encoding_type!r}")
        self.d_model = d_model

    def forward(self, event_times: Tensor) -> Tensor:
        """
        Args:
            event_times: (B, L) float tensor.

        Returns:
            (B, L, d_model) encoding (zeros if encoding_type == "none").
        """
        if self.encoder is None:
            return torch.zeros(*event_times.shape, self.d_model, device=event_times.device)
        return self.encoder(event_times)
