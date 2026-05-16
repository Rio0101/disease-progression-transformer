"""
Fusion module that combines event embeddings with temporal encodings.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class EmbeddingFusion(nn.Module):
    """
    Combine event embeddings with temporal encodings via addition or gating.

    fusion_type options:
      "add"  — simple element-wise addition (fast, parameter-free)
      "gate" — learned sigmoid gate: output = gate * event_emb + (1-gate) * temporal_emb
               where gate = sigmoid(Linear([event_emb; temporal_emb]))
    """

    def __init__(self, d_model: int, fusion_type: str = "add", dropout: float = 0.1):
        super().__init__()
        self.fusion_type = fusion_type

        if fusion_type == "gate":
            self.gate = nn.Linear(d_model * 2, d_model)
        elif fusion_type != "add":
            raise ValueError(f"Unknown fusion_type: {fusion_type!r}")

        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, event_emb: Tensor, temporal_emb: Tensor) -> Tensor:
        """
        Args:
            event_emb:    (B, L, d_model) event embeddings
            temporal_emb: (B, L, d_model) temporal encodings

        Returns:
            (B, L, d_model) fused representation
        """
        if self.fusion_type == "add":
            fused = event_emb + temporal_emb
        else:
            # Gate fusion
            concat = torch.cat([event_emb, temporal_emb], dim=-1)  # (B, L, 2*d_model)
            gate = torch.sigmoid(self.gate(concat))                  # (B, L, d_model)
            fused = gate * event_emb + (1.0 - gate) * temporal_emb

        return self.dropout(self.layer_norm(fused))
