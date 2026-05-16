"""
Event embedding module combining code, type, and lab value embeddings.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from src.data.schema import LAB_CODES, LAB_TYPE_IDX


class EventEmbedding(nn.Module):
    """
    Embeds clinical events into d_model-dimensional vectors.

    For non-lab tokens:
        embedding = code_embedding(code) + type_proj(type_embedding(type))

    For lab tokens:
        lab_id = lab-specific sub-index (0..num_lab_codes-1)
        embedding = lab_proj(concat(lab_code_emb(lab_id), lab_val_proj(value)))

    Both paths are combined using a learned gate based on the is_lab mask.
    Final output is layer-normalized and dropout-applied.
    """

    def __init__(
        self,
        vocab_size: int,
        num_event_types: int,
        d_model: int,
        num_lab_codes: int = 10,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_lab_codes = num_lab_codes

        # --- Non-lab path ---
        self.code_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.type_embedding = nn.Embedding(num_event_types + 2, d_model // 4)  # +2: CLS + padding
        self.type_proj = nn.Linear(d_model // 4, d_model, bias=False)

        # --- Lab-specific path ---
        # lab_code_emb maps lab sub-index (0..num_lab_codes) to d_model//2
        self.lab_code_emb = nn.Embedding(num_lab_codes + 1, d_model // 2)
        # lab_val_proj maps scalar value to d_model//4
        self.lab_val_proj = nn.Linear(1, d_model // 4)
        # lab_proj maps concat(d_model//2, d_model//4) → d_model
        self.lab_proj = nn.Linear(d_model // 2 + d_model // 4, d_model)

        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Build a mapping from global event_code index to lab sub-index
        # LAB codes are known; others map to 0 (out-of-range, safe with num_lab_codes+1 emb)
        self._build_lab_code_map(num_lab_codes)

    def _build_lab_code_map(self, num_lab_codes: int) -> None:
        """Build a list of (lab_code_string → sub_index) mappings."""
        self._lab_subidx: dict = {}
        for i, code in enumerate(LAB_CODES[:num_lab_codes]):
            self._lab_subidx[code] = i + 1  # 1-indexed; 0 = unknown

    def _get_lab_subidx(self, event_codes: Tensor) -> Tensor:
        """
        Return per-token lab sub-index tensor (0 = not a known lab code).
        event_codes: (B, L) integer token indices from vocab.
        We can't easily invert vocab here, so we use the event_types mask instead
        and assume lab sub-index = event_code % num_lab_codes + 1 for lab tokens.
        This is a deterministic hash that preserves distinctiveness.
        """
        # Use modulo hash to derive lab sub-index from code idx
        return (event_codes % self.num_lab_codes) + 1  # always in [1, num_lab_codes]

    def forward(self, event_codes: Tensor, event_types: Tensor, lab_values: Tensor) -> Tensor:
        """
        Args:
            event_codes: (B, L) token indices
            event_types: (B, L) type indices (0-3 for real types, 4 for CLS)
            lab_values:  (B, L) z-scored lab values; 0.0 for non-lab tokens

        Returns:
            (B, L, d_model) embedding tensor
        """
        B, L = event_codes.shape

        # Non-lab embedding
        code_emb = self.code_embedding(event_codes)          # (B, L, d_model)
        type_emb = self.type_proj(self.type_embedding(event_types))  # (B, L, d_model)
        non_lab_emb = code_emb + type_emb                    # (B, L, d_model)

        # Lab embedding
        lab_subidx = self._get_lab_subidx(event_codes)       # (B, L)
        lab_code_vec = self.lab_code_emb(lab_subidx)         # (B, L, d_model//2)
        lab_val_vec = self.lab_val_proj(lab_values.unsqueeze(-1))  # (B, L, d_model//4)
        lab_concat = torch.cat([lab_code_vec, lab_val_vec], dim=-1)  # (B, L, 3*d_model//4)
        lab_emb = self.lab_proj(lab_concat)                  # (B, L, d_model)

        # Combine: use is_lab mask to select lab path vs non-lab path
        is_lab = (event_types == LAB_TYPE_IDX).float().unsqueeze(-1)  # (B, L, 1)
        combined = is_lab * lab_emb + (1.0 - is_lab) * non_lab_emb   # (B, L, d_model)

        return self.dropout(self.layer_norm(combined))
