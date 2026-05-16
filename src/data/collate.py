"""
Custom collate function for batching ClinicalSequenceDataset items.
"""

from __future__ import annotations

from typing import Dict, List

import torch


def clinical_collate_fn(batch: List[Dict]) -> Dict:
    """
    Collate a list of dataset items into a batched dict of tensors.

    All sequences are already padded to max_seq_len in the Dataset.
    This function stacks them and builds the attention_mask tensor.

    Returns dict keys:
      event_codes:      (B, L) int64
      event_types:      (B, L) int64
      event_times:      (B, L) float32
      lab_values:       (B, L) float32
      attention_mask:   (B, L) int64  — 1=real token, 0=padding
      time_to_event:    (B,)   float32
      event_occurred:   (B,)   float32
      stage_6m:         (B,)   int64
      stage_12m:        (B,)   int64
      patient_ids:      List[str]
    """
    patient_ids = [item["patient_id"] for item in batch]

    return {
        "event_codes": torch.stack([item["event_codes"] for item in batch]),
        "event_types": torch.stack([item["event_types"] for item in batch]),
        "event_times": torch.stack([item["event_times"] for item in batch]),
        "lab_values": torch.stack([item["lab_values"] for item in batch]),
        "attention_mask": torch.stack([item["mask"] for item in batch]),
        "time_to_event": torch.stack([item["time_to_event"] for item in batch]),
        "event_occurred": torch.stack([item["event_occurred"] for item in batch]),
        "stage_6m": torch.stack([item["stage_6m"] for item in batch]),
        "stage_12m": torch.stack([item["stage_12m"] for item in batch]),
        "patient_ids": patient_ids,
    }
