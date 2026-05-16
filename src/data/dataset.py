"""
PyTorch Dataset for clinical patient sequences.
"""

from __future__ import annotations

from typing import Dict, List

import torch
from torch.utils.data import Dataset

from src.data.schema import MAX_SEQ_LEN, PAD_IDX
from src.utils.helpers import PatientSequence


class ClinicalSequenceDataset(Dataset):
    """
    Dataset wrapping a list of PatientSequence objects.

    Each item is a dict of tensors padded to max_seq_len:
      - event_codes:      (L,) int64
      - event_types:      (L,) int64
      - event_times:      (L,) float32
      - lab_values:       (L,) float32
      - mask:             (L,) int64 — 1 for real tokens, 0 for padding
      - time_to_event:    () float32
      - event_occurred:   () float32
      - stage_6m:         () int64
      - stage_12m:        () int64
      - patient_id:       str
    """

    def __init__(self, sequences: List[PatientSequence], max_seq_len: int = MAX_SEQ_LEN):
        self.sequences = sequences
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict:
        seq = self.sequences[idx]
        L = self.max_seq_len
        actual_len = min(seq.seq_len, L)

        # Allocate padded arrays
        event_codes = torch.zeros(L, dtype=torch.long)
        event_types = torch.zeros(L, dtype=torch.long)
        event_times = torch.zeros(L, dtype=torch.float)
        lab_values = torch.zeros(L, dtype=torch.float)
        mask = torch.zeros(L, dtype=torch.long)

        # Fill real tokens
        event_codes[:actual_len] = torch.tensor(seq.event_codes[:actual_len], dtype=torch.long)
        event_types[:actual_len] = torch.tensor(seq.event_types[:actual_len], dtype=torch.long)
        event_times[:actual_len] = torch.tensor(seq.event_times[:actual_len], dtype=torch.float)
        lab_values[:actual_len] = torch.tensor(seq.lab_values[:actual_len], dtype=torch.float)
        mask[:actual_len] = 1

        return {
            "event_codes": event_codes,
            "event_types": event_types,
            "event_times": event_times,
            "lab_values": lab_values,
            "mask": mask,
            "time_to_event": torch.tensor(seq.time_to_event, dtype=torch.float),
            "event_occurred": torch.tensor(float(seq.event_occurred), dtype=torch.float),
            "stage_6m": torch.tensor(seq.stage_6m, dtype=torch.long),
            "stage_12m": torch.tensor(seq.stage_12m, dtype=torch.long),
            "patient_id": seq.patient_id,
        }
