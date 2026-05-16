"""
Vocabulary building, lab normalization, sequence construction, and data splits.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.schema import (
    ALL_CODES,
    CLS_IDX,
    CLS_TOKEN,
    EVENT_CODE_COL,
    EVENT_TIME_COL,
    EVENT_TYPE_COL,
    EVENT_OCCURRED_COL,
    EVENT_TYPE_TO_IDX,
    EVENT_VALUE_COL,
    LAB_CODES,
    MAX_SEQ_LEN,
    PAD_IDX,
    PAD_TOKEN,
    PATIENT_ID_COL,
    SPECIAL_TOKENS,
    STAGE_6M_COL,
    STAGE_12M_COL,
    SURVIVAL_TIME_COL,
    UNK_IDX,
    UNK_TOKEN,
)
from src.utils.helpers import PatientSequence


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

class Vocabulary:
    """Bidirectional mapping from string tokens to integer indices."""

    def __init__(self):
        self.token2idx: dict = {}
        self.idx2token: dict = {}

    def build_from_codes(self, codes: List[str]) -> None:
        """
        Build vocabulary from a list of clinical codes.
        Special tokens are assigned first:
          PAD → 0, UNK → 1, CLS → 2
        Then codes are assigned indices 3, 4, …
        """
        self.token2idx = {}
        self.idx2token = {}
        for idx, token in enumerate(SPECIAL_TOKENS):
            self.token2idx[token] = idx
            self.idx2token[idx] = token

        for code in codes:
            if code not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[code] = idx
                self.idx2token[idx] = code

    def encode(self, token: str) -> int:
        """Return index for token; falls back to UNK_IDX if unknown."""
        return self.token2idx.get(token, UNK_IDX)

    def decode(self, idx: int) -> str:
        """Return token string for index; falls back to UNK_TOKEN if unknown."""
        return self.idx2token.get(idx, UNK_TOKEN)

    def __len__(self) -> int:
        return len(self.token2idx)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"token2idx": self.token2idx}, f)

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        with open(path, "r") as f:
            data = json.load(f)
        vocab = cls()
        vocab.token2idx = data["token2idx"]
        vocab.idx2token = {int(v): k for k, v in vocab.token2idx.items()}
        return vocab


# ---------------------------------------------------------------------------
# Lab Normalizer
# ---------------------------------------------------------------------------

class LabNormalizer:
    """
    Per-lab-code z-score normalizer fitted on non-null training lab values.
    Missing values are mapped to 0.0 (the mean after normalization).
    """

    def __init__(self):
        self.stats: dict = {}  # lab_code → {"mean": float, "std": float}

    def fit(self, events_df: pd.DataFrame) -> None:
        """
        Fit per-lab-code mean/std from non-null lab values in events_df.

        Args:
            events_df: DataFrame with columns [event_type, event_code, event_value].
        """
        lab_df = events_df[
            (events_df[EVENT_TYPE_COL] == "lab") & events_df[EVENT_VALUE_COL].notna()
        ]
        for lab_code in LAB_CODES:
            vals = lab_df[lab_df[EVENT_CODE_COL] == lab_code][EVENT_VALUE_COL].values
            if len(vals) == 0:
                self.stats[lab_code] = {"mean": 0.0, "std": 1.0}
            else:
                m = float(np.mean(vals))
                s = float(np.std(vals))
                self.stats[lab_code] = {"mean": m, "std": max(s, 1e-6)}

    def transform(self, code: str, value: float) -> float:
        """
        Z-score normalize a lab value. Returns 0.0 for NaN or unknown codes.
        """
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return 0.0
        if code not in self.stats:
            return 0.0
        s = self.stats[code]
        return float((value - s["mean"]) / s["std"])

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.stats, f)

    @classmethod
    def load(cls, path: str) -> "LabNormalizer":
        normalizer = cls()
        with open(path, "rb") as f:
            normalizer.stats = pickle.load(f)
        return normalizer


# ---------------------------------------------------------------------------
# Sequence construction
# ---------------------------------------------------------------------------

def preprocess_patient_sequences(
    events_df: pd.DataFrame,
    patients_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    vocab: Vocabulary,
    lab_normalizer: LabNormalizer,
    max_seq_len: int = MAX_SEQ_LEN,
) -> List[PatientSequence]:
    """
    Build one PatientSequence per patient.

    Steps:
      1. Sort events by event_time ascending.
      2. Encode event_code via vocab; event_type via EVENT_TYPE_TO_IDX.
      3. Normalize lab values; other event values → 0.0.
      4. Prepend a CLS token (time=0, type=special=4, code=CLS_IDX).
      5. Clip total length to max_seq_len.

    Args:
        events_df: All events DataFrame.
        patients_df: Patient metadata DataFrame (must have patient_id).
        labels_df: Label DataFrame (must have patient_id + label columns).
        vocab: Fitted Vocabulary instance.
        lab_normalizer: Fitted LabNormalizer instance.
        max_seq_len: Maximum sequence length (including CLS token).

    Returns:
        List of PatientSequence objects.
    """
    # Index labels by patient_id for fast lookup
    labels_indexed = labels_df.set_index(PATIENT_ID_COL)

    # Pre-group events by patient
    events_by_patient = events_df.sort_values(EVENT_TIME_COL).groupby(PATIENT_ID_COL)

    sequences: List[PatientSequence] = []
    patient_ids = patients_df[PATIENT_ID_COL].tolist()

    for pid in patient_ids:
        # Fetch labels
        if pid not in labels_indexed.index:
            continue
        label_row = labels_indexed.loc[pid]
        time_to_event = float(label_row[SURVIVAL_TIME_COL])
        event_occurred = bool(label_row[EVENT_OCCURRED_COL])
        stage_6m = int(label_row[STAGE_6M_COL])
        stage_12m = int(label_row[STAGE_12M_COL])

        # Fetch events for this patient
        if pid not in events_by_patient.groups:
            pat_events = pd.DataFrame(columns=events_df.columns)
        else:
            pat_events = events_by_patient.get_group(pid)

        # Build lists (leave room for CLS at index 0)
        max_events = max_seq_len - 1
        pat_events = pat_events.head(max_events)

        event_codes: List[int] = []
        event_types: List[int] = []
        event_times: List[float] = []
        lab_values_list: List[float] = []

        for _, row in pat_events.iterrows():
            code = str(row[EVENT_CODE_COL])
            etype = str(row[EVENT_TYPE_COL])
            etime = float(row[EVENT_TIME_COL])
            evalue = row[EVENT_VALUE_COL]

            event_codes.append(vocab.encode(code))
            event_types.append(EVENT_TYPE_TO_IDX.get(etype, 0))
            event_times.append(etime)

            if etype == "lab":
                lab_values_list.append(lab_normalizer.transform(code, evalue))
            else:
                lab_values_list.append(0.0)

        # Prepend CLS token
        # CLS uses a special event_type index = NUM_EVENT_TYPES (4) to distinguish
        # from real types (0-3). This is handled in the embedding layer.
        event_codes = [CLS_IDX] + event_codes
        event_types = [4] + event_types  # 4 = special CLS type
        event_times = [0.0] + event_times
        lab_values_list = [0.0] + lab_values_list

        seq_len = len(event_codes)

        sequences.append(
            PatientSequence(
                patient_id=pid,
                event_codes=event_codes,
                event_types=event_types,
                event_times=event_times,
                lab_values=lab_values_list,
                seq_len=seq_len,
                time_to_event=time_to_event,
                event_occurred=event_occurred,
                stage_6m=stage_6m,
                stage_12m=stage_12m,
            )
        )

    return sequences


# ---------------------------------------------------------------------------
# Train / Val / Test split
# ---------------------------------------------------------------------------

def temporal_train_val_test_split(
    sequences: List[PatientSequence],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[PatientSequence], List[PatientSequence], List[PatientSequence]]:
    """
    Split sequences into train / val / test by patient_id hash for reproducibility.
    There is no temporal leakage at the patient level; each patient appears in
    exactly one split.

    Args:
        sequences: List of PatientSequence objects.
        val_ratio: Fraction of patients assigned to validation.
        test_ratio: Fraction of patients assigned to test.
        seed: Seed mixed into the hash for randomization.

    Returns:
        (train, val, test) lists of PatientSequence.
    """
    train, val, test = [], [], []

    for seq in sequences:
        # Hash patient_id + seed to get a deterministic float in [0, 1)
        key = f"{seq.patient_id}_{seed}"
        h = int(hashlib.md5(key.encode()).hexdigest(), 16)
        bucket = (h % 10000) / 10000.0  # float in [0, 1)

        if bucket < test_ratio:
            test.append(seq)
        elif bucket < test_ratio + val_ratio:
            val.append(seq)
        else:
            train.append(seq)

    return train, val, test
