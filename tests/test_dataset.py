"""Tests for ClinicalSequenceDataset and clinical_collate_fn."""

import pytest
import torch
from torch.utils.data import DataLoader

from src.data.collate import clinical_collate_fn
from src.data.dataset import ClinicalSequenceDataset
from src.data.preprocessing import temporal_train_val_test_split
from src.data.schema import MAX_SEQ_LEN
from src.utils.helpers import PatientSequence


def test_dataset_length(sample_sequences):
    ds = ClinicalSequenceDataset(sample_sequences, max_seq_len=20)
    assert len(ds) == len(sample_sequences)


def test_dataset_getitem_keys(sample_sequences):
    ds = ClinicalSequenceDataset(sample_sequences, max_seq_len=20)
    item = ds[0]
    expected_keys = {
        "event_codes", "event_types", "event_times", "lab_values",
        "mask", "time_to_event", "event_occurred", "stage_6m", "stage_12m", "patient_id",
    }
    assert set(item.keys()) == expected_keys


def test_dataset_tensor_shapes(sample_sequences):
    max_len = 20
    ds = ClinicalSequenceDataset(sample_sequences, max_seq_len=max_len)
    item = ds[0]
    assert item["event_codes"].shape == (max_len,)
    assert item["event_types"].shape == (max_len,)
    assert item["event_times"].shape == (max_len,)
    assert item["lab_values"].shape == (max_len,)
    assert item["mask"].shape == (max_len,)
    assert item["time_to_event"].shape == ()
    assert item["event_occurred"].shape == ()
    assert item["stage_6m"].shape == ()
    assert item["stage_12m"].shape == ()


def test_dataset_mask_real_vs_pad(sample_sequences):
    max_len = 20
    ds = ClinicalSequenceDataset(sample_sequences, max_seq_len=max_len)
    seq = sample_sequences[0]
    item = ds[0]
    mask = item["mask"]

    # Real tokens should have mask=1
    real_len = min(seq.seq_len, max_len)
    assert mask[:real_len].sum() == real_len

    # Padding tokens should have mask=0
    if real_len < max_len:
        assert mask[real_len:].sum() == 0


def test_dataset_dtype(sample_sequences):
    ds = ClinicalSequenceDataset(sample_sequences, max_seq_len=20)
    item = ds[0]
    assert item["event_codes"].dtype == torch.long
    assert item["event_types"].dtype == torch.long
    assert item["event_times"].dtype == torch.float
    assert item["lab_values"].dtype == torch.float
    assert item["stage_6m"].dtype == torch.long
    assert item["stage_12m"].dtype == torch.long


def test_collate_fn_shapes(sample_sequences):
    max_len = 20
    ds = ClinicalSequenceDataset(sample_sequences, max_seq_len=max_len)
    items = [ds[i] for i in range(4)]
    batch = clinical_collate_fn(items)

    B = 4
    assert batch["event_codes"].shape == (B, max_len)
    assert batch["event_types"].shape == (B, max_len)
    assert batch["event_times"].shape == (B, max_len)
    assert batch["lab_values"].shape == (B, max_len)
    assert batch["attention_mask"].shape == (B, max_len)
    assert batch["time_to_event"].shape == (B,)
    assert batch["event_occurred"].shape == (B,)
    assert batch["stage_6m"].shape == (B,)
    assert batch["stage_12m"].shape == (B,)
    assert len(batch["patient_ids"]) == B


def test_collate_fn_attention_mask(sample_sequences):
    """attention_mask should be 1 for real tokens, 0 for padding."""
    max_len = 20
    ds = ClinicalSequenceDataset(sample_sequences, max_seq_len=max_len)
    items = [ds[i] for i in range(4)]
    batch = clinical_collate_fn(items)

    mask = batch["attention_mask"]
    # All values should be 0 or 1
    assert mask.min() >= 0
    assert mask.max() <= 1
    # At least some tokens should be real
    assert mask.sum() > 0


def test_temporal_split_non_overlapping(sample_sequences):
    train, val, test = temporal_train_val_test_split(
        sample_sequences, val_ratio=0.15, test_ratio=0.15, seed=42
    )
    train_pids = {s.patient_id for s in train}
    val_pids = {s.patient_id for s in val}
    test_pids = {s.patient_id for s in test}

    # No patient appears in two splits
    assert len(train_pids & val_pids) == 0
    assert len(train_pids & test_pids) == 0
    assert len(val_pids & test_pids) == 0

    # All patients accounted for
    all_pids = {s.patient_id for s in sample_sequences}
    assert train_pids | val_pids | test_pids == all_pids


def test_temporal_split_reproducible(sample_sequences):
    """Same seed produces same splits."""
    train1, val1, test1 = temporal_train_val_test_split(sample_sequences, seed=7)
    train2, val2, test2 = temporal_train_val_test_split(sample_sequences, seed=7)

    def pids(seqs):
        return sorted(s.patient_id for s in seqs)

    assert pids(train1) == pids(train2)
    assert pids(val1) == pids(val2)
    assert pids(test1) == pids(test2)
