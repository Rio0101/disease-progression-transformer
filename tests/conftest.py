"""
Shared pytest fixtures for disease-progression-transformer tests.
"""

import pytest
import torch

from src.data.preprocessing import LabNormalizer, Vocabulary
from src.data.schema import ALL_CODES
from src.utils.helpers import PatientSequence, set_seed

set_seed(42)

SMALL_CONFIG = {
    "model_type": "transformer",
    "vocab_size": 10,
    "num_event_types": 4,
    "d_model": 32,
    "n_heads": 2,
    "n_layers": 2,
    "dim_feedforward": 64,
    "dropout": 0.0,
    "max_seq_len": 20,
    "temporal_encoding_type": "sinusoidal",
    "pooling_type": "cls",
    "num_stage_classes": 4,
    "num_lab_codes": 10,
    "survival_head_type": "cox",
}

LSTM_CONFIG = {
    **SMALL_CONFIG,
    "model_type": "lstm",
    "hidden_size": 32,
    "num_layers": 1,
    "bidirectional": True,
}


@pytest.fixture
def small_config():
    return SMALL_CONFIG


@pytest.fixture
def lstm_config():
    return LSTM_CONFIG


@pytest.fixture
def vocab():
    v = Vocabulary()
    v.build_from_codes(ALL_CODES)
    return v


@pytest.fixture
def lab_normalizer():
    import pandas as pd
    import numpy as np
    from src.data.schema import LAB_CODES

    # Create a minimal events DataFrame to fit the normalizer
    records = []
    for code in LAB_CODES:
        for val in [1.0, 2.0, 3.0, 4.0, 5.0]:
            records.append({"event_type": "lab", "event_code": code, "event_value": val})
    events_df = pd.DataFrame(records)

    norm = LabNormalizer()
    norm.fit(events_df)
    return norm


@pytest.fixture
def sample_sequences():
    seqs = []
    for i in range(20):
        L = 10
        seqs.append(
            PatientSequence(
                patient_id=f"P{i:04d}",
                event_codes=[(j % 7) + 1 for j in range(L)],  # codes 1-7, within vocab_size=10
                event_types=[j % 4 for j in range(L)],
                event_times=[float(d * 15) for d in range(L)],
                lab_values=[0.0] * L,
                seq_len=L,
                time_to_event=float(200 + i * 10),
                event_occurred=bool(i % 2),
                stage_6m=i % 4,
                stage_12m=(i + 1) % 4,
            )
        )
    return seqs


@pytest.fixture
def sample_batch():
    B, L = 4, 20
    return {
        "event_codes": torch.randint(1, 9, (B, L)),
        "event_types": torch.randint(0, 4, (B, L)),
        "event_times": torch.rand(B, L) * 730,
        "lab_values": torch.randn(B, L),
        "attention_mask": torch.ones(B, L, dtype=torch.long),
        "time_to_event": torch.rand(B) * 730,
        "event_occurred": torch.randint(0, 2, (B,)).float(),
        "stage_6m": torch.randint(0, 4, (B,)),
        "stage_12m": torch.randint(0, 4, (B,)),
    }


@pytest.fixture
def sample_batch_variable_mask():
    """Batch with variable-length sequences (some padding)."""
    B, L = 4, 20
    masks = []
    for i in range(B):
        real_len = 10 + i * 2  # lengths: 10, 12, 14, 16
        mask = torch.zeros(L, dtype=torch.long)
        mask[:real_len] = 1
        masks.append(mask)
    return {
        "event_codes": torch.randint(1, 9, (B, L)),
        "event_types": torch.randint(0, 4, (B, L)),
        "event_times": torch.rand(B, L) * 730,
        "lab_values": torch.randn(B, L),
        "attention_mask": torch.stack(masks),
        "time_to_event": torch.rand(B) * 730,
        "event_occurred": torch.randint(0, 2, (B,)).float(),
        "stage_6m": torch.randint(0, 4, (B,)),
        "stage_12m": torch.randint(0, 4, (B,)),
    }


@pytest.fixture
def small_transformer(small_config):
    from src.models.transformer import ClinicalTransformer
    return ClinicalTransformer(small_config)


@pytest.fixture
def small_lstm(lstm_config):
    from src.models.lstm_baseline import ClinicalLSTM
    return ClinicalLSTM(lstm_config)
