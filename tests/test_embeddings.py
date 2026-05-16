"""Tests for event embeddings, temporal encoding, and fusion modules."""

import pytest
import torch

from src.embeddings.event_embeddings import EventEmbedding
from src.embeddings.fusion import EmbeddingFusion
from src.embeddings.temporal_encoding import (
    LearnedTemporalEncoding,
    SinusoidalTemporalEncoding,
    TemporalEncoding,
)


VOCAB_SIZE = 10
NUM_EVENT_TYPES = 4
D_MODEL = 32
B, L = 4, 20


@pytest.fixture
def event_emb_module():
    return EventEmbedding(
        vocab_size=VOCAB_SIZE,
        num_event_types=NUM_EVENT_TYPES,
        d_model=D_MODEL,
        num_lab_codes=10,
        dropout=0.0,
    )


@pytest.fixture
def dummy_batch():
    return {
        "event_codes": torch.randint(1, VOCAB_SIZE, (B, L)),
        "event_types": torch.randint(0, NUM_EVENT_TYPES, (B, L)),
        "lab_values": torch.randn(B, L),
    }


def test_event_embedding_output_shape(event_emb_module, dummy_batch):
    out = event_emb_module(
        dummy_batch["event_codes"],
        dummy_batch["event_types"],
        dummy_batch["lab_values"],
    )
    assert out.shape == (B, L, D_MODEL)


def test_event_embedding_no_nan(event_emb_module, dummy_batch):
    out = event_emb_module(
        dummy_batch["event_codes"],
        dummy_batch["event_types"],
        dummy_batch["lab_values"],
    )
    assert not torch.isnan(out).any(), "NaN in event embedding output"


def test_sinusoidal_temporal_encoding_shape():
    enc = SinusoidalTemporalEncoding(d_model=D_MODEL, max_time=3650.0)
    times = torch.rand(B, L) * 730.0
    out = enc(times)
    assert out.shape == (B, L, D_MODEL)


def test_sinusoidal_temporal_no_nan():
    enc = SinusoidalTemporalEncoding(d_model=D_MODEL)
    times = torch.rand(B, L) * 730.0
    out = enc(times)
    assert not torch.isnan(out).any()


def test_learned_temporal_encoding_shape():
    enc = LearnedTemporalEncoding(d_model=D_MODEL)
    times = torch.rand(B, L) * 730.0
    out = enc(times)
    assert out.shape == (B, L, D_MODEL)


def test_learned_temporal_no_nan():
    enc = LearnedTemporalEncoding(d_model=D_MODEL)
    times = torch.rand(B, L) * 730.0
    out = enc(times)
    assert not torch.isnan(out).any()


def test_temporal_encoding_none_returns_zeros():
    enc = TemporalEncoding(d_model=D_MODEL, encoding_type="none")
    times = torch.rand(B, L) * 730.0
    out = enc(times)
    assert out.shape == (B, L, D_MODEL)
    assert out.abs().sum() == 0.0


def test_temporal_encoding_sinusoidal_wrapper():
    enc = TemporalEncoding(d_model=D_MODEL, encoding_type="sinusoidal")
    times = torch.rand(B, L) * 730.0
    out = enc(times)
    assert out.shape == (B, L, D_MODEL)


def test_temporal_encoding_learned_wrapper():
    enc = TemporalEncoding(d_model=D_MODEL, encoding_type="learned")
    times = torch.rand(B, L) * 730.0
    out = enc(times)
    assert out.shape == (B, L, D_MODEL)


def test_embedding_fusion_add_mode():
    fusion = EmbeddingFusion(d_model=D_MODEL, fusion_type="add", dropout=0.0)
    evt_emb = torch.randn(B, L, D_MODEL)
    temp_enc = torch.randn(B, L, D_MODEL)
    out = fusion(evt_emb, temp_enc)
    assert out.shape == (B, L, D_MODEL)


def test_embedding_fusion_gate_mode():
    fusion = EmbeddingFusion(d_model=D_MODEL, fusion_type="gate", dropout=0.0)
    evt_emb = torch.randn(B, L, D_MODEL)
    temp_enc = torch.randn(B, L, D_MODEL)
    out = fusion(evt_emb, temp_enc)
    assert out.shape == (B, L, D_MODEL)


def test_embedding_fusion_no_nan():
    for fusion_type in ["add", "gate"]:
        fusion = EmbeddingFusion(d_model=D_MODEL, fusion_type=fusion_type, dropout=0.0)
        evt_emb = torch.randn(B, L, D_MODEL)
        temp_enc = torch.randn(B, L, D_MODEL)
        out = fusion(evt_emb, temp_enc)
        assert not torch.isnan(out).any(), f"NaN in {fusion_type} fusion output"
