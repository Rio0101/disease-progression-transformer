"""Tests for ClinicalLSTM forward pass, variable-length sequences, and gradients."""

import pytest
import torch

from src.models.lstm_baseline import ClinicalLSTM


def test_lstm_forward_shapes(small_lstm, sample_batch):
    small_lstm.eval()
    with torch.no_grad():
        output = small_lstm(sample_batch)

    B = sample_batch["event_codes"].shape[0]
    num_classes = small_lstm.config["num_stage_classes"]

    assert output.survival_logits.shape == (B,)
    assert output.stage_6m_logits.shape == (B, num_classes)
    assert output.stage_12m_logits.shape == (B, num_classes)


def test_lstm_no_nan(small_lstm, sample_batch):
    small_lstm.eval()
    with torch.no_grad():
        output = small_lstm(sample_batch)

    assert not torch.isnan(output.survival_logits).any()
    assert not torch.isnan(output.stage_6m_logits).any()
    assert not torch.isnan(output.stage_12m_logits).any()


def test_lstm_attentions_none(small_lstm, sample_batch):
    """LSTM should always return attentions=None."""
    small_lstm.eval()
    with torch.no_grad():
        output = small_lstm(sample_batch)
    assert output.attentions is None


def test_lstm_variable_length_sequences(small_lstm, sample_batch_variable_mask):
    """LSTM should handle batches with different sequence lengths correctly."""
    small_lstm.eval()
    with torch.no_grad():
        output = small_lstm(sample_batch_variable_mask)

    B = sample_batch_variable_mask["event_codes"].shape[0]
    assert output.survival_logits.shape == (B,)
    assert not torch.isnan(output.survival_logits).any()


def test_lstm_gradient_flow(small_lstm, sample_batch):
    """Gradients should flow to all trainable parameters."""
    small_lstm.train()
    output = small_lstm(sample_batch)
    loss = (output.survival_logits.mean()
            + output.stage_6m_logits.mean()
            + output.stage_12m_logits.mean())
    loss.backward()

    for name, param in small_lstm.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for: {name}"


def test_lstm_is_deterministic(small_lstm, sample_batch):
    """Same input should produce same output in eval mode."""
    small_lstm.eval()
    with torch.no_grad():
        out1 = small_lstm(sample_batch)
        out2 = small_lstm(sample_batch)

    assert torch.allclose(out1.survival_logits, out2.survival_logits)
    assert torch.allclose(out1.stage_6m_logits, out2.stage_6m_logits)
