"""Tests for ClinicalTransformer forward pass, attention, and gradients."""

import pytest
import torch

from src.models.transformer import ClinicalTransformer, ModelOutput


def test_transformer_forward_shapes(small_transformer, sample_batch):
    small_transformer.eval()
    with torch.no_grad():
        output = small_transformer(sample_batch)

    B = sample_batch["event_codes"].shape[0]
    num_classes = small_transformer.config["num_stage_classes"]

    assert output.survival_logits.shape == (B,), \
        f"Expected ({B},), got {output.survival_logits.shape}"
    assert output.stage_6m_logits.shape == (B, num_classes), \
        f"Expected ({B}, {num_classes}), got {output.stage_6m_logits.shape}"
    assert output.stage_12m_logits.shape == (B, num_classes), \
        f"Expected ({B}, {num_classes}), got {output.stage_12m_logits.shape}"


def test_transformer_no_nan(small_transformer, sample_batch):
    small_transformer.eval()
    with torch.no_grad():
        output = small_transformer(sample_batch)

    assert not torch.isnan(output.survival_logits).any()
    assert not torch.isnan(output.stage_6m_logits).any()
    assert not torch.isnan(output.stage_12m_logits).any()


def test_transformer_output_attentions(small_transformer, sample_batch):
    small_transformer.eval()
    with torch.no_grad():
        output = small_transformer(sample_batch, output_attentions=True)

    assert output.attentions is not None
    n_layers = small_transformer.config["n_layers"]
    assert len(output.attentions) == n_layers

    B = sample_batch["event_codes"].shape[0]
    n_heads = small_transformer.config["n_heads"]
    L = sample_batch["event_codes"].shape[1] + 1  # +1 for CLS

    for i, attn in enumerate(output.attentions):
        assert attn.shape == (B, n_heads, L, L), \
            f"Layer {i} attention shape {attn.shape} != ({B}, {n_heads}, {L}, {L})"


def test_transformer_gradient_flow(small_transformer, sample_batch):
    """Check that gradients flow through all parameters."""
    small_transformer.train()
    output = small_transformer(sample_batch)

    # Compute a scalar loss that touches all three heads
    loss = (output.survival_logits.mean()
            + output.stage_6m_logits.mean()
            + output.stage_12m_logits.mean())
    loss.backward()

    # All parameters that require grad should have a gradient
    for name, param in small_transformer.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for parameter: {name}"


def test_transformer_cls_vs_mean_pooling_differ(small_config, sample_batch):
    """CLS and mean pooling should produce different results."""
    config_cls = dict(small_config, pooling_type="cls")
    config_mean = dict(small_config, pooling_type="mean")

    torch.manual_seed(42)
    model_cls = ClinicalTransformer(config_cls)
    # Copy weights to ensure same initialization
    torch.manual_seed(42)
    model_mean = ClinicalTransformer(config_mean)

    model_cls.eval()
    model_mean.eval()

    with torch.no_grad():
        out_cls = model_cls(sample_batch)
        out_mean = model_mean(sample_batch)

    # Outputs should differ (different pooling strategies)
    assert not torch.allclose(out_cls.survival_logits, out_mean.survival_logits, atol=1e-3), \
        "CLS and mean pooling produced identical outputs"


def test_transformer_is_deterministic(small_transformer, sample_batch):
    """Same input should produce same output in eval mode."""
    small_transformer.eval()
    with torch.no_grad():
        out1 = small_transformer(sample_batch)
        out2 = small_transformer(sample_batch)

    assert torch.allclose(out1.survival_logits, out2.survival_logits)
    assert torch.allclose(out1.stage_6m_logits, out2.stage_6m_logits)
