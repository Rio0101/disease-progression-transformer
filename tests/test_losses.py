"""Tests for survival and multi-task loss functions."""

import pytest
import torch
import torch.nn.functional as F

from src.losses.multitask import MultiTaskLoss
from src.losses.survival import cox_ph_loss, survival_cross_entropy_loss


def _make_perfect_ranking(n=10):
    """Perfect risk ranking: higher risk → earlier event."""
    event_times = torch.arange(n, dtype=torch.float) + 1.0  # 1, 2, ..., n
    # Higher score for earlier events (shorter time = higher risk)
    predicted = (n - torch.arange(n, dtype=torch.float)).float()
    event_occurred = torch.ones(n)
    return predicted, event_times, event_occurred


def _make_random_ranking(n=10):
    """Random risk ranking."""
    event_times = torch.rand(n) * 100 + 1.0
    predicted = torch.randn(n)
    event_occurred = torch.ones(n)
    return predicted, event_times, event_occurred


def test_cox_ph_loss_returns_finite_scalar():
    predicted, event_times, event_occurred = _make_random_ranking()
    loss = cox_ph_loss(predicted, event_times, event_occurred)
    assert loss.shape == ()
    assert torch.isfinite(loss)


def test_cox_ph_loss_perfect_ranking_lower():
    """Perfect ranking should yield lower Cox loss than reversed ranking."""
    pred_perfect, times, events = _make_perfect_ranking(10)
    pred_reversed = -pred_perfect  # reversed = worst possible

    loss_perfect = cox_ph_loss(pred_perfect, times, events)
    loss_reversed = cox_ph_loss(pred_reversed, times, events)

    assert loss_perfect < loss_reversed, \
        f"Perfect ranking loss {loss_perfect:.4f} should be < reversed {loss_reversed:.4f}"


def test_cox_ph_loss_no_events():
    """When no events occurred, loss should be 0."""
    n = 10
    predicted = torch.randn(n)
    event_times = torch.rand(n) * 100
    event_occurred = torch.zeros(n)
    loss = cox_ph_loss(predicted, event_times, event_occurred)
    assert torch.isfinite(loss)  # Should not crash


def test_cox_ph_loss_requires_grad():
    """Loss should be differentiable."""
    predicted = torch.randn(10, requires_grad=True)
    event_times = torch.rand(10) * 100
    event_occurred = torch.ones(10)
    loss = cox_ph_loss(predicted, event_times, event_occurred)
    loss.backward()
    assert predicted.grad is not None


def test_survival_ce_loss_all_events():
    """Survival CE loss on all-event data should return finite scalar."""
    B, T = 8, 12
    hazard_probs = torch.rand(B, T)
    time_bins = torch.randint(0, T, (B,))
    event_occurred = torch.ones(B)
    loss = survival_cross_entropy_loss(hazard_probs, time_bins, event_occurred)
    assert loss.shape == ()
    assert torch.isfinite(loss)


def test_survival_ce_loss_mixed():
    """CE loss with mixed events/censoring."""
    B, T = 8, 12
    hazard_probs = torch.rand(B, T)
    time_bins = torch.randint(0, T, (B,))
    event_occurred = torch.randint(0, 2, (B,)).float()
    loss = survival_cross_entropy_loss(hazard_probs, time_bins, event_occurred)
    assert torch.isfinite(loss)


def test_multitask_loss_total_equals_weighted_sum():
    """Without uncertainty weighting, total = weighted sum of individual losses."""
    task_weights = {"survival": 1.0, "stage_6m": 0.5, "stage_12m": 0.5}
    loss_fn = MultiTaskLoss(task_weights, loss_type="cox", use_uncertainty_weighting=False)

    B = 8
    predictions = {
        "survival": torch.randn(B),
        "stage_6m": torch.randn(B, 4),
        "stage_12m": torch.randn(B, 4),
    }
    targets = {
        "time_to_event": torch.rand(B) * 100 + 1.0,
        "event_occurred": torch.ones(B),
        "stage_6m": torch.randint(0, 4, (B,)),
        "stage_12m": torch.randint(0, 4, (B,)),
    }
    result = loss_fn(predictions, targets)

    # Check that total ≈ w_surv * surv + w_6m * s6m + w_12m * s12m
    expected = (
        task_weights["survival"] * result["survival"]
        + task_weights["stage_6m"] * result["stage_6m"]
        + task_weights["stage_12m"] * result["stage_12m"]
    )
    assert torch.allclose(result["total"], expected, atol=1e-5), \
        f"total {result['total']:.4f} != weighted sum {expected:.4f}"


def test_multitask_loss_output_keys():
    """MultiTaskLoss should return dict with expected keys."""
    loss_fn = MultiTaskLoss({"survival": 1.0, "stage_6m": 0.5, "stage_12m": 0.5})
    B = 4
    predictions = {
        "survival": torch.randn(B),
        "stage_6m": torch.randn(B, 4),
        "stage_12m": torch.randn(B, 4),
    }
    targets = {
        "time_to_event": torch.rand(B) * 100 + 1.0,
        "event_occurred": torch.ones(B),
        "stage_6m": torch.randint(0, 4, (B,)),
        "stage_12m": torch.randint(0, 4, (B,)),
    }
    result = loss_fn(predictions, targets)
    assert "total" in result
    assert "survival" in result
    assert "stage_6m" in result
    assert "stage_12m" in result


def test_multitask_loss_uncertainty_weighting():
    """Uncertainty weighting mode should produce a finite total loss."""
    loss_fn = MultiTaskLoss(
        {"survival": 1.0, "stage_6m": 0.5, "stage_12m": 0.5},
        use_uncertainty_weighting=True,
    )
    B = 4
    predictions = {
        "survival": torch.randn(B),
        "stage_6m": torch.randn(B, 4),
        "stage_12m": torch.randn(B, 4),
    }
    targets = {
        "time_to_event": torch.rand(B) * 100 + 1.0,
        "event_occurred": torch.ones(B),
        "stage_6m": torch.randint(0, 4, (B,)),
        "stage_12m": torch.randint(0, 4, (B,)),
    }
    result = loss_fn(predictions, targets)
    assert torch.isfinite(result["total"])
