"""Tests for evaluation metrics: C-index, AUROC, ECE, and calibration."""

import numpy as np
import pytest

from src.evaluation.calibration import CalibrationAnalyzer
from src.evaluation.metrics import concordance_index, time_dependent_auroc, compute_all_metrics


def test_cindex_perfect_ranking():
    """C-index should be 1.0 for a perfect risk ranking."""
    n = 20
    event_times = np.arange(1, n + 1, dtype=float)  # 1, 2, ..., n
    # Perfect: higher risk score for earlier event time
    predicted = (n - np.arange(n, dtype=float))      # n, n-1, ..., 1
    event_occurred = np.ones(n)

    c = concordance_index(event_times, predicted, event_occurred)
    assert abs(c - 1.0) < 1e-6, f"Expected C-index=1.0, got {c}"


def test_cindex_worst_ranking():
    """C-index should be near 0.0 for completely reversed ranking."""
    n = 20
    event_times = np.arange(1, n + 1, dtype=float)
    # Reversed: lower risk score for earlier event time (worst possible)
    predicted = np.arange(n, dtype=float)  # 0, 1, ..., n-1
    event_occurred = np.ones(n)

    c = concordance_index(event_times, predicted, event_occurred)
    assert c < 0.1, f"Expected C-index≈0.0 for reversed ranking, got {c}"


def test_cindex_random_is_near_half():
    """Random ranking should give C-index ≈ 0.5."""
    rng = np.random.default_rng(42)
    n = 200
    event_times = rng.exponential(scale=100, size=n)
    predicted = rng.normal(size=n)
    event_occurred = np.ones(n)

    c = concordance_index(event_times, predicted, event_occurred)
    assert 0.4 < c < 0.6, f"Expected C-index≈0.5 for random, got {c}"


def test_cindex_no_events():
    """C-index with no events should return 0.5 (undefined, default)."""
    n = 10
    event_times = np.arange(1, n + 1, dtype=float)
    predicted = np.random.randn(n)
    event_occurred = np.zeros(n)  # No events

    c = concordance_index(event_times, predicted, event_occurred)
    assert c == 0.5


def test_time_dependent_auroc_returns_dict():
    rng = np.random.default_rng(0)
    n = 100
    event_times = rng.exponential(scale=200, size=n)
    predicted = rng.normal(size=n)
    event_occurred = (rng.random(n) < 0.4).astype(float)
    eval_times = [90.0, 180.0, 365.0]

    auroc = time_dependent_auroc(event_times, predicted, event_occurred, eval_times)
    assert isinstance(auroc, dict)
    assert set(auroc.keys()) == {90.0, 180.0, 365.0}


def test_time_dependent_auroc_values_in_range():
    rng = np.random.default_rng(0)
    n = 200
    event_times = rng.exponential(scale=200, size=n)
    predicted = rng.normal(size=n)
    event_occurred = (rng.random(n) < 0.4).astype(float)
    eval_times = [180.0, 365.0]

    auroc = time_dependent_auroc(event_times, predicted, event_occurred, eval_times)
    for t, auc in auroc.items():
        if not np.isnan(auc):
            assert 0.0 <= auc <= 1.0, f"AUROC at t={t} out of range: {auc}"


def test_ece_perfect_calibration():
    """ECE should be ≈ 0 for perfectly calibrated predictions."""
    n = 1000
    # Perfect calibration: y_prob = actual probability
    y_prob = np.linspace(0.05, 0.95, n)
    rng = np.random.default_rng(0)
    y_true = rng.binomial(1, y_prob).astype(float)

    cal = CalibrationAnalyzer()
    ece = cal.compute_ece(y_true, y_prob, n_bins=10)
    # Allow some statistical noise
    assert ece < 0.05, f"ECE for perfectly calibrated model should be < 0.05, got {ece:.4f}"


def test_ece_worst_calibration():
    """High ECE for fully miscalibrated predictions."""
    n = 500
    y_true = np.ones(n)             # All events
    y_prob = np.zeros(n) + 0.05     # All predictions near 0

    cal = CalibrationAnalyzer()
    ece = cal.compute_ece(y_true, y_prob, n_bins=10)
    assert ece > 0.5, f"ECE for worst calibration should be > 0.5, got {ece:.4f}"


def test_reliability_diagram_data_columns():
    n = 200
    y_true = np.random.randint(0, 2, n).astype(float)
    y_prob = np.random.uniform(0, 1, n)

    cal = CalibrationAnalyzer()
    df = cal.reliability_diagram_data(y_true, y_prob, n_bins=10)

    required_cols = {"bin_center", "mean_predicted", "fraction_positive", "count"}
    assert required_cols.issubset(set(df.columns))
    assert len(df) == 10  # One row per bin


def test_compute_all_metrics_returns_dict():
    """compute_all_metrics should return a non-empty flat dict."""
    rng = np.random.default_rng(42)
    n = 100
    predictions = {
        "survival": rng.normal(size=n),
        "stage_6m": rng.normal(size=(n, 4)),
        "stage_12m": rng.normal(size=(n, 4)),
    }
    targets = {
        "time_to_event": rng.exponential(scale=200, size=n),
        "event_occurred": (rng.random(n) < 0.4).astype(float),
        "stage_6m": rng.integers(0, 4, size=n),
        "stage_12m": rng.integers(0, 4, size=n),
    }

    metrics = compute_all_metrics(predictions, targets)
    assert isinstance(metrics, dict)
    assert len(metrics) > 0
    assert "c_index" in metrics
    for v in metrics.values():
        assert isinstance(v, float), f"All metric values should be float, got {type(v)}"
