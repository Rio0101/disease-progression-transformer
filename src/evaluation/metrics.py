"""
Evaluation metrics: C-index, time-dependent AUROC, Brier score, and combined reporting.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score


def concordance_index(
    event_times: np.ndarray,
    predicted_scores: np.ndarray,
    event_occurred: np.ndarray,
) -> float:
    """
    Compute Harrell's C-index (concordance index) for survival prediction.

    Interpretation: probability that of two patients where one had an earlier
    event, the one with the earlier event has a higher predicted risk score.

    Higher predicted_scores = higher predicted risk (more likely to have event sooner).

    Uses efficient vectorized broadcasting O(n^2) — suitable for datasets < ~10k patients.
    For larger datasets, use lifelines.statistics.concordance_index.

    Args:
        event_times:      (N,) observed/censored times
        predicted_scores: (N,) predicted risk scores (higher = more risk)
        event_occurred:   (N,) binary event indicators

    Returns:
        C-index in [0, 1]; 0.5 is random, 1.0 is perfect.
    """
    n = len(event_times)
    # Expand to matrices for pairwise comparison
    t_i = event_times[:, np.newaxis]    # (N, 1)
    t_j = event_times[np.newaxis, :]   # (1, N)
    s_i = predicted_scores[:, np.newaxis]   # (N, 1)
    s_j = predicted_scores[np.newaxis, :]   # (1, N)
    e_i = event_occurred[:, np.newaxis]     # (N, 1)

    # Valid pairs: patient i had event AND t_i < t_j (i is the "case")
    valid = (e_i == 1) & (t_i < t_j)  # (N, N)

    # Concordant: i has higher risk than j when i had earlier event
    concordant = valid & (s_i > s_j)   # (N, N)
    # Tied risk scores count as 0.5 concordant
    tied = valid & (s_i == s_j)        # (N, N)

    n_valid = valid.sum()
    if n_valid == 0:
        return 0.5

    c_index = (concordant.sum() + 0.5 * tied.sum()) / n_valid
    return float(c_index)


def time_dependent_auroc(
    event_times: np.ndarray,
    predicted_scores: np.ndarray,
    event_occurred: np.ndarray,
    eval_times: List[float],
) -> Dict[str, float]:
    """
    Compute incident/dynamic time-dependent AUROC at specified evaluation times.

    At each time t:
      Cases (positives):  patients who had an event in (0, t]
      Controls (negatives): patients who were event-free past t

    Args:
        event_times:      (N,) observed times
        predicted_scores: (N,) predicted risk scores
        event_occurred:   (N,) binary event indicators
        eval_times:       List of time points at which to evaluate AUROC

    Returns:
        Dict mapping eval_time → AUROC value.
    """
    results = {}
    for t in eval_times:
        # Cases: had event by time t
        case_mask = (event_occurred == 1) & (event_times <= t)
        # Controls: still event-free at time t
        control_mask = event_times > t

        cases_idx = np.where(case_mask)[0]
        controls_idx = np.where(control_mask)[0]

        n_cases = len(cases_idx)
        n_controls = len(controls_idx)

        if n_cases == 0 or n_controls == 0:
            results[float(t)] = float("nan")
            continue

        # Build binary labels and scores
        y_true = np.concatenate([np.ones(n_cases), np.zeros(n_controls)])
        y_score = np.concatenate([
            predicted_scores[cases_idx],
            predicted_scores[controls_idx],
        ])

        try:
            auroc = roc_auc_score(y_true, y_score)
        except Exception:
            auroc = float("nan")

        results[float(t)] = float(auroc)

    return results


def _kaplan_meier_estimator(event_times: np.ndarray, event_occurred: np.ndarray):
    """
    Simple Kaplan-Meier estimator for IPCW censoring weight estimation.
    Returns (times, survival_probs).
    """
    sort_idx = np.argsort(event_times)
    times = event_times[sort_idx]
    events = event_occurred[sort_idx]

    n = len(times)
    unique_times = np.unique(times)
    survival = 1.0
    km_times = [0.0]
    km_surv = [1.0]

    for t in unique_times:
        mask = times == t
        n_at_risk = np.sum(times >= t)
        n_events = np.sum(events[mask])
        if n_at_risk > 0:
            survival *= (1.0 - n_events / n_at_risk)
        km_times.append(float(t))
        km_surv.append(float(survival))

    return np.array(km_times), np.array(km_surv)


def integrated_brier_score(
    event_times: np.ndarray,
    predicted_survival: np.ndarray,
    event_occurred: np.ndarray,
    time_grid: np.ndarray,
) -> float:
    """
    Compute the IPCW-weighted integrated Brier score over a time grid.

    The Brier score at time t measures the mean squared error of survival
    probability predictions, weighted by inverse probability of censoring (IPCW).

    Args:
        event_times:        (N,) observed times
        predicted_survival: (N, T) predicted survival probabilities at each time in time_grid
        event_occurred:     (N,) binary event indicators
        time_grid:          (T,) time points (must match predicted_survival columns)

    Returns:
        IBS scalar (lower is better; perfect model = 0.0).
    """
    N = len(event_times)
    T = len(time_grid)

    if predicted_survival.ndim == 1:
        # Single time point
        predicted_survival = predicted_survival[:, np.newaxis]

    # Fit KM on censored patients (flip event for censoring estimator)
    km_times, km_surv = _kaplan_meier_estimator(event_times, 1 - event_occurred)

    def km_survival_at(t: float) -> float:
        """KM survival estimate of censoring distribution at time t."""
        idx = np.searchsorted(km_times, t, side="right") - 1
        idx = max(0, min(idx, len(km_surv) - 1))
        s = km_surv[idx]
        return max(s, 1e-6)

    brier_scores = np.zeros(T)
    for j, t in enumerate(time_grid):
        G_t = km_survival_at(t)
        bs = 0.0
        count = 0
        for i in range(N):
            S_it = predicted_survival[i, j] if j < predicted_survival.shape[1] else 0.0
            ti = event_times[i]
            ei = event_occurred[i]
            G_ti = km_survival_at(ti)

            if ti <= t and ei == 1:
                # Event occurred before or at t: true label = 0 (not survived)
                w = 1.0 / G_ti
                bs += w * (0.0 - S_it) ** 2
            elif ti > t:
                # Still at risk at t: true label = 1 (survived)
                w = 1.0 / G_t
                bs += w * (1.0 - S_it) ** 2
            # Censored before t: excluded (IPCW handles this)
            count += 1

        brier_scores[j] = bs / max(count, 1)

    # Integrate over time_grid using trapezoidal rule
    if T < 2:
        return float(brier_scores[0]) if T == 1 else 0.0

    ibs = float(np.trapz(brier_scores, time_grid) / (time_grid[-1] - time_grid[0]))
    return ibs


def compute_all_metrics(
    predictions: Dict[str, np.ndarray],
    targets: Dict[str, np.ndarray],
    eval_times: Optional[List[float]] = None,
) -> Dict[str, float]:
    """
    Compute all evaluation metrics and return a flat dict for MLflow logging.

    Args:
        predictions: dict with keys "survival" (N,), "stage_6m" (N, C), "stage_12m" (N, C)
        targets:     dict with keys "time_to_event" (N,), "event_occurred" (N,),
                     "stage_6m" (N,), "stage_12m" (N,)
        eval_times:  Time points for AUROC; default [90, 180, 365, 730]

    Returns:
        Flat dict of metric_name → float value.
    """
    if eval_times is None:
        eval_times = [90.0, 180.0, 365.0, 730.0]

    surv_scores = predictions["survival"]          # (N,)
    event_times = targets["time_to_event"]         # (N,)
    event_occurred = targets["event_occurred"]     # (N,)

    metrics = {}

    # C-index
    try:
        metrics["c_index"] = concordance_index(event_times, surv_scores, event_occurred)
    except Exception as e:
        metrics["c_index"] = 0.5

    # Time-dependent AUROC
    try:
        auroc_dict = time_dependent_auroc(event_times, surv_scores, event_occurred, eval_times)
        for t, auc in auroc_dict.items():
            if not np.isnan(auc):
                metrics[f"auroc_{int(t)}d"] = auc
    except Exception:
        pass

    # Disease stage accuracy at 6m and 12m
    if "stage_6m" in predictions and "stage_6m" in targets:
        try:
            stage6_pred = np.argmax(predictions["stage_6m"], axis=1)
            metrics["stage_6m_acc"] = float(accuracy_score(targets["stage_6m"], stage6_pred))
        except Exception:
            pass

    if "stage_12m" in predictions and "stage_12m" in targets:
        try:
            stage12_pred = np.argmax(predictions["stage_12m"], axis=1)
            metrics["stage_12m_acc"] = float(accuracy_score(targets["stage_12m"], stage12_pred))
        except Exception:
            pass

    return metrics
