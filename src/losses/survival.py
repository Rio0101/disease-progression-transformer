"""
Survival analysis loss functions: Cox PH, discretized survival, and DeepHit.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def cox_ph_loss(
    log_hazard: Tensor,
    time_to_event: Tensor,
    event_occurred: Tensor,
) -> Tensor:
    """
    Breslow approximation of the Cox partial likelihood loss.

    For each patient i with event_occurred[i] = 1, the partial likelihood
    contribution is:
        log P_i = log_hazard[i] - logsumexp(log_hazard[j] for j in R(t_i))
    where R(t_i) = {j : time_to_event[j] >= time_to_event[i]} is the risk set.

    Args:
        log_hazard:     (B,) predicted log-hazard scores (higher = more risk)
        time_to_event:  (B,) observed/censored times
        event_occurred: (B,) binary event indicators (1 = event, 0 = censored)

    Returns:
        Scalar tensor: negative mean partial log-likelihood (for events only).
    """
    # Sort descending by time so risk sets are easy to compute
    sort_idx = torch.argsort(time_to_event, descending=True)
    log_h = log_hazard[sort_idx]          # (B,)
    events = event_occurred[sort_idx]     # (B,)

    # Cumulative log-sum-exp from index 0 to i (inclusive)
    # At each position i, log_sum_exp = logsumexp(log_h[0:i+1])
    # This covers the risk set because we sorted descending
    log_cumsum_exp = torch.logcumsumexp(log_h, dim=0)  # (B,)

    # Partial log-likelihood for each event patient
    log_pl_per_event = log_h - log_cumsum_exp  # (B,)

    # Only count patients where event occurred
    n_events = events.sum()
    if n_events == 0:
        return torch.tensor(0.0, device=log_hazard.device, requires_grad=True)

    loss = -(log_pl_per_event * events).sum() / n_events
    return loss


def survival_cross_entropy_loss(
    hazard_probs: Tensor,
    time_bins: Tensor,
    event_occurred: Tensor,
) -> Tensor:
    """
    Discretized survival cross-entropy loss.

    For each patient, the survival curve is modeled as:
        S(t) = prod_{k <= t} (1 - h_k)
    where h_k = hazard_probs[:, k] are the per-bin hazard probabilities.

    Loss = -mean [ event * log(h_t) + sum_{k<t} log(1 - h_k) ]

    Args:
        hazard_probs:   (B, T) per-time-bin hazard probabilities (after sigmoid)
        time_bins:      (B,)   integer bin index of observed event/censoring
        event_occurred: (B,)   binary event indicators

    Returns:
        Scalar tensor: mean negative log-likelihood.
    """
    B, T = hazard_probs.shape
    eps = 1e-7

    # Clamp for numerical stability
    h = hazard_probs.clamp(eps, 1.0 - eps)

    # Build a mask: 1 for bins < time_bin (survived), 0 otherwise
    bin_range = torch.arange(T, device=time_bins.device).unsqueeze(0)  # (1, T)
    time_bins_exp = time_bins.unsqueeze(1)                               # (B, 1)

    # Mask for survival contribution: all bins before the event/censor
    before_event = (bin_range < time_bins_exp).float()  # (B, T)

    # Log-probability of surviving each bin before event
    log_surv = (torch.log(1.0 - h) * before_event).sum(dim=1)  # (B,)

    # Log-probability of the event at the event bin (for uncensored)
    event_bin_idx = time_bins.clamp(0, T - 1).long()
    log_hazard_at_event = torch.log(h[torch.arange(B), event_bin_idx])  # (B,)

    loss = -(event_occurred * log_hazard_at_event + log_surv).mean()
    return loss


def deephit_loss(
    hazard_probs: Tensor,
    time_bins: Tensor,
    event_occurred: Tensor,
    alpha: float = 0.5,
    sigma: float = 0.1,
) -> Tensor:
    """
    DeepHit combined loss: log-likelihood + ranking loss.

    Reference: Lee et al. "DeepHit: A Deep Learning Approach to Survival
    Analysis with Competing Risks" (AAAI 2018).

    Args:
        hazard_probs:   (B, T) per-time-bin hazard probabilities (after sigmoid)
        time_bins:      (B,)   integer bin index of observed event/censoring
        event_occurred: (B,)   binary event indicators
        alpha:          Weight on ranking loss (0 = only NLL, 1 = only ranking)
        sigma:          Kernel width for ranking loss

    Returns:
        Scalar tensor: alpha * ranking_loss + (1 - alpha) * nll_loss
    """
    nll = survival_cross_entropy_loss(hazard_probs, time_bins, event_occurred)

    # Ranking loss: for pairs (i, j) where t_i < t_j and event_occurred[i],
    # we want P(T_j > t_i) > P(T_i > t_i)
    B, T = hazard_probs.shape
    eps = 1e-7

    h = hazard_probs.clamp(eps, 1.0 - eps)

    # Cumulative incidence function (CIF) = 1 - survival
    # survival[b, t] = prod_{k<=t} (1 - h[b, k])
    log_surv = torch.log(1.0 - h).cumsum(dim=1)  # (B, T)
    cif = 1.0 - torch.exp(log_surv)              # (B, T)

    # For each patient, get CIF at their event time
    event_bin_idx = time_bins.clamp(0, T - 1).long()
    cif_at_event = cif[torch.arange(B), event_bin_idx]  # (B,)

    # Pairwise ranking loss (vectorized)
    # For patients (i, j) where t_i < t_j and event_occurred[i]:
    #   ranking_loss += exp(-(cif_i - cif_j) / sigma)
    ti = time_bins.float().unsqueeze(1)   # (B, 1)
    tj = time_bins.float().unsqueeze(0)   # (1, B)
    ei = event_occurred.unsqueeze(1)      # (B, 1)

    # Valid pairs: i has earlier time and had event
    valid_pairs = ((ti < tj) & (ei > 0.5)).float()  # (B, B)

    ci = cif_at_event.unsqueeze(1)  # (B, 1)
    cj = cif_at_event.unsqueeze(0)  # (1, B)
    ranking_contrib = torch.exp(-(ci - cj) / sigma) * valid_pairs  # (B, B)

    n_valid = valid_pairs.sum()
    if n_valid == 0:
        ranking_loss = torch.tensor(0.0, device=hazard_probs.device)
    else:
        ranking_loss = ranking_contrib.sum() / n_valid

    return alpha * ranking_loss + (1.0 - alpha) * nll
