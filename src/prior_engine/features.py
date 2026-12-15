"""Observed-token features in torch, column for column the same as
``src.data.schedule_p.extract_features`` (checked by tests/test_prior_engine.py).

Inputs are cumulative loss ratios (amounts already divided by EP_i). Only the 55 upper
cells (i + j <= 11) are read: the lower triangle of the square never reaches the tokens.
"""

from __future__ import annotations

import torch

from src.data.schedule_p import N_FEATURES, N_OBS, UPPER_INDEX

_II = torch.as_tensor(UPPER_INDEX[:, 0], dtype=torch.long)
_JJ = torch.as_tensor(UPPER_INDEX[:, 1], dtype=torch.long)


def tokens_from_cumulative(paid_cum_lr: torch.Tensor, incurred_cum_lr: torch.Tensor) -> torch.Tensor:
    """(B, 10, 10) cumulative paid / case-incurred loss ratios -> (B, 55, 8) float32 tokens."""
    if paid_cum_lr.shape != incurred_cum_lr.shape or paid_cum_lr.shape[-2:] != (10, 10):
        raise ValueError("expected two (B, 10, 10) tensors")
    ii, jj = _II.to(paid_cum_lr.device), _JJ.to(paid_cum_lr.device)
    paid = paid_cum_lr[:, ii, jj].float()  # (B, 55): upper cells only
    inc = incurred_cum_lr[:, ii, jj].float()
    # previous lag of the same AY: for j > 0, (i, j-1) is also an upper cell
    prev = torch.where(jj > 0, jj - 1, jj)
    paid_prev = paid_cum_lr[:, ii, prev].float()
    inc_prev = incurred_cum_lr[:, ii, prev].float()
    first = (jj == 0).view(1, -1)
    paid_inc = torch.where(first, paid, paid - paid_prev)
    inc_inc = torch.where(first, inc, inc - inc_prev)
    i1 = (ii + 1).float().view(1, -1).expand_as(paid)
    j1 = (jj + 1).float().view(1, -1).expand_as(paid)
    cols = (i1 / 10.0, j1 / 10.0, (i1 + j1) / 20.0, paid_inc, paid, inc_inc, inc, inc - paid)
    out = torch.stack(cols, dim=2)
    assert out.shape[1:] == (N_OBS, N_FEATURES)
    return out.to(torch.float32)
