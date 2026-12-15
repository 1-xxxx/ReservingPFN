"""Rule R8: one-parameter widening of a predictive distribution about its median.

Q_s(u) = m + s (Q(u) - m)   <=>   F_s(y) = F(m + (y - m) / s),   CRPS_s(y) = s * CRPS(F, m + (y - m) / s).
ScaledBar has the methods of BarDistribution that the evaluation uses, so it can stand in for it.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

S_GRID = np.round(np.arange(0.50, 5.0001, 0.01), 2)


class ScaledBar:
    def __init__(self, bar, s: float):
        if not s > 0:
            raise ValueError("s must be positive")
        self.bar, self.s = bar, float(s)

    def _m(self, logits: Tensor) -> Tensor:
        return self.bar.quantile(logits, 0.5)

    def _back(self, logits: Tensor, y: Tensor) -> Tensor:
        m = self._m(logits)
        return m + (y - m) / self.s

    def quantile(self, logits: Tensor, q) -> Tensor:
        m = self._m(logits)
        return m + self.s * (self.bar.quantile(logits, q) - m)

    def cdf(self, logits: Tensor, y: Tensor) -> Tensor:
        return self.bar.cdf(logits, self._back(logits, y))

    def mean(self, logits: Tensor) -> Tensor:
        m = self._m(logits)
        return m + self.s * (self.bar.mean(logits) - m)

    def crps(self, logits: Tensor, y: Tensor) -> Tensor:
        return self.s * self.bar.crps(logits, self._back(logits, y))

    def pinball(self, logits: Tensor, y: Tensor, q: float) -> Tensor:
        d = y - self.quantile(logits, q)
        return torch.maximum(q * d, (q - 1) * d)


def fit_scale(bar, logits: Tensor, y_total: np.ndarray, grid: np.ndarray = S_GRID) -> tuple[float, np.ndarray]:
    """R8: s on the grid minimising mean CRPS of r_total (last query); ties go to the smallest s."""
    yt = torch.as_tensor(y_total, dtype=torch.float32).view(-1, 1).expand(-1, logits.shape[1]).contiguous()
    scores = np.array([float(ScaledBar(bar, s).crps(logits, yt)[:, -1].mean()) for s in grid])
    return float(grid[int(np.argmin(scores))]), scores
