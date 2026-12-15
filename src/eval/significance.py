"""Paired tests for per-triangle losses (docs/preregistration.md R9)."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray) -> tuple[float, float]:
    """Cross-sectional DM test of equal mean loss: d = a - b, statistic mean(d) / (sd(d) / sqrt(N)), two-sided normal p."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    n = d.size
    sd = d.std(ddof=1) if n > 1 else 0.0
    if n < 2 or sd == 0:
        return float("nan"), float("nan")
    z = d.mean() / (sd / math.sqrt(n))
    return float(z), float(2 * stats.norm.sf(abs(z)))


def wilcoxon_p(loss_a: np.ndarray, loss_b: np.ndarray) -> float:
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    if d.size == 0 or np.all(d == 0):
        return float("nan")
    return float(stats.wilcoxon(d, alternative="two-sided").pvalue)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m = idx.size
    running = 0.0
    for r, k in enumerate(idx):
        running = max(running, min(1.0, (m - r) * p[k]))
        out[k] = running
    return out
