"""Conjugate Poisson-Gamma triangle prior with a closed-form posterior predictive (Phase 4, reviewer item P1).

Used only to check that the amortised network reproduces a known Bayesian posterior; it is not the ReservingPFN
prior. Fixed and known: incremental development pattern gamma_j (sums to 1), dispersion phi (USD thousands),
Gamma(alpha, rate beta) prior on each accident year's ultimate loss ratio L_i, mean premium EP_MEAN.

    EP_i = EP_MEAN * w_i / mean(w),  w_i ~ lognormal(0, ep_sd)      (so EP_i is known from the relative premiums)
    N_ij | L_i ~ Poisson(EP_i L_i gamma_j / phi),  X_ij = phi N_ij  (incremental paid), independent
    L_i | observed ~ Gamma(alpha + n_i, beta + EP_i B_i / phi),  n_i = sum_obs N_ij,  B_i = sum_obs gamma_j
    M_i | observed ~ NegBin(r = alpha + n_i, p = b_i / (b_i + c_i)),  b_i = beta + EP_i B_i / phi,
                     c_i = EP_i (1 - B_i) / phi
    R_i = phi M_i,  r_i = R_i / EP_i,  r_total = sum_i R_i / sum_i EP_i

Accident years are independent given the fixed hyperparameters, so the total is a convolution. Incurred equals paid.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch
from scipy import stats

from src.prior_engine.features import tokens_from_cumulative
from src.prior_engine.generator import PriorBatch

N = 10


@dataclasses.dataclass(frozen=True)
class ConjugateConfig:
    alpha: float = 8.0
    mean_lr: float = 0.7
    phi: float = 5.0
    ep_mean: float = 1000.0
    ep_sd: float = 0.3
    weibull_scale: float = 2.5
    weibull_shape: float = 1.2

    @classmethod
    def from_dict(cls, d: dict) -> "ConjugateConfig":
        return cls(**d)

    @property
    def beta(self) -> float:
        return self.alpha / self.mean_lr

    @property
    def pattern(self) -> np.ndarray:
        j = np.arange(1, N + 1)
        f = 1.0 - np.exp(-(j / self.weibull_scale) ** self.weibull_shape)
        f = f / f[-1]
        return np.diff(np.concatenate([[0.0], f]))


def observed_share(cfg: ConjugateConfig) -> np.ndarray:
    """B_i for i = 0..9: share of the pattern observed by the valuation date (row i has lags 0..9-i)."""
    c = np.cumsum(cfg.pattern)
    return np.array([c[N - 1 - i] for i in range(N)])


def generate_conjugate(cfg: ConjugateConfig, b: int, gen: torch.Generator) -> PriorBatch:
    seed = int(torch.randint(0, 2**31 - 1, (1,), generator=gen))
    rng = np.random.default_rng(seed)
    w = rng.lognormal(0.0, cfg.ep_sd, size=(b, N))
    ep = cfg.ep_mean * w / w.mean(1, keepdims=True)
    lr = rng.gamma(cfg.alpha, 1.0 / cfg.beta, size=(b, N))
    lam = ep[:, :, None] * lr[:, :, None] * cfg.pattern[None, None, :] / cfg.phi
    x = cfg.phi * rng.poisson(lam)
    paid = np.cumsum(x, axis=2) / ep[:, :, None]  # loss ratio per EP_i
    latest = paid[:, np.arange(N), N - 1 - np.arange(N)]
    target_r = paid[:, :, -1] - latest
    target_r[:, 0] = 0.0
    total = (target_r * ep).sum(1) / ep.sum(1)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    paid_t = t(paid)
    return PriorBatch(paid_cum=paid_t, incurred_cum=paid_t.clone(), ep=t(ep),
                      tokens=tokens_from_cumulative(paid_t, paid_t), target_r=t(target_r), target_r_total=t(total),
                      flags={}, family=torch.zeros(b, dtype=torch.long), noise=torch.zeros(b, dtype=torch.long),
                      params={"lr": t(lr)})


def posterior_counts(cfg: ConjugateConfig, paid_cum_lr: np.ndarray, ep: np.ndarray) -> list:
    """Negative binomial predictive of the future count M_i for each accident year (None for the first)."""
    bsh = observed_share(cfg)
    out = []
    for i in range(N):
        if i == 0:
            out.append(None)
            continue
        n_i = int(round(paid_cum_lr[i, N - 1 - i] * ep[i] / cfg.phi))
        bi = cfg.beta + ep[i] * bsh[i] / cfg.phi
        ci = ep[i] * (1.0 - bsh[i]) / cfg.phi
        out.append(stats.nbinom(cfg.alpha + n_i, bi / (bi + ci)))
    return out


def posterior_total_pmf(cfg: ConjugateConfig, paid_cum_lr: np.ndarray, ep: np.ndarray, tol: float = 1e-12):
    """Support (r_total values) and pmf of the exact posterior predictive of r_total for one triangle."""
    pmf = np.array([1.0])
    for d in posterior_counts(cfg, paid_cum_lr, ep)[1:]:
        m = int(d.ppf(1.0 - tol)) + 1
        p = d.pmf(np.arange(m + 1))
        pmf = np.convolve(pmf, p)
    pmf = pmf / pmf.sum()
    return cfg.phi * np.arange(pmf.size) / ep.sum(), pmf
