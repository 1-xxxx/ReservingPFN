"""Over-dispersed Poisson bootstrap of the chain ladder (England & Verrall 2002; Shapland 2016,
CAS Monograph 4), on cumulative paid losses.

Algorithm for one triangle, all B replicates vectorised:

1. Volume-weighted CL factors; fitted cumulative values back-cast from the latest diagonal;
   fitted incrementals m.
2. Unscaled Pearson residuals r = (q - m) / sqrt(|m|) on the 55 upper cells, scale
   phi = sum r^2 / (n - p) with n = number of residual cells, p = 19 (10 row + 9 column
   parameters); residuals bias-adjusted by sqrt(n / (n - p)). The two cells that the chain
   ladder fits exactly, (AY 1, lag 10) and (AY 10, lag 1), are left out of the pool.
3. Each replicate resamples residuals with replacement, rebuilds pseudo incrementals
   q* = m + r* sqrt(|m|), re-estimates the factors and projects the pseudo triangle from its
   own latest diagonal (GLM-consistent).
4. Process variance: each future incremental is drawn from a gamma with mean mu and
   variance phi * |mu|; a negative mean uses the sign-mirrored gamma (Shapland 2016).

Fallbacks, all recorded in ``status`` / ``note``:

* A. fitted incremental m <= 0 on some upper cells: residual uses sqrt(|m|); cells with m = 0
     are left out of the pool (their residual is undefined).
* B. a CL column sum <= 0 in the data: that factor is set to 1.
* C. a replicate whose pseudo triangle has a column sum <= 0: that factor is set to 1 in
     that replicate (count reported).
* D. phi not positive / not finite, or fewer than 2 usable residuals: no bootstrap
     distribution can be formed; a point mass at the CL reserve is returned (status failed).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from src.baselines.base import (
    STATUS_FAILED,
    STATUS_FALLBACK,
    STATUS_OK,
    ReservePrediction,
    company_rng,
    point_mass,
    require_observed,
)
from src.baselines.chain_ladder import LATEST, N, chain_ladder_factors, fit_chain_ladder, project
from src.data.schedule_p import LOWER_MASK, UPPER_MASK, ObservedTriangle

N_PARAMS = 2 * N - 1
EXACT_CELLS = np.zeros((N, N), dtype=bool)
EXACT_CELLS[0, N - 1] = True
EXACT_CELLS[N - 1, 0] = True


def incremental(cum: np.ndarray) -> np.ndarray:
    inc = np.array(cum, dtype=np.float64, copy=True)
    inc[..., 1:] = cum[..., 1:] - cum[..., :-1]
    return inc


def cumulative(inc: np.ndarray) -> np.ndarray:
    return np.cumsum(inc, axis=-1)


def fitted_cumulative(cum: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Back-cast fitted cumulative values from the latest diagonal (upper triangle only)."""
    fit = np.full((N, N), np.nan)
    for a in range(N):
        L = LATEST[a]
        fit[a, L] = cum[a, L]
        for d in range(L - 1, -1, -1):
            fit[a, d] = fit[a, d + 1] / f[d]
    return fit


@dataclasses.dataclass
class OdpSetup:
    factors: np.ndarray
    fitted_inc: np.ndarray  # (10, 10) upper
    residual_pool: np.ndarray  # (n,) adjusted Pearson residuals
    phi: float
    n_nonpositive_fitted: int
    degenerate_factors: int
    cl_ay_reserve: np.ndarray
    failed: str = ""


def odp_setup(cum: np.ndarray) -> OdpSetup:
    fit = fit_chain_ladder(cum)
    f = fit.factors
    setup = OdpSetup(f, np.full((N, N), np.nan), np.zeros(0), float("nan"), 0, int(fit.degenerate.sum()),
                     fit.ay_reserve)
    if (f <= 0).any() or not np.isfinite(f).all():
        setup.failed = "non-positive or non-finite CL factor"
        return setup
    m = incremental(fitted_cumulative(cum, f))
    q = incremental(cum)
    setup.fitted_inc = np.where(UPPER_MASK, m, np.nan)
    usable = UPPER_MASK & ~EXACT_CELLS & np.isfinite(m) & (m != 0)
    setup.n_nonpositive_fitted = int((UPPER_MASK & (m <= 0)).sum())
    r = (q - m) / np.sqrt(np.abs(np.where(usable, m, 1.0)))
    resid = r[usable]
    n = int((UPPER_MASK & np.isfinite(m) & (m != 0)).sum())  # exact cells count in n, residual 0
    dof = n - N_PARAMS
    if dof <= 0 or len(resid) < 2:
        setup.failed = "too few usable residuals"
        return setup
    phi = float(np.sum(resid**2) / dof)
    if not np.isfinite(phi) or phi <= 0:
        setup.failed = "scale parameter phi not positive"
        return setup
    setup.phi = phi
    setup.residual_pool = resid * np.sqrt(n / dof)
    return setup


def bootstrap_factors(setup: OdpSetup, n_boot: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    """Pseudo cumulative triangles (B, 10, 10, upper only) and their CL factors (B, 9)."""
    m = np.where(UPPER_MASK, setup.fitted_inc, 0.0)
    scale = np.sqrt(np.abs(m))
    draws = rng.choice(setup.residual_pool, size=(n_boot, N, N), replace=True)
    q_star = np.where(UPPER_MASK, m + draws * scale, np.nan)
    c_star = cumulative(np.where(UPPER_MASK, q_star, 0.0))
    c_star = np.where(UPPER_MASK, c_star, np.nan)
    f_star, _, bad = chain_ladder_factors(c_star)
    return c_star, f_star, int(bad.any(axis=1).sum())


def process_draw(mu: np.ndarray, phi: float, rng: np.random.Generator) -> np.ndarray:
    """Gamma with mean mu and variance phi*|mu|; mirrored for negative means; 0 for mu = 0."""
    a = np.abs(mu)
    out = np.zeros_like(mu)
    pos = a > 0
    out[pos] = rng.gamma(shape=a[pos] / phi, scale=phi)
    return np.sign(mu) * out


def odp_bootstrap_reserves(cum: np.ndarray, n_boot: int, rng: np.random.Generator):
    """Returns (setup, ay_samples (B, 10) or None, n_replicates_with_degenerate_factor)."""
    setup = odp_setup(cum)
    if setup.failed:
        return setup, None, 0
    c_star, f_star, n_bad = bootstrap_factors(setup, n_boot, rng)
    proj = project(c_star, f_star)
    mu_inc = np.where(LOWER_MASK, incremental(proj), 0.0)
    future = process_draw(mu_inc, setup.phi, rng)
    return setup, future.sum(axis=-1), n_bad


class OdpBootstrap:
    name = "odp_bootstrap"

    def __init__(self, n_boot: int = 1000, seed: int = 0):
        self.n_boot = n_boot
        self.seed = seed

    def predict(self, obs: ObservedTriangle) -> ReservePrediction:
        obs = require_observed(obs)
        rng = company_rng(self.seed, self.name, obs)
        setup, ay_samples, n_bad = odp_bootstrap_reserves(obs.paid_cum, self.n_boot, rng)
        notes = []
        if setup.degenerate_factors:
            notes.append(f"B: {setup.degenerate_factors} CL factor(s) set to 1")
        if setup.failed:
            point = float(setup.cl_ay_reserve.sum())
            notes.append(f"D: {setup.failed}; point mass at CL reserve")
            return ReservePrediction(self.name, obs.vintage, obs.line, obs.grcode, setup.cl_ay_reserve, point,
                                     point_mass(self.n_boot, point), STATUS_FAILED, "; ".join(notes))
        if setup.n_nonpositive_fitted:
            notes.append(f"A: {setup.n_nonpositive_fitted} fitted incremental(s) <= 0")
        if n_bad:
            notes.append(f"C: {n_bad}/{self.n_boot} replicates with a factor set to 1")
        total = ay_samples.sum(axis=1)
        status = STATUS_FALLBACK if notes else STATUS_OK
        # point estimate: the ODP maximum-likelihood (= chain-ladder) reserve; the bootstrap
        # supplies the predictive distribution (England & Verrall 2002)
        return ReservePrediction(self.name, obs.vintage, obs.line, obs.grcode, setup.cl_ay_reserve,
                                 float(setup.cl_ay_reserve.sum()), total, status, "; ".join(notes))
