"""Volume-weighted chain ladder and Mack (1993) prediction error, on one 10x10 triangle.

Indexing is 0-based here: accident year a = 0..9, lag d = 0..9; the latest observed lag of
accident year a is L_a = 9 - a; factor k links lag k to lag k+1 and is estimated from the
rows a = 0..8-k. Inputs are cumulative amounts with NaN on the lower triangle.

References: Mack, T. (1993) Distribution-free calculation of the standard error of chain
ladder reserve estimates, ASTIN Bulletin 23(2); Mack (1999) for the lognormal approximation.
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
from src.data.schedule_p import N_AY, ObservedTriangle

N = N_AY
LATEST = N - 1 - np.arange(N)  # L_a


@dataclasses.dataclass
class ChainLadderFit:
    factors: np.ndarray  # (9,)
    column_sums: np.ndarray  # (9,) S_k = sum_{a<=8-k} C[a, k]
    degenerate: np.ndarray  # (9,) bool, factor set to 1 because S_k <= 0 or not finite
    projected: np.ndarray  # (10, 10) observed upper + projected lower cumulative
    ay_reserve: np.ndarray  # (10,) C_hat[a, 9] - C[a, L_a]


def latest_diagonal(cum: np.ndarray) -> np.ndarray:
    return cum[np.arange(N), LATEST]


def chain_ladder_factors(cum: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Volume-weighted factors. A column whose denominator is <= 0 gets factor 1 (flagged).

    Works on (..., 10, 10) arrays so bootstrap replicates can be processed at once.
    """
    f = np.ones(cum.shape[:-2] + (N - 1,))
    s = np.zeros_like(f)
    bad = np.zeros(f.shape, dtype=bool)
    for k in range(N - 1):
        rows = slice(0, N - 1 - k)
        den = cum[..., rows, k].sum(axis=-1)
        num = cum[..., rows, k + 1].sum(axis=-1)
        ok = np.isfinite(den) & np.isfinite(num) & (den > 0)
        f[..., k] = np.where(ok, num / np.where(ok, den, 1.0), 1.0)
        s[..., k] = den
        bad[..., k] = ~ok
    return f, s, bad


def project(cum: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Fill the lower triangle by applying ``factors`` to each latest diagonal cell."""
    out = np.array(cum, dtype=np.float64, copy=True)
    for d in range(1, N):
        rows = np.arange(N - d, N)  # accident years whose lag d is in the lower triangle
        out[..., rows, d] = out[..., rows, d - 1] * factors[..., d - 1, None]
    return out


def fit_chain_ladder(cum: np.ndarray) -> ChainLadderFit:
    f, s, bad = chain_ladder_factors(cum)
    proj = project(cum, f)
    reserve = proj[:, N - 1] - latest_diagonal(cum)
    return ChainLadderFit(factors=f, column_sums=s, degenerate=bad, projected=proj, ay_reserve=reserve)


@dataclasses.dataclass
class MackResult:
    fit: ChainLadderFit
    sigma2: np.ndarray  # (9,)
    ay_mse: np.ndarray  # (10,)
    total_mse: float
    notes: list[str]


def mack_sigma2(cum: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Mack's sigma^2_k; the last one by Mack's extrapolation. Cells with C[a, k] <= 0 are
    left out of the sum (their individual development factor is undefined)."""
    notes = []
    sigma2 = np.full(N - 1, np.nan)
    for k in range(N - 2):
        a = np.arange(0, N - 1 - k)
        c0, c1 = cum[a, k], cum[a, k + 1]
        use = c0 > 0
        n = int(use.sum())
        if n < 2:
            sigma2[k] = np.nan
            continue
        sigma2[k] = float(np.sum(c0[use] * (c1[use] / c0[use] - f[k]) ** 2) / (n - 1))
        if n < len(a):
            notes.append(f"sigma2[{k}] skipped {len(a) - n} cell(s) with C<=0")
    # extrapolation for the last factor (only one observation)
    s7, s6 = sigma2[N - 3], sigma2[N - 4]
    if np.isfinite(s7) and np.isfinite(s6) and s6 > 0:
        sigma2[N - 2] = min(s7**2 / s6, min(s6, s7))
    else:
        sigma2[N - 2] = 0.0 if not np.isfinite(s7) else s7
        notes.append("sigma2[8] extrapolation fallback")
    # columns with < 2 usable cells in the middle: log-linear fill from finite neighbours
    if not np.isfinite(sigma2).all():
        good = np.isfinite(sigma2) & (sigma2 > 0)
        if good.sum() >= 2:
            k = np.arange(N - 1)
            coef = np.polyfit(k[good], np.log(sigma2[good]), 1)
            sigma2 = np.where(np.isfinite(sigma2), sigma2, np.exp(np.polyval(coef, k)))
        else:
            sigma2 = np.where(np.isfinite(sigma2), sigma2, 0.0)
        notes.append("sigma2 filled by log-linear regression")
    return sigma2, notes


def mack(cum: np.ndarray) -> MackResult:
    fit = fit_chain_ladder(cum)
    f, s = fit.factors, fit.column_sums
    sigma2, notes = mack_sigma2(cum, f)
    if fit.degenerate.any():
        notes.append(f"{int(fit.degenerate.sum())} factor(s) set to 1 (column sum <= 0)")
    ult = fit.projected[:, N - 1]
    # Mack's term C_hat[a,9]^2 / C_hat[a,k] written as C_hat[a,9] * prod_{m>=k} f_m, which
    # stays finite (zero) when the latest diagonal cell is zero.
    tail = np.ones((N, N))  # tail[a, k] = prod_{m=k}^{8} f_m ; tail[:, 9] = 1
    for k in range(N - 2, -1, -1):
        tail[:, k] = tail[:, k + 1] * f[k]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(s > 0, sigma2 / f**2, 0.0)  # sigma^2_k / f_k^2
        inv_s = np.where(s > 0, 1.0 / s, 0.0)
    ay_mse = np.zeros(N)
    for a in range(1, N):
        ks = np.arange(LATEST[a], N - 1)
        ay_mse[a] = ult[a] * np.sum(w[ks] * tail[a, ks]) + ult[a] ** 2 * np.sum(w[ks] * inv_s[ks])
    total = float(ay_mse.sum())
    for a in range(1, N - 1):
        ks = np.arange(LATEST[a], N - 1)
        total += 2.0 * ult[a] * ult[a + 1:].sum() * float(np.sum(w[ks] * inv_s[ks]))
    return MackResult(fit=fit, sigma2=sigma2, ay_mse=ay_mse, total_mse=total, notes=notes)


def lognormal_or_normal(mean: float, var: float, n: int, rng: np.random.Generator) -> tuple[np.ndarray, str, str]:
    """Draws with the given mean and variance: lognormal (Mack 1999) when mean > 0,
    otherwise a normal approximation; a point mass if the variance is unusable."""
    if not (np.isfinite(mean) and np.isfinite(var)) or var < 0:
        return point_mass(n, mean if np.isfinite(mean) else 0.0), STATUS_FAILED, "non-finite Mack variance"
    if var == 0:
        return point_mass(n, mean), STATUS_FALLBACK, "zero Mack variance: point mass"
    if mean > 0:
        s2 = np.log1p(var / mean**2)
        mu = np.log(mean) - 0.5 * s2
        return rng.lognormal(mu, np.sqrt(s2), size=n), STATUS_OK, ""
    return rng.normal(mean, np.sqrt(var), size=n), STATUS_FALLBACK, "reserve <= 0: normal approximation"


class MackChainLadder:
    name = "mack"

    def __init__(self, n_samples: int = 4000, seed: int = 0):
        self.n_samples = n_samples
        self.seed = seed

    def predict(self, obs: ObservedTriangle) -> ReservePrediction:
        obs = require_observed(obs)
        res = mack(obs.paid_cum)
        point = float(res.fit.ay_reserve.sum())
        rng = company_rng(self.seed, self.name, obs)
        samples, status, why = lognormal_or_normal(point, res.total_mse, self.n_samples, rng)
        notes = res.notes + ([why] if why else [])
        if status == STATUS_OK and res.notes:
            status = STATUS_FALLBACK
        return ReservePrediction(self.name, obs.vintage, obs.line, obs.grcode, res.fit.ay_reserve, point,
                                 samples, status, "; ".join(notes))
