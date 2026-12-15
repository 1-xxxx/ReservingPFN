"""Bornhuetter-Ferguson with a peer prior loss ratio and an ODP-bootstrap predictive distribution.

Prior (time-consistent, no test-company data): for each line, the expected loss ratio
ELR is the median over the line's *validation* companies of their company-level chain-ladder
ultimate loss ratio, sum_i Ult^CL_i / sum_i EP_i, computed from their observed (upper)
triangles only. Prior uncertainty: a lognormal whose median is that ELR and whose log
standard deviation is the spread of log ELR across those peers.

Point estimate: R_i = EP_i * ELR * (1 - 1 / F_i), F_i = the company's own CL cumulative
development factor from its latest lag to lag 10.

Distribution (England & Verrall 2002, section on BF in a bootstrap): each ODP bootstrap
replicate supplies factors F*_i, a prior draw supplies ELR*, the replicate mean is
EP_i * ELR* * (1 - 1/F*_i), and process variance is gamma with variance phi * |mean|.
If the company's ODP set-up fails (fallback D in odp_bootstrap), only the prior draw and
the company's CL factors are used, with no process variance (status fallback).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from src.baselines.base import STATUS_FALLBACK, STATUS_OK, ReservePrediction, company_rng, require_observed
from src.baselines.chain_ladder import LATEST, N, fit_chain_ladder
from src.baselines.odp_bootstrap import bootstrap_factors, odp_setup, process_draw
from src.data.schedule_p import ObservedTriangle


def cdf_to_ultimate(factors: np.ndarray) -> np.ndarray:
    """F_a = prod_{k=L_a}^{8} f_k for each accident year (F_0 = 1); works on (..., 9)."""
    out = np.ones(factors.shape[:-1] + (N,))
    for a in range(1, N):
        out[..., a] = np.prod(factors[..., LATEST[a]:], axis=-1)
    return out


def company_cl_elr(obs: ObservedTriangle) -> float:
    fit = fit_chain_ladder(obs.paid_cum)
    return float(fit.projected[:, N - 1].sum() / obs.ep_net.sum())


@dataclasses.dataclass(frozen=True)
class BFPrior:
    line: str
    elr: float
    log_sd: float
    n_peers: int
    peer_grcodes: tuple[int, ...]


def fit_bf_prior(peers: list[ObservedTriangle], line: str) -> BFPrior:
    peers = [p for p in peers if require_observed(p).line == line]
    if not peers:
        raise ValueError(f"no validation companies for line {line}")
    elrs = np.array([company_cl_elr(p) for p in peers])
    pos = elrs[np.isfinite(elrs) & (elrs > 0)]
    elr = float(np.median(pos))
    log_sd = float(np.std(np.log(pos), ddof=1)) if len(pos) >= 2 else 0.0
    return BFPrior(line, elr, log_sd, len(peers), tuple(sorted(p.grcode for p in peers)))


class BornhuetterFerguson:
    name = "bf"

    def __init__(self, priors: dict[str, BFPrior], n_boot: int = 1000, seed: int = 0):
        self.priors = priors
        self.n_boot = n_boot
        self.seed = seed

    def predict(self, obs: ObservedTriangle) -> ReservePrediction:
        obs = require_observed(obs)
        prior = self.priors[obs.line]
        ep = obs.ep_net
        fit = fit_chain_ladder(obs.paid_cum)
        F = cdf_to_ultimate(fit.factors)
        ay_point = np.where(F > 0, ep * prior.elr * (1.0 - 1.0 / np.where(F > 0, F, 1.0)), 0.0)
        ay_point[0] = 0.0
        notes = []
        if (F <= 0).any():
            notes.append("F<=0 for some AY: BF reserve set to 0 there")

        rng = company_rng(self.seed, self.name, obs)
        elr_draw = prior.elr * np.exp(prior.log_sd * rng.standard_normal(self.n_boot))
        setup = odp_setup(obs.paid_cum)
        if setup.failed:
            F_star = np.broadcast_to(F, (self.n_boot, N))
            notes.append(f"ODP set-up failed ({setup.failed}): prior + CL factors only, no process variance")
        else:
            _, f_star, n_bad = bootstrap_factors(setup, self.n_boot, rng)
            F_star = cdf_to_ultimate(f_star)
            if n_bad:
                notes.append(f"{n_bad}/{self.n_boot} replicates with a factor set to 1")
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(F_star > 0, ep[None, :] * elr_draw[:, None] * (1.0 - 1.0 / F_star), 0.0)
        mean[:, 0] = 0.0
        ay_samples = mean if setup.failed else process_draw(mean, setup.phi, rng)
        total = ay_samples.sum(axis=1)
        status = STATUS_FALLBACK if notes else STATUS_OK
        return ReservePrediction(self.name, obs.vintage, obs.line, obs.grcode, ay_point, float(ay_point.sum()),
                                 total, status, "; ".join(notes))
