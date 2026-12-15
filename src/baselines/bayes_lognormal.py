"""Bayesian hierarchical log-normal reserving baseline: Meyers' Changing Settlement Rate (CSR)
model on cumulative paid losses (Meyers 2015, CAS Monograph 1) with a hierarchical prior on
the accident-year levels, sampled with NUTS.

Model, accident year w = 1..10, lag d = 1..10, on observed cells with C_{w,d} > 0:

    log C_{w,d} ~ Normal(mu_{w,d}, sigma_d)
    mu_{w,d}    = log EP_w + logelr + alpha_w + beta_d * (1 - gamma)^(w - 1)
    sigma_d^2   = sum_{i=d}^{10} a_i                       (decreasing in d)
    beta_10 = 0
    logelr ~ N(-0.4, sqrt 10), alpha_w = tau * eta_w, eta_w ~ N(0, 1), tau ~ HalfNormal(1),
    beta_d ~ U(-5, 5), a_i ~ U(0, 1), gamma ~ N(0, 0.025)

Departure from Meyers: his accident-year levels have independent N(log EP_w + logelr, sqrt 10)
priors. On his 50-company subsets every accident year has positive paid data, but in the full
Schedule P data many small long-tail triangles have accident years with few or no positive
paid cells, so such a level is identified by its sqrt(10) prior alone and the predictive
reserve explodes: in a smoke run, validation companies othliab 3085 and prodliab 1066 (and
test companies whose numbers were not looked at beyond "non-finite") produced reserves of
100x premium and more. The hierarchical prior lets such a year borrow the spread of the other
years. It is non-centred (alpha_w = tau * eta_w), the form that suits weakly identified levels.
``settlement_trend=False`` fixes gamma = 0 (Meyers' Leveled Chain Ladder structure); the
gamma coordinate then carries a N(0, 1) placeholder density and is ignored.

Inference: NUTS (src.baselines.nuts, Stan's algorithm and warm-up), 4 chains x (1,000 warm-up +
1,000 draws) by default, on the unconstrained space (beta and a through scaled logits, tau on
the log scale, Jacobians included), with the analytic gradient below; CPU, float64. Each chain starts at the chain-ladder-implied
point plus U(-0.5, 0.5) jitter. Diagnostics, computed on
E[R_total | theta] (the forecast's posterior mean function): rank-normalised split R-hat and
bulk ESS (Vehtari et al. 2021), and the share of divergent transitions. R-hat above
``rhat_max`` or divergences above ``max_divergent_frac`` give status ``warning`` (the
forecast is still the sampler's; the flag is counted in the report).

Predictive: C_{w,10} ~ lognormal(mu_{w,10}, sigma_10) per posterior draw;
R_w = C_{w,10} - C_{w,11-w}.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import expit

from src.baselines.base import (
    STATUS_FAILED,
    STATUS_OK,
    STATUS_WARNING,
    ReservePrediction,
    company_rng,
    require_observed,
)
from src.baselines.chain_ladder import LATEST, N, fit_chain_ladder
from src.baselines.nuts import ess, run_chain, split_rhat
from src.data.schedule_p import UPPER_MASK, ObservedTriangle

D = 1 + 10 + 9 + 10 + 1 + 1  # logelr, eta_1..10, u_1..9 (beta), v_1..10 (a), gamma, log tau
I_LOGELR, I_ETA, I_BETA, I_A, I_GAMMA, I_LOGTAU = 0, slice(1, 11), slice(11, 20), slice(20, 30), 30, 31
LOG_2PI = math.log(2 * math.pi)
LOG_10 = math.log(10.0)
GAMMA_SD = 0.025


class CSRModel:
    """Log posterior and its gradient in the unconstrained space for one triangle."""

    def __init__(self, obs: ObservedTriangle, settlement_trend: bool = True):
        cum = obs.paid_cum
        use = UPPER_MASK & np.isfinite(cum) & (cum > 0)
        self.n_excluded = int(UPPER_MASK.sum() - use.sum())
        self.w, self.d = np.nonzero(use)
        self.y = np.log(cum[self.w, self.d])
        self.log_ep = np.log(obs.ep_net)
        self.log_ep_w = self.log_ep[self.w]
        self.wpow = self.w.astype(np.float64)  # w - 1 with 0-based w
        self.latest = cum[np.arange(N), LATEST]
        self.trend = settlement_trend

    def logp_grad(self, q: np.ndarray) -> tuple[float, np.ndarray]:
        w, d = self.w, self.d
        logelr, eta, gam, lt = q[I_LOGELR], q[I_ETA], q[I_GAMMA], q[I_LOGTAU]
        if lt > 30.0:
            return -math.inf, np.zeros(D)
        tau = math.exp(lt)
        alpha = tau * eta
        uv = q[I_BETA.start:I_A.stop]  # the 19 logits of beta_1..9 and a_1..10
        suv = expit(uv)
        su, sv = suv[:N - 1], suv[N - 1:]
        beta = np.append(-5.0 + 10.0 * su, 0.0)
        sigma2 = np.cumsum(sv[::-1])[::-1]
        g = gam if self.trend else 0.0
        base = 1.0 - g
        s = base ** self.wpow
        mu = self.log_ep_w + logelr + alpha[w] + beta[d] * s
        s2 = sigma2[d]
        r = self.y - mu
        r2s = r * r / s2
        ll = -0.5 * float(np.sum(np.log(s2) + r2s)) - 0.5 * LOG_2PI * len(r)
        gmu = r / s2
        galpha = np.bincount(w, gmu, minlength=N)
        grad = np.empty(D)
        grad[I_LOGELR] = gmu.sum() - (logelr + 0.4) / 10.0
        grad[I_ETA] = tau * galpha - eta
        grad[I_LOGTAU] = float(alpha @ galpha) - tau * tau + 1.0
        dsig = suv * (1.0 - suv)
        gbeta = np.bincount(d, gmu * s, minlength=N)[: N - 1]
        h = np.bincount(d, 0.5 * (r2s - 1.0) / s2, minlength=N)
        grad[I_BETA.start:I_A.stop] = np.concatenate([gbeta * 10.0, np.cumsum(h)]) * dsig + (1.0 - 2.0 * suv)
        lp = -0.5 * (logelr + 0.4) ** 2 / 10.0 - 0.5 * float(eta @ eta) - 0.5 * tau * tau + lt
        if self.trend:
            ds = np.where(self.wpow > 0, -self.wpow * base ** np.maximum(self.wpow - 1.0, 0.0), 0.0)
            grad[I_GAMMA] = float(np.sum(gmu * beta[d] * ds)) - gam / GAMMA_SD**2
            lp -= 0.5 * (gam / GAMMA_SD) ** 2
        else:
            grad[I_GAMMA] = -gam
            lp -= 0.5 * gam * gam
        # log Jacobian: log(10) per beta, plus log sigma(x) + log sigma(-x) = -|x| - 2 log(1 + e^-|x|)
        ax = np.abs(uv)
        logjac = (N - 1) * LOG_10 - float(np.sum(ax + 2.0 * np.log1p(np.exp(-ax))))
        out = ll + lp + logjac
        if not (math.isfinite(out) and np.all(np.isfinite(grad))):
            return -math.inf, np.zeros(D)
        return out, grad

    def initial_point(self, obs: ObservedTriangle) -> np.ndarray:
        fit = fit_chain_ladder(obs.paid_cum)
        with np.errstate(divide="ignore", invalid="ignore"):
            elr = np.nansum(fit.projected[:, N - 1]) / obs.ep_net.sum()
        elr = elr if np.isfinite(elr) and elr > 0 else 0.6
        cdf = np.ones(N)
        for k in range(N - 2, -1, -1):
            cdf[k] = cdf[k + 1] / fit.factors[k] if fit.factors[k] > 0 else cdf[k + 1]
        beta = np.clip(np.log(np.clip(cdf[:-1], 1e-3, 1.0)), -4.9, -1e-3)
        p = (beta + 5.0) / 10.0
        z = np.zeros(D)
        z[I_LOGELR] = math.log(elr)
        z[I_BETA] = np.log(p) - np.log1p(-p)
        z[I_A] = math.log(0.01 / 0.99)
        z[I_LOGTAU] = math.log(0.2)
        return z


def constrained(q: np.ndarray, settlement_trend: bool):
    """Draws (S, D) -> logelr (S,), alpha (S, 10), beta (S, 10), sigma2 (S, 10), gamma (S,)."""
    logelr = q[:, I_LOGELR]
    alpha = np.exp(q[:, I_LOGTAU])[:, None] * q[:, I_ETA]
    beta = np.concatenate([-5.0 + 10.0 * expit(q[:, I_BETA]), np.zeros((len(q), 1))], axis=1)
    sigma2 = np.cumsum(expit(q[:, I_A])[:, ::-1], axis=1)[:, ::-1]
    gamma = q[:, I_GAMMA] if settlement_trend else np.zeros(len(q))
    return logelr, alpha, beta, sigma2, gamma


class BayesianCSR:
    name = "bayes_csr"

    def __init__(self, n_chains: int = 4, n_warmup: int = 1000, n_draws: int = 1000, max_depth: int = 10,
                 target_accept: float = 0.8, settlement_trend: bool = True, rhat_max: float = 1.05,
                 max_divergent_frac: float = 0.01, seed: int = 0):
        self.n_chains, self.n_warmup, self.n_draws = n_chains, n_warmup, n_draws
        self.max_depth, self.target_accept = max_depth, target_accept
        self.settlement_trend = settlement_trend
        self.rhat_max, self.max_divergent_frac = rhat_max, max_divergent_frac
        self.seed = seed

    def _cl_point_mass(self, obs: ObservedTriangle, notes: list[str]) -> ReservePrediction:
        cl = fit_chain_ladder(obs.paid_cum).ay_reserve
        return ReservePrediction(self.name, obs.vintage, obs.line, obs.grcode, cl, float(cl.sum()),
                                 np.full(self.n_chains * self.n_draws, float(cl.sum())), STATUS_FAILED,
                                 "; ".join(notes))

    def predict(self, obs: ObservedTriangle) -> ReservePrediction:
        obs = require_observed(obs)
        rng = company_rng(self.seed, self.name, obs)
        model = CSRModel(obs, self.settlement_trend)
        notes = []
        if model.n_excluded:
            notes.append(f"{model.n_excluded} upper cell(s) with paid <= 0 left out of the likelihood")
        start = model.initial_point(obs)
        chains = []
        try:
            for _ in range(self.n_chains):
                crng = np.random.default_rng(rng.integers(2**63))
                q0 = start + crng.uniform(-0.5, 0.5, D)
                chains.append(run_chain(model.logp_grad, q0, crng, self.n_warmup, self.n_draws, self.max_depth,
                                        self.target_accept))
        except FloatingPointError as exc:
            return self._cl_point_mass(obs, notes + [f"NUTS failed ({exc}): point mass at the CL reserve"])

        draws = np.concatenate([ch.draws for ch in chains])
        logelr, alpha, _, sigma2, _ = constrained(draws, self.settlement_trend)
        mu10 = model.log_ep[None, :] + logelr[:, None] + alpha  # beta_10 = 0
        sd10 = np.sqrt(sigma2[:, N - 1])[:, None]
        with np.errstate(over="ignore", invalid="ignore"):
            ult = np.exp(mu10 + sd10 * rng.standard_normal(mu10.shape))
            mean_ult = np.exp(mu10 + 0.5 * sd10**2)
            ay = ult - model.latest[None, :]
            cond_mean = (mean_ult[:, 1:] - model.latest[None, 1:]).sum(axis=1)  # E[R_total | theta]
        ay[:, 0] = 0.0
        total = ay.sum(axis=1)

        finite = np.isfinite(total)
        if finite.mean() < 0.5:
            return self._cl_point_mass(obs, notes + [f"only {int(finite.sum())} finite predictive draws: "
                                                     "point mass at the CL reserve"])
        per_chain = cond_mean.reshape(self.n_chains, self.n_draws)
        rhat, n_eff = split_rhat(per_chain), ess(per_chain)
        n_div = sum(ch.n_divergent for ch in chains)
        n_maxd = sum(ch.n_max_depth for ch in chains)
        warn = []
        if not finite.all():
            warn.append(f"{int((~finite).sum())} non-finite predictive draws dropped")
        if not rhat <= self.rhat_max:
            warn.append(f"R-hat {rhat:.3f} > {self.rhat_max}")
        if n_div > self.max_divergent_frac * len(total):
            warn.append(f"{n_div} divergent transitions")
        diag = (f"rhat={rhat:.3f}; ess={n_eff:.0f}; divergent={n_div}; max_depth_hits={n_maxd}; "
                f"step={np.mean([ch.step_size for ch in chains]):.3g}; "
                f"leapfrog={np.mean([ch.mean_leapfrog for ch in chains]):.1f}")
        status = STATUS_WARNING if warn else STATUS_OK
        ay_mean = np.mean(ay[finite], axis=0)
        return ReservePrediction(self.name, obs.vintage, obs.line, obs.grcode, ay_mean, float(np.mean(total[finite])),
                                 total[finite], status, "; ".join(notes + warn + [diag]))
