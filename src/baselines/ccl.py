"""Correlated chain ladder (CCL) of Meyers (2015, CAS Monograph No. 1, section 5) on cumulative case-incurred losses.

Added for the paper after the test set was opened (post hoc benchmark A2, docs/paper_benchmarks_plan.md section 4).

Model, accident year w = 1..10, lag d = 1..10, C = cumulative case incurred (Part 2 incurred - Part 4 bulk/IBNR):

    mu_{1,d} = alpha_1 + beta_d
    mu_{w,d} = alpha_w + beta_d + rho (log C_{w-1,d} - mu_{w-1,d}),  w >= 2
    log C_{w,d} ~ N(mu_{w,d}, sigma_d^2),  sigma_d^2 = sum_{i=d}^{10} a_i
    alpha_w ~ N(log EP_w + logelr, sqrt 10), logelr ~ U(-1, 0.5), beta_d ~ U(-5, 5) (d < 10), beta_10 = 0,
    a_i ~ U(0, 1), rho ~ U(-1, 1)

Equivalently log C_{w,d} = alpha_w + beta_d + rho eps_{w-1,d} + eps_{w,d}, eps iid N(0, sigma_d^2), eps_{0,d} = 0: each
column is a Gaussian MA(1) across accident years with covariance sigma_d^2 K(rho), K tridiagonal with diagonal
(1, 1 + rho^2, ..., 1 + rho^2) and off-diagonal rho. Cells with case incurred <= 0 are left out of the likelihood (as in
our CSR); the likelihood of a column is the exact Gaussian marginal of its included cells, which equals Meyers'
conditional likelihood when no cell is left out.

``prior="hierarchical"`` replaces the independent sqrt(10) level priors by the non-centred hierarchical prior of our
CSR (alpha_w = log EP_w + logelr + tau eta_w, eta_w ~ N(0, 1), tau ~ HalfNormal(1)); it is used only if the
validation-fold rule of the plan triggers.

Inference: the NUTS of src.baselines.nuts with the Phase 1 CSR settings; parameters on the unconstrained space
(logelr, beta, a, rho through scaled logits, Jacobians included) with the analytic gradient below.

Predictive (Meyers): down column 10, starting from the observed C_{1,10}: log C_{w,10} = alpha_w + rho eps_{w-1,10} +
eps_{w,10}, w = 2..10, one draw per posterior draw. The output is U = sum_{w>=2} C_{w,10} (reported incurred at lag 10);
the reserve versions of the plan follow from U and the latest paid diagonal.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.special import expit

from src.baselines.base import STATUS_FAILED, STATUS_OK, STATUS_WARNING, company_rng, require_observed
from src.baselines.mack_cl import LATEST, N, fit_chain_ladder
from src.baselines.nuts import ess, run_chain, split_rhat
from src.data.schedule_p import UPPER_MASK, ObservedTriangle, incurred_cum

PRIORS = ("monograph", "hierarchical")
LOGELR_LO, LOGELR_HI = -1.0, 0.5
ALPHA_VAR = 10.0
MIN_POSITIVE = 5
LOG_2PI = math.log(2 * math.pi)
I_LOGELR, I_ALPHA, I_BETA, I_A, I_RHO, I_LOGTAU = 0, slice(1, 11), slice(11, 20), slice(20, 30), 30, 31
_EYE = np.eye(N)
_OFF = np.eye(N, k=1) + np.eye(N, k=-1)
_DIAG_RHO = np.diag(np.r_[0.0, np.ones(N - 1)])  # rows w >= 2 carry rho^2 on the diagonal


def _log_jac(x: np.ndarray) -> float:
    """sum of log s(x) + log(1 - s(x)), s = logistic, computed stably."""
    ax = np.abs(x)
    return -float(np.sum(ax + 2.0 * np.log1p(np.exp(-ax))))


def ma1_cov(rho: float) -> np.ndarray:
    """K(rho): correlation structure of one column, (10, 10)."""
    return _EYE + rho * _OFF + rho * rho * _DIAG_RHO


class CCLModel:
    """Log posterior and gradient on the unconstrained space for one triangle."""

    def __init__(self, obs: ObservedTriangle, prior: str = "monograph"):
        if prior not in PRIORS:
            raise ValueError(f"prior must be one of {PRIORS}")
        self.prior = prior
        self.dim = 32 if prior == "hierarchical" else 31
        inc = incurred_cum(obs, "case")
        use = UPPER_MASK & np.isfinite(inc) & (inc > 0)
        self.use = use
        self.n_pos = int(use.sum())
        self.n_excluded = int(UPPER_MASK.sum() - use.sum())
        self.y = np.where(use, np.log(np.where(use, inc, 1.0)), 0.0)  # (w, d)
        m = use.T.astype(np.float64)  # (d, w)
        self.mT = m
        self.n_d = m.sum(axis=1)
        self.mm = m[:, :, None] * m[:, None, :]  # (d, w, w')
        self.rest = _EYE[None] * (1.0 - m)[:, :, None]  # identity on left-out rows
        self.log_ep = np.log(np.asarray(obs.ep_net, dtype=np.float64))
        self.inc = inc

    # ------------------------------------------------------------------ transforms
    def constrained(self, q: np.ndarray):
        """(S, D) draws -> logelr (S,), alpha (S, 10), beta (S, 10), sigma2 (S, 10), rho (S,)."""
        q = np.atleast_2d(q)
        logelr = LOGELR_LO + (LOGELR_HI - LOGELR_LO) * expit(q[:, I_LOGELR])
        if self.prior == "hierarchical":
            alpha = self.log_ep[None] + logelr[:, None] + np.exp(q[:, I_LOGTAU])[:, None] * q[:, I_ALPHA]
        else:
            alpha = q[:, I_ALPHA]
        beta = np.concatenate([-5.0 + 10.0 * expit(q[:, I_BETA]), np.zeros((len(q), 1))], axis=1)
        sigma2 = np.cumsum(expit(q[:, I_A])[:, ::-1], axis=1)[:, ::-1]
        rho = -1.0 + 2.0 * expit(q[:, I_RHO])
        return logelr, alpha, beta, sigma2, rho

    # ------------------------------------------------------------------ density
    def loglik(self, alpha: np.ndarray, beta: np.ndarray, sigma2: np.ndarray, rho: float):
        """Log likelihood and its gradients with respect to mu (w, d), sigma2 (d,) and rho."""
        r = (self.y - alpha[:, None] - beta[None, :]) * self.use  # (w, d)
        rt = r.T  # (d, w)
        k = self.mm * ma1_cov(rho)[None] + self.rest
        kinv = np.linalg.inv(k)
        _, logdet = np.linalg.slogdet(k)
        z = np.einsum("dij,dj->di", kinv, rt)
        qd = np.einsum("di,di->d", rt, z)
        ll = -0.5 * float(np.sum(self.n_d * (LOG_2PI + np.log(sigma2)) + logdet + qd / sigma2))
        g_mu = (z / sigma2[:, None]).T  # d ll / d mu, (w, d); zero on left-out cells
        g_s2 = -0.5 * self.n_d / sigma2 + 0.5 * qd / sigma2**2
        dk = self.mm * (_OFF + 2.0 * rho * _DIAG_RHO)[None]
        tr = np.einsum("dij,dji->d", kinv, dk)
        quad = np.einsum("di,dij,dj->d", z, dk, z)
        g_rho = float(np.sum(-0.5 * tr + 0.5 * quad / sigma2))
        return ll, g_mu, g_s2, g_rho

    def logp_grad(self, q: np.ndarray) -> tuple[float, np.ndarray]:
        hier = self.prior == "hierarchical"
        if hier and q[I_LOGTAU] > 30.0:
            return -math.inf, np.zeros(self.dim)
        u0 = q[I_LOGELR]
        s0 = expit(u0)
        logelr = LOGELR_LO + (LOGELR_HI - LOGELR_LO) * s0
        if hier:
            tau = math.exp(q[I_LOGTAU])
            eta = q[I_ALPHA]
            alpha = self.log_ep + logelr + tau * eta
        else:
            alpha = q[I_ALPHA]
        uv = q[I_BETA.start:I_A.stop]
        suv = expit(uv)
        beta = np.append(-5.0 + 10.0 * suv[: N - 1], 0.0)
        sigma2 = np.cumsum(suv[N - 1:][::-1])[::-1]
        sr = expit(q[I_RHO])
        rho = -1.0 + 2.0 * sr
        ll, g_mu, g_s2, g_rho = self.loglik(alpha, beta, sigma2, rho)
        g_alpha = g_mu.sum(axis=1)
        g_beta = g_mu.sum(axis=0)[: N - 1]
        g_a = np.cumsum(g_s2)

        grad = np.empty(self.dim)
        g_logelr = 0.0
        if hier:
            lp = -0.5 * float(eta @ eta) - 0.5 * tau * tau + q[I_LOGTAU]
            grad[I_ALPHA] = tau * g_alpha - eta
            grad[I_LOGTAU] = tau * float(eta @ g_alpha) - tau * tau + 1.0
            g_logelr += float(g_alpha.sum())
        else:
            dev = alpha - self.log_ep - logelr
            lp = -0.5 * float(dev @ dev) / ALPHA_VAR
            grad[I_ALPHA] = g_alpha - dev / ALPHA_VAR
            g_logelr += float(dev.sum()) / ALPHA_VAR
        grad[I_LOGELR] = g_logelr * (LOGELR_HI - LOGELR_LO) * s0 * (1.0 - s0) + (1.0 - 2.0 * s0)
        dsig = suv * (1.0 - suv)
        grad[I_BETA.start:I_A.stop] = np.concatenate([g_beta * 10.0, g_a]) * dsig + (1.0 - 2.0 * suv)
        grad[I_RHO] = g_rho * 2.0 * sr * (1.0 - sr) + (1.0 - 2.0 * sr)
        # uniform priors: densities are constant; log Jacobians of the scaled logits (constants dropped)
        logjac = _log_jac(np.array([u0, q[I_RHO]])) + _log_jac(uv)
        out = ll + lp + logjac
        if not (math.isfinite(out) and np.all(np.isfinite(grad))):
            return -math.inf, np.zeros(self.dim)
        return out, grad

    # ------------------------------------------------------------------ start
    def initial_point(self) -> np.ndarray:
        fit = fit_chain_ladder(self.inc)
        ult = fit.projected[:, N - 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            elr = np.nansum(np.where(ult > 0, ult, np.nan)) / np.exp(self.log_ep).sum()
        logelr = float(np.clip(math.log(elr), LOGELR_LO + 0.05, LOGELR_HI - 0.05)) if np.isfinite(elr) and elr > 0 else math.log(0.6)
        good = np.isfinite(ult) & (ult > 0)
        alpha = np.where(good, np.log(np.where(good, ult, 1.0)), self.log_ep + logelr)
        cdf = np.ones(N)
        for k in range(N - 2, -1, -1):
            cdf[k] = cdf[k + 1] / fit.factors[k] if fit.factors[k] > 0 else cdf[k + 1]
        beta = np.clip(np.log(np.clip(cdf[:-1], 1e-3, 1.0)), -4.9, -1e-3)
        p = (beta + 5.0) / 10.0
        z = np.zeros(self.dim)
        pe = (logelr - LOGELR_LO) / (LOGELR_HI - LOGELR_LO)
        z[I_LOGELR] = math.log(pe / (1.0 - pe))
        z[I_ALPHA] = 0.0 if self.prior == "hierarchical" else alpha
        z[I_BETA] = np.log(p) - np.log1p(-p)
        z[I_A] = math.log(0.01 / 0.99)
        z[I_RHO] = 0.0
        if self.prior == "hierarchical":
            z[I_LOGTAU] = math.log(0.2)
        return z


class CorrelatedChainLadder:
    name = "ccl"

    def __init__(self, n_chains: int = 4, n_warmup: int = 1000, n_draws: int = 1000, max_depth: int = 10,
                 target_accept: float = 0.95, rhat_max: float = 1.05, max_divergent_frac: float = 0.01,
                 seed: int = 20261282, prior: str = "monograph"):
        self.n_chains, self.n_warmup, self.n_draws = n_chains, n_warmup, n_draws
        self.max_depth, self.target_accept = max_depth, target_accept
        self.rhat_max, self.max_divergent_frac = rhat_max, max_divergent_frac
        self.seed, self.prior = seed, prior

    def fit(self, obs: ObservedTriangle) -> dict:
        """Returns u_lr (float32, n_chains * n_draws): U / sum EP with U = sum_{w>=2} C^inc_{w,10}; lat_lr: sum of the
        latest paid of w >= 2 (missing as 0) / sum EP; cl_lr: paid chain-ladder reserve / sum EP (the failure point
        mass); status, note and diagnostics."""
        obs = require_observed(obs)
        t0 = time.perf_counter()
        ep_tot = float(np.sum(obs.ep_net))
        lat = np.nan_to_num(np.asarray(obs.paid_cum)[np.arange(N), LATEST])
        lat_lr = float(lat[1:].sum() / ep_tot)
        cl_lr = float(np.nansum(fit_chain_ladder(obs.paid_cum).ay_reserve) / ep_tot)
        s_total = self.n_chains * self.n_draws
        out = {"u_lr": np.full(s_total, np.nan, dtype=np.float32), "lat_lr": lat_lr, "cl_lr": cl_lr,
               "rhat": np.nan, "ess": np.nan, "n_divergent": -1, "n_max_depth": -1}
        model = CCLModel(obs, self.prior)
        notes = []
        if model.n_excluded:
            notes.append(f"{model.n_excluded} upper cell(s) with case incurred <= 0 left out of the likelihood")

        def failed(msg: str) -> dict:
            out.update(status=STATUS_FAILED, note="; ".join(notes + [msg]), seconds=time.perf_counter() - t0)
            return out

        if model.n_pos < MIN_POSITIVE:
            return failed(f"fewer than {MIN_POSITIVE} positive incurred cells: point mass at the paid CL reserve")
        rng = company_rng(self.seed, self.name, obs)
        start = model.initial_point()
        chains = []
        try:
            for _ in range(self.n_chains):
                crng = np.random.default_rng(rng.integers(2**63))
                q0 = start + crng.uniform(-0.5, 0.5, model.dim)
                chains.append(run_chain(model.logp_grad, q0, crng, self.n_warmup, self.n_draws, self.max_depth,
                                        self.target_accept))
        except FloatingPointError as exc:
            return failed(f"NUTS failed ({exc}): point mass at the paid CL reserve")

        draws = np.concatenate([ch.draws for ch in chains])
        _, alpha, _, sigma2, rho = model.constrained(draws)
        s10 = np.sqrt(sigma2[:, N - 1])
        zz = rng.standard_normal((len(draws), N))
        known = bool(model.use[0, N - 1])
        eps = (model.y[0, N - 1] - alpha[:, 0]) if known else s10 * zz[:, 0]
        u = np.zeros(len(draws))
        with np.errstate(over="ignore", invalid="ignore"):
            for w in range(1, N):
                e = s10 * zz[:, w]
                u += np.exp(alpha[:, w] + rho * eps + e)
                eps = e
            # E[U | theta] for the diagnostics
            v = sigma2[:, N - 1]
            first = (alpha[:, 1] + rho * (model.y[0, N - 1] - alpha[:, 0]) + 0.5 * v) if known else \
                (alpha[:, 1] + 0.5 * v * (1 + rho**2))
            cond = np.exp(first) + np.exp(alpha[:, 2:] + 0.5 * (v * (1 + rho**2))[:, None]).sum(axis=1)
            u_lr = (u / ep_tot).astype(np.float32)
        finite = np.isfinite(u_lr)
        if finite.mean() < 0.5:
            return failed(f"only {int(finite.sum())} finite predictive draws: point mass at the paid CL reserve")
        per_chain = (cond / ep_tot).reshape(self.n_chains, self.n_draws)
        rhat, n_eff = split_rhat(per_chain), ess(per_chain)
        n_div = sum(ch.n_divergent for ch in chains)
        n_maxd = sum(ch.n_max_depth for ch in chains)
        warn = []
        if not finite.all():
            warn.append(f"{int((~finite).sum())} non-finite predictive draws dropped")
        if not rhat <= self.rhat_max:
            warn.append(f"R-hat {rhat:.3f} > {self.rhat_max}")
        if n_div > self.max_divergent_frac * len(draws):
            warn.append(f"{n_div} divergent transitions")
        diag = (f"rhat={rhat:.3f}; ess={n_eff:.0f}; divergent={n_div}; max_depth_hits={n_maxd}; "
                f"step={np.mean([ch.step_size for ch in chains]):.3g}; "
                f"leapfrog={np.mean([ch.mean_leapfrog for ch in chains]):.1f}")
        out.update(u_lr=u_lr, status=STATUS_WARNING if warn else STATUS_OK, note="; ".join(notes + warn + [diag]),
                   rhat=float(rhat), ess=float(n_eff), n_divergent=int(n_div), n_max_depth=int(n_maxd),
                   seconds=time.perf_counter() - t0)
        return out


def reserve_draws_lr(u_lr: np.ndarray, lat_lr: float, k: float) -> np.ndarray:
    """r_total draws (by sum EP) of version (a) (k = 1) or (b) (k = k_line); non-finite draws dropped."""
    u = np.asarray(u_lr, dtype=np.float64)
    u = u[np.isfinite(u)]
    return k * u - lat_lr
