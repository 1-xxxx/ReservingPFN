"""Bayesian log-normal paid-incurred chain (PIC) model of Merz and Wuthrich (2010, IME 46, 568-579).

Added in Phase 4 at reviewer request (item P0-3), after the test set was opened; see docs/phase4_review_plan.md.

Model (development years j = 0..J, J = 9; accident years i = 0..9), given theta = (Phi_0..Phi_J, Psi_0..Psi_{J-1})
and known variances sigma_j^2, tau_l^2:
    xi_{i,j}  ~ N(Phi_j, sigma_j^2),  zeta_{i,l} ~ N(Psi_l, tau_l^2), all independent
    log P_{i,j} = sum_{l<=j} xi_{i,l}                                  (cumulative paid)
    log I_{i,j} = sum_{l<=J} xi_{i,l} - sum_{n=j}^{J-1} zeta_{i,n},  so I_{i,J} = P_{i,J}  (cumulative case incurred)
    Phi_m ~ N(0, PRIOR_VAR), Psi_n ~ N(0, PRIOR_VAR) independent (vague priors)
Everything is linear and Gaussian, so the posterior of theta and the predictive of log P_{i,J} are computed exactly
by Gaussian conditioning (equivalent to the paper's closed form); predictive draws of the ultimates come from the
joint Gaussian of log P_{.,J}, which is correlated across accident years through theta.

Implementation choices (fixed before any test-set run):
- Amounts are divided by EP_i before taking logs (volume adjustment of xi_{i,0}; link ratios are unchanged).
- Incurred is case incurred (paid + case reserves), the Phase 0 definition. The observed I_{0,J} is not used,
  because real data do not satisfy I_{0,J} = P_{0,J}; P_{0,J} is used.
- Cells with non-positive paid or incurred are treated as missing.
- sigma_j^2, tau_l^2: sample variances of the observed log link ratios (xi_{i,0}: of log(P_{i,0}/EP_i)); where fewer
  than 2 observations exist, Mack's extrapolation min(s_{k-1}^4 / s_{k-2}^2, s_{k-1}^2, s_{k-2}^2); floor 1e-6.
- Failure (like rule R4): fewer than 5 positive paid or 5 positive incurred cells,
  a predictive standard deviation of some log ultimate above 2 (parameters not identified by the data under the
  vague priors), or non-finite results. An accident year without any positive cell is predicted from theta alone. Failed triangles get a point mass at
  the chain-ladder reserve; the status says "failed_pic".
"""
from __future__ import annotations

import numpy as np

from src.data.schedule_p import ObservedTriangle, incurred_cum

J = 9
N_U = 2 * J + 1
PRIOR_VAR = 1e4
VAR_FLOOR = 1e-6
MIN_POSITIVE = 5
MAX_LOG_SD = 2.0  # predictive sd of a log ultimate above this means the parameters are not identified


def _extrapolate(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    v = v.copy()
    for k in range(len(v)):
        if n[k] >= 2 and np.isfinite(v[k]):
            continue
        if k >= 2 and np.isfinite(v[k - 1]) and np.isfinite(v[k - 2]) and v[k - 2] > 0:
            v[k] = min(v[k - 1] ** 2 / v[k - 2], v[k - 1], v[k - 2])
        elif k >= 1 and np.isfinite(v[k - 1]):
            v[k] = v[k - 1]
    return np.maximum(np.nan_to_num(v, nan=np.nanmax(v) if np.isfinite(v).any() else 1.0), VAR_FLOOR)


def _var(x: list[float]) -> tuple[float, int]:
    return (float(np.var(x, ddof=1)) if len(x) >= 2 else np.nan), len(x)


class PICFailure(Exception):
    pass


def fit_predict(obs: ObservedTriangle, n_draws: int = 4000, rng: np.random.Generator | None = None,
                max_log_sd: float = MAX_LOG_SD) -> dict:
    """Returns point reserve (predictive mean, amounts), draws of the total reserve (amounts) and diagnostics.

    max_log_sd: failure threshold on the largest predictive sd of a log ultimate (default: the registered 2.0;
    other values only for the post hoc threshold sensitivity)."""
    rng = rng or np.random.default_rng(0)
    ep = np.asarray(obs.ep_net, float)
    p = np.asarray(obs.paid_cum, float) / ep[:, None]
    inc = np.asarray(incurred_cum(obs, "case"), float) / ep[:, None]
    upper = np.add.outer(np.arange(10), np.arange(10)) <= J
    pos_p = upper & np.isfinite(p) & (p > 0)
    pos_i = upper & np.isfinite(inc) & (inc > 0)
    pos_i[0, J] = False  # I_{0,J} is not used (model sets I_{i,J} = P_{i,J})
    if pos_p.sum() < MIN_POSITIVE or pos_i.sum() < MIN_POSITIVE:
        raise PICFailure("fewer than 5 positive paid or incurred cells")
    lp = np.where(pos_p, np.log(np.where(pos_p, p, 1.0)), np.nan)
    li = np.where(pos_i, np.log(np.where(pos_i, inc, 1.0)), np.nan)

    # variance estimates
    sv, sn = np.full(J + 1, np.nan), np.zeros(J + 1, int)
    sv[0], sn[0] = _var([lp[i, 0] for i in range(10) if pos_p[i, 0]])
    for j in range(1, J + 1):
        sv[j], sn[j] = _var([lp[i, j] - lp[i, j - 1] for i in range(10) if pos_p[i, j] and pos_p[i, j - 1]])
    tv, tn = np.full(J, np.nan), np.zeros(J, int)
    for l in range(J - 1):
        tv[l], tn[l] = _var([li[i, l + 1] - li[i, l] for i in range(10) if pos_i[i, l + 1] and pos_i[i, l]])
    tv[J - 1], tn[J - 1] = _var([lp[0, J] - li[0, J - 1]] if pos_p[0, J] and pos_i[0, J - 1] else [])
    sig2, tau2 = _extrapolate(sv, sn), _extrapolate(tv, tn)
    d = np.concatenate([sig2, tau2])  # (19,) diagonal of D

    # observation rows: log P_{i,j} = sum_{l<=j} xi_l ; log I_{i,j} = sum_l xi_l - sum_{n>=j} zeta_n
    def row_p(j):
        a = np.zeros(N_U)
        a[: j + 1] = 1.0
        return a

    def row_i(j):
        a = np.zeros(N_U)
        a[: J + 1] = 1.0
        a[J + 1 + j: J + 1 + J] = -1.0
        return a

    c = row_p(J)
    lam = np.eye(N_U) / PRIOR_VAR
    eta = np.zeros(N_U)
    per_ay = []
    for i in range(10):
        rows, ys = [], []
        for j in range(10):
            if pos_p[i, j]:
                rows.append(row_p(j))
                ys.append(lp[i, j])
            if j < J and pos_i[i, j]:
                rows.append(row_i(j))
                ys.append(li[i, j])
        if not rows:  # no positive cell: the accident year is predicted from theta alone
            per_ay.append((np.zeros((0, N_U)), np.zeros(0), np.zeros(0)))
            continue
        a, y = np.array(rows), np.array(ys)
        s = a @ (d[:, None] * a.T) + 1e-10 * np.eye(len(y))
        s_inv_a = np.linalg.solve(s, a)
        lam += a.T @ s_inv_a
        eta += s_inv_a.T @ y
        k = np.linalg.solve(s, a @ (d * c))  # S^-1 A D c
        per_ay.append((a, y, k))
    cov = np.linalg.inv(lam)
    cov = 0.5 * (cov + cov.T)
    mean = cov @ eta

    # predictive of log(P_{i,J}/EP_i) = k_i'y_i + (c - A_i'k_i)'theta + eps_i
    rows = range(1, 10)
    off = np.array([per_ay[i][2] @ per_ay[i][1] for i in rows])
    bmat = np.array([c - per_ay[i][0].T @ per_ay[i][2] for i in rows])
    v = np.array([c @ (d * c) - (d * c) @ per_ay[i][0].T @ per_ay[i][2] for i in rows])
    v = np.maximum(v, 0.0)
    mu = off + bmat @ mean
    sm = bmat @ cov @ bmat.T + np.diag(v)
    if not np.all(np.isfinite(sm)) or np.sqrt(np.max(np.diag(sm))) > max_log_sd:
        raise PICFailure(f"predictive log-sd above {max_log_sd:g}: parameters not identified by the data")
    lat = np.array([np.nan_to_num(p[i, J - i]) for i in rows])
    ult_mean = np.exp(mu + 0.5 * np.diag(sm))
    point = float(np.sum(ep[1:] * (ult_mean - lat)))
    z = rng.multivariate_normal(mu, sm + 1e-12 * np.eye(len(mu)), size=n_draws, method="cholesky")
    draws = (np.exp(z) - lat[None, :]) @ ep[1:]
    if not (np.isfinite(point) and np.isfinite(draws).all()):
        raise PICFailure("non-finite prediction")
    return {"point": point, "samples": draws, "sigma2": sig2, "tau2": tau2,
            "max_log_sd": float(np.sqrt(np.max(np.diag(sm))))}
