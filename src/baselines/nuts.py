"""No-U-Turn Sampler for small models with an analytic gradient (NumPy, one chain at a time).

The transition is the multinomial NUTS used by Stan (Hoffman & Gelman 2014; Betancourt 2017,
"A Conceptual Introduction to Hamiltonian Monte Carlo", appendix A): trajectories double in
a random direction, states are drawn with biased progressive sampling across subtrees and
uniform progressive sampling within them, and the generalised no-U-turn criterion is checked
on every subtree and across every merge (including the extra checks between neighbouring
subtrees). A leapfrog step whose energy error exceeds 1000 is a divergence and ends the
trajectory.

Warm-up follows Stan's defaults: an initial step size found by doubling/halving, dual
averaging of log step size towards a mean acceptance statistic of 0.8 (gamma 0.05, kappa
0.75, t0 10), and an inverse metric estimated in expanding windows (initial buffer 75, first
window 25, terminal buffer 50 for 1000 warm-up iterations), regularised as
(n / (n + 5)) Sigma + 1e-3 (5 / (n + 5)) I. The metric is dense (Stan's ``dense_e``) by
default, so linear posterior correlations do not lengthen trajectories, or diagonal.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Callable

import numpy as np
from scipy.special import ndtri

MAX_DELTA_H = 1000.0
LOG_08 = math.log(0.8)

LogpGrad = Callable[[np.ndarray], tuple[float, np.ndarray]]


@dataclasses.dataclass
class _State:
    q: np.ndarray
    p: np.ndarray
    logp: float
    grad: np.ndarray


@dataclasses.dataclass
class ChainResult:
    draws: np.ndarray  # (n_draws, D)
    step_size: float
    inv_metric: np.ndarray  # (D,) diagonal or (D, D) dense
    n_divergent: int
    n_max_depth: int
    divergent: np.ndarray  # (n_draws,) bool, transition that produced the draw diverged
    mean_accept: float
    mean_leapfrog: float


def _criterion(p_sharp_minus: np.ndarray, p_sharp_plus: np.ndarray, rho: np.ndarray) -> bool:
    return float(p_sharp_plus @ rho) > 0.0 and float(p_sharp_minus @ rho) > 0.0


class _Nuts:
    def __init__(self, f: LogpGrad, dim: int, rng: np.random.Generator, max_depth: int, dense: bool):
        self.f, self.dim, self.rng, self.max_depth, self.dense = f, dim, rng, max_depth, dense
        self.set_metric(np.eye(dim) if dense else np.ones(dim))
        self.eps = 1.0

    def set_metric(self, inv_m: np.ndarray) -> None:
        self.inv_m = inv_m
        if self.dense:  # momentum ~ N(0, inv_m^-1): p = L^-T z with inv_m = L L^T
            self._l_inv_t = np.linalg.inv(np.linalg.cholesky(inv_m)).T

    def _velocity(self, p: np.ndarray) -> np.ndarray:
        return self.inv_m @ p if self.dense else self.inv_m * p

    # --- Hamiltonian dynamics ---
    def _hamiltonian(self, s: _State) -> float:
        h = -s.logp + 0.5 * float(s.p @ self._velocity(s.p))
        return h if math.isfinite(h) else math.inf

    def _leapfrog(self, s: _State, eps: float) -> _State:
        p = s.p + 0.5 * eps * s.grad
        q = s.q + eps * self._velocity(p)
        logp, grad = self.f(q)
        if not (math.isfinite(logp) and np.all(np.isfinite(grad))):
            return _State(q, p, -math.inf, np.zeros_like(q))
        return _State(q, p + 0.5 * eps * grad, logp, grad)

    def _momentum(self) -> np.ndarray:
        z = self.rng.standard_normal(self.dim)
        return self._l_inv_t @ z if self.dense else z / np.sqrt(self.inv_m)

    # --- tree building ---
    def _build(self, s: _State, depth: int, eps: float, h0: float):
        """Returns (valid, end_state, proposal, log_sum_weight, rho, p_beg, p_sharp_beg, p_end, p_sharp_end)."""
        if depth == 0:
            s1 = self._leapfrog(s, eps)
            self._n_leapfrog += 1
            dh = self._hamiltonian(s1) - h0
            self._sum_metro += 1.0 if dh <= 0 else math.exp(-dh)
            if dh > MAX_DELTA_H:
                self._divergent = True
                return (False,) + (None,) * 8
            ps = self._velocity(s1.p)
            return True, s1, s1, -dh, s1.p.copy(), s1.p, ps, s1.p, ps
        ok, s_mid, z1, lsw1, rho1, p_beg, ps_beg, p1_end, ps1_end = self._build(s, depth - 1, eps, h0)
        if not ok:
            return (False,) + (None,) * 8
        ok, s_end, z2, lsw2, rho2, p2_beg, ps2_beg, p_end, ps_end = self._build(s_mid, depth - 1, eps, h0)
        if not ok:
            return (False,) + (None,) * 8
        lsw = float(np.logaddexp(lsw1, lsw2))
        z = z2 if math.log(self.rng.random()) < lsw2 - lsw else z1
        rho = rho1 + rho2
        persist = (_criterion(ps_beg, ps_end, rho)
                   and _criterion(ps_beg, ps2_beg, rho1 + p2_beg)
                   and _criterion(ps1_end, ps_end, rho2 + p1_end))
        return persist, s_end, z, lsw, rho, p_beg, ps_beg, p_end, ps_end

    def transition(self, s0: _State):
        p0 = self._momentum()
        s0 = _State(s0.q, p0, s0.logp, s0.grad)
        h0 = self._hamiltonian(s0)
        s_fwd = s_bck = sample = s0
        ps0 = self._velocity(p0)
        p_fwd, ps_fwd, p_bck, ps_bck = p0, ps0, p0, ps0  # momenta at the two ends of the trajectory
        rho = p0.copy()
        lsw = 0.0
        self._n_leapfrog, self._sum_metro, self._divergent = 0, 0.0, False
        depth = 0
        while depth < self.max_depth:
            if self.rng.random() > 0.5:
                ok, end, prop, lsw_new, rho_new, p_nb, ps_nb, p_ne, ps_ne = self._build(s_fwd, depth, self.eps, h0)
                if not ok:
                    break
                s_fwd = end
                persist = (_criterion(ps_bck, ps_ne, rho + rho_new)
                           and _criterion(ps_bck, ps_nb, rho + p_nb)
                           and _criterion(ps_fwd, ps_ne, rho_new + p_fwd))
                p_fwd, ps_fwd = p_ne, ps_ne
            else:
                ok, end, prop, lsw_new, rho_new, p_nb, ps_nb, p_ne, ps_ne = self._build(s_bck, depth, -self.eps, h0)
                if not ok:
                    break
                s_bck = end
                persist = (_criterion(ps_ne, ps_fwd, rho + rho_new)
                           and _criterion(ps_nb, ps_fwd, rho + p_nb)
                           and _criterion(ps_ne, ps_bck, rho_new + p_bck))
                p_bck, ps_bck = p_ne, ps_ne
            depth += 1
            if lsw_new > lsw or math.log(self.rng.random()) < lsw_new - lsw:
                sample = prop
            lsw = float(np.logaddexp(lsw, lsw_new))
            rho = rho + rho_new
            if not persist:
                break
        accept = self._sum_metro / max(self._n_leapfrog, 1)
        return sample, accept, depth, self._divergent, self._n_leapfrog

    def init_stepsize(self, s: _State) -> None:
        def delta_h() -> float:
            s0 = _State(s.q, self._momentum(), s.logp, s.grad)
            return self._hamiltonian(s0) - self._hamiltonian(self._leapfrog(s0, self.eps))

        direction = 1 if delta_h() > LOG_08 else -1
        for _ in range(100):
            d = delta_h()
            if (direction == 1 and not d > LOG_08) or (direction == -1 and not d < LOG_08):
                break
            self.eps = self.eps * 2.0 if direction == 1 else self.eps * 0.5
            if self.eps > 1e7 or self.eps < 1e-12:
                raise FloatingPointError("NUTS step-size search failed")


def warmup_schedule(n_warmup: int, init_buffer: int = 75, term_buffer: int = 50,
                    base_window: int = 25) -> tuple[int, list[int]]:
    """Stan's windowed adaptation: (first iteration of the first window, iterations at which
    the metric is updated)."""
    if n_warmup < 20:
        return 0, []
    if init_buffer + base_window + term_buffer > n_warmup:  # Stan's rescaling for short warm-ups
        init_buffer, term_buffer = int(0.15 * n_warmup), int(0.1 * n_warmup)
        base_window = n_warmup - init_buffer - term_buffer
    last = n_warmup - term_buffer - 1
    ends, size, nxt = [], base_window, init_buffer + base_window - 1
    while True:
        ends.append(nxt)
        if nxt == last:
            return init_buffer, ends
        size *= 2
        nxt = nxt + size
        if nxt != last and nxt + 2 * size >= n_warmup - term_buffer:
            nxt = last


def run_chain(f: LogpGrad, q0: np.ndarray, rng: np.random.Generator, n_warmup: int = 1000, n_draws: int = 1000,
              max_depth: int = 10, target_accept: float = 0.8, dense: bool = True) -> ChainResult:
    dim = len(q0)
    nuts = _Nuts(f, dim, rng, max_depth, dense)
    logp, grad = f(q0)
    if not math.isfinite(logp):
        raise FloatingPointError("NUTS initial point has zero density")
    s = _State(np.asarray(q0, dtype=np.float64), np.zeros(dim), logp, grad)
    nuts.init_stepsize(s)

    gamma, kappa, t0 = 0.05, 0.75, 10.0
    mu, counter, s_bar, x_bar = math.log(10 * nuts.eps), 0, 0.0, 0.0
    window_start, ends = warmup_schedule(n_warmup)
    buf: list[np.ndarray] = []
    for it in range(n_warmup):
        s, acc, _, _, _ = nuts.transition(s)
        counter += 1
        eta = 1.0 / (counter + t0)
        s_bar = (1 - eta) * s_bar + eta * (target_accept - min(acc, 1.0))
        x = mu - s_bar * math.sqrt(counter) / gamma
        x_eta = counter ** (-kappa)
        x_bar = (1 - x_eta) * x_bar + x_eta * x
        nuts.eps = math.exp(x)
        if ends and window_start <= it <= ends[-1]:
            buf.append(s.q)
            if it in ends:
                n, x = len(buf), np.asarray(buf)
                if dense:
                    nuts.set_metric((n / (n + 5.0)) * np.cov(x, rowvar=False) + 1e-3 * (5.0 / (n + 5.0)) * np.eye(dim))
                else:
                    nuts.set_metric((n / (n + 5.0)) * np.var(x, axis=0, ddof=1) + 1e-3 * (5.0 / (n + 5.0)))
                buf = []
                nuts.init_stepsize(s)
                mu, counter, s_bar, x_bar = math.log(10 * nuts.eps), 0, 0.0, 0.0
    if n_warmup:
        nuts.eps = math.exp(x_bar)

    draws = np.empty((n_draws, dim))
    div_mask = np.zeros(n_draws, dtype=bool)
    n_maxd = 0
    acc_sum = leap_sum = 0.0
    for k in range(n_draws):
        s, acc, depth, div, n_leap = nuts.transition(s)
        draws[k] = s.q
        div_mask[k] = div
        n_maxd += int(depth >= max_depth)
        acc_sum += acc
        leap_sum += n_leap
    return ChainResult(draws, nuts.eps, nuts.inv_m.copy(), int(div_mask.sum()), n_maxd, div_mask,
                       acc_sum / max(n_draws, 1), leap_sum / max(n_draws, 1))


# ---------------------------------------------------------------- diagnostics (Vehtari et al. 2021)
def _split(chains: np.ndarray) -> np.ndarray:
    c, t = chains.shape
    h = t // 2
    return np.concatenate([chains[:, :h], chains[:, t - h:]], axis=0)


def _rank_normalise(x: np.ndarray) -> np.ndarray:
    flat = x.ravel()
    ranks = np.empty(flat.size)
    order = np.argsort(flat, kind="mergesort")
    ranks[order] = np.arange(1, flat.size + 1)
    # average ranks of ties
    _, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    return ndtri((ranks - 0.375) / (flat.size + 0.25)).reshape(x.shape)


def _rhat_basic(x: np.ndarray) -> float:
    m, n = x.shape
    w = x.var(axis=1, ddof=1).mean()
    if not w > 0:
        return 1.0 if np.ptp(x) == 0 else math.inf
    b = n * x.mean(axis=1).var(ddof=1)
    return float(math.sqrt(((n - 1) / n * w + b / n) / w))


def split_rhat(chains: np.ndarray) -> float:
    """Rank-normalised split R-hat, max of bulk and folded (tail) versions; chains (C, T)."""
    chains = np.asarray(chains, dtype=np.float64)
    if not np.all(np.isfinite(chains)):
        return math.nan
    sp = _split(chains)
    bulk = _rhat_basic(_rank_normalise(sp))
    tail = _rhat_basic(_rank_normalise(np.abs(sp - np.median(sp))))
    return max(bulk, tail)


def _autocov(x: np.ndarray) -> np.ndarray:
    n = x.size
    size = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x - x.mean(), size)
    return np.fft.irfft(f * np.conj(f), size)[:n] / n


def ess(chains: np.ndarray) -> float:
    """Bulk effective sample size (rank-normalised split chains, Geyer initial monotone sequence)."""
    chains = np.asarray(chains, dtype=np.float64)
    if not np.all(np.isfinite(chains)):
        return math.nan
    x = _rank_normalise(_split(chains))
    m, n = x.shape
    if n < 4:
        return math.nan
    acov = np.stack([_autocov(row) for row in x])
    w = acov[:, 0].mean() * n / (n - 1)
    var_plus = w * (n - 1) / n + (x.mean(axis=1).var(ddof=1) if m > 1 else 0.0)
    if not var_plus > 0:
        return float(m * n)
    rho = 1.0 - (w - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    pairs = []
    t = 0
    while t + 1 < n:
        pt = rho[t] + rho[t + 1]
        if pt <= 0:
            break
        pairs.append(min(pt, pairs[-1]) if pairs else pt)
        t += 2
    tau = -1.0 + 2.0 * float(np.sum(pairs)) if pairs else 1.0
    tau = max(tau, 1.0 / math.log10(m * n))
    return float(m * n / tau)
