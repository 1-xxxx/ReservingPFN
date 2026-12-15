"""Riemann ("bar") distribution with half-normal tails, one border set per query.

K buckets per query. Bucket 0 is the left tail (-inf, e_0], buckets 1..K-2 are the finite
intervals [e_{k-1}, e_k), bucket K-1 is the right tail [e_{K-2}, +inf). Edges e (K-1 per
query) and the two tail scales are fixed from the synthetic prior (scripts/build_borders.py);
the network only outputs the K logits. Inside a finite bucket the density is uniform; a tail
bucket carries a half-normal density with that bucket's probability.

Everything is exact: NLL, density, CDF, quantiles, mean, CRPS and pinball loss are closed form
(no sampling). Negative values always have positive density (left tail to -inf; rule R6).

docs/phase3_model_design.md section 4.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

_LOG2 = math.log(2.0)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_PHI0 = 1.0 / math.sqrt(2.0 * math.pi)
_I2 = (math.sqrt(2.0) - 1.0) / (2.0 * math.sqrt(math.pi))  # int_0^inf Q(u)^2 du, Q = normal upper tail


def _q(u: Tensor) -> Tensor:  # standard normal upper tail probability
    return 0.5 * torch.erfc(u / math.sqrt(2.0))


def _phi(u: Tensor) -> Tensor:
    return torch.exp(-0.5 * u * u) * _PHI0


class BarDistribution(torch.nn.Module):
    """Per-query bar distribution. ``edges``: (Q, K-1) strictly increasing; ``tail_scale``: (Q, 2)
    half-normal scales of the left and right tail. Inputs ``logits``: (..., Q, K); ``y``: (..., Q)."""

    def __init__(self, edges: Tensor, tail_scale: Tensor):
        super().__init__()
        edges = torch.as_tensor(edges, dtype=torch.float32)
        tail_scale = torch.as_tensor(tail_scale, dtype=torch.float32)
        if edges.ndim != 2 or tail_scale.shape != (edges.shape[0], 2):
            raise ValueError("edges must be (Q, K-1) and tail_scale (Q, 2)")
        if not torch.all(torch.diff(edges, dim=1) > 0):
            raise ValueError("edges must be strictly increasing")
        if not torch.all(tail_scale > 0):
            raise ValueError("tail scales must be positive")
        self.register_buffer("edges", edges)
        self.register_buffer("tail_scale", tail_scale)

    @property
    def n_queries(self) -> int:
        return self.edges.shape[0]

    @property
    def n_buckets(self) -> int:
        return self.edges.shape[1] + 1

    # ---- helpers -----------------------------------------------------------------------------

    def _check(self, logits: Tensor) -> None:
        if logits.shape[-2:] != (self.n_queries, self.n_buckets):
            raise ValueError(f"logits must end in ({self.n_queries}, {self.n_buckets}), got {tuple(logits.shape)}")

    def _bucket(self, y: Tensor) -> Tensor:
        """Bucket index of y: 0 = left tail, K-1 = right tail."""
        e = self.edges.expand(*y.shape[:-1], *self.edges.shape).contiguous()
        return torch.searchsorted(e, y.unsqueeze(-1).contiguous(), right=True).squeeze(-1)

    def probs(self, logits: Tensor) -> Tensor:
        self._check(logits)
        return torch.softmax(logits, dim=-1)

    # ---- likelihood --------------------------------------------------------------------------

    def log_density(self, logits: Tensor, y: Tensor) -> Tensor:
        self._check(logits)
        logp = torch.log_softmax(logits, dim=-1)
        k = self._bucket(y)
        lp_k = torch.gather(logp, -1, k.unsqueeze(-1)).squeeze(-1)
        e, s = self.edges, self.tail_scale
        kk = k.clamp(1, self.n_buckets - 2)
        lo = torch.gather(e.expand(*y.shape[:-1], *e.shape), -1, (kk - 1).unsqueeze(-1)).squeeze(-1)
        hi = torch.gather(e.expand(*y.shape[:-1], *e.shape), -1, kk.unsqueeze(-1)).squeeze(-1)
        log_w = -torch.log(hi - lo)
        sl, sr = s[:, 0], s[:, 1]
        xl = (e[:, 0] - y).clamp_min(0.0)
        xr = (y - e[:, -1]).clamp_min(0.0)
        log_left = _LOG2 - torch.log(sl) - _HALF_LOG_2PI - 0.5 * (xl / sl) ** 2
        log_right = _LOG2 - torch.log(sr) - _HALF_LOG_2PI - 0.5 * (xr / sr) ** 2
        within = torch.where(k == 0, log_left, torch.where(k == self.n_buckets - 1, log_right, log_w))
        return lp_k + within

    def nll(self, logits: Tensor, y: Tensor) -> Tensor:
        return -self.log_density(logits, y)

    # ---- distribution functions --------------------------------------------------------------

    def cdf(self, logits: Tensor, y: Tensor) -> Tensor:
        p = self.probs(logits)
        cum = torch.cumsum(p, dim=-1)
        before = cum - p  # probability of all buckets before k
        k = self._bucket(y)
        e, s = self.edges, self.tail_scale
        kk = k.clamp(1, self.n_buckets - 2)
        ee = e.expand(*y.shape[:-1], *e.shape)
        lo = torch.gather(ee, -1, (kk - 1).unsqueeze(-1)).squeeze(-1)
        hi = torch.gather(ee, -1, kk.unsqueeze(-1)).squeeze(-1)
        pk = torch.gather(p, -1, k.unsqueeze(-1)).squeeze(-1)
        bk = torch.gather(before, -1, k.unsqueeze(-1)).squeeze(-1)
        mid = bk + pk * ((y - lo) / (hi - lo)).clamp(0.0, 1.0)
        left = p[..., 0] * 2.0 * _q((e[:, 0] - y).clamp_min(0.0) / s[:, 0])
        right = 1.0 - p[..., -1] * 2.0 * _q((y - e[:, -1]).clamp_min(0.0) / s[:, 1])
        return torch.where(k == 0, left, torch.where(k == self.n_buckets - 1, right, mid))

    def quantile(self, logits: Tensor, q: float | Tensor) -> Tensor:
        """Quantile(s) at level q in (0, 1); returns (..., Q)."""
        p = self.probs(logits)
        q = torch.as_tensor(q, dtype=p.dtype, device=p.device)
        shape = torch.broadcast_shapes(q.shape, p.shape[:-1])
        p = p.expand(*shape, p.shape[-1])
        q = q.expand(shape)
        cum = torch.cumsum(p, dim=-1)
        k = torch.searchsorted(cum.contiguous(), q.unsqueeze(-1).contiguous()).squeeze(-1).clamp(0, self.n_buckets - 1)
        e, s = self.edges, self.tail_scale
        ee = e.expand(*q.shape[:-1], *e.shape)
        kk = k.clamp(1, self.n_buckets - 2)
        lo = torch.gather(ee, -1, (kk - 1).unsqueeze(-1)).squeeze(-1)
        hi = torch.gather(ee, -1, kk.unsqueeze(-1)).squeeze(-1)
        pk = torch.gather(p, -1, k.unsqueeze(-1)).squeeze(-1)
        bk = torch.gather(cum - p, -1, k.unsqueeze(-1)).squeeze(-1)
        mid = lo + (hi - lo) * ((q - bk) / pk.clamp_min(1e-30)).clamp(0.0, 1.0)
        p0, pK = p[..., 0].clamp_min(1e-30), p[..., -1].clamp_min(1e-30)
        tiny = 1e-7
        # left: p0 * 2 Q(x / s) = q  ->  x = s * Qinv(q / (2 p0))
        ul = (1.0 - 2.0 * (q / (2.0 * p0)).clamp(tiny, 0.5)).clamp(-1 + tiny, 1 - tiny)
        left = e[:, 0] - s[:, 0] * math.sqrt(2.0) * torch.erfinv(ul).clamp_min(0.0)
        ur = (1.0 - 2.0 * ((1.0 - q) / (2.0 * pK)).clamp(tiny, 0.5)).clamp(-1 + tiny, 1 - tiny)
        right = e[:, -1] + s[:, 1] * math.sqrt(2.0) * torch.erfinv(ur).clamp_min(0.0)
        return torch.where(k == 0, left, torch.where(k == self.n_buckets - 1, right, mid))

    def mean(self, logits: Tensor) -> Tensor:
        p = self.probs(logits)
        e, s = self.edges, self.tail_scale
        mids = 0.5 * (e[:, 1:] + e[:, :-1])  # (Q, K-2)
        m = (p[..., 1:-1] * mids).sum(-1)
        c = math.sqrt(2.0 / math.pi)
        return m + p[..., 0] * (e[:, 0] - s[:, 0] * c) + p[..., -1] * (e[:, -1] + s[:, 1] * c)

    def crps(self, logits: Tensor, y: Tensor) -> Tensor:
        """Exact CRPS = integral of (F(x) - 1{x >= y})^2 dx."""
        p = self.probs(logits)
        e, s = self.edges, self.tail_scale
        before = torch.cumsum(p, dim=-1) - p
        # finite buckets 1..K-2: F(x) = A + slope (x - lo) on [lo, hi]
        lo, hi = e[:, :-1], e[:, 1:]
        a = before[..., 1:-1]
        slope = p[..., 1:-1] / (hi - lo)
        yy = y.unsqueeze(-1)
        m = torch.minimum(torch.maximum(yy, lo), hi)  # split point inside each bucket

        def j(c, sl, length):  # int_0^L (c + sl t)^2 dt
            return c * c * length + c * sl * length * length + sl * sl * length ** 3 / 3.0

        l1 = m - lo
        l2 = hi - m
        finite = j(a, slope, l1) + j(a + slope * l1 - 1.0, slope, l2)
        total = finite.sum(-1)
        # left tail: F = 2 p0 Q(t / s), t = e0 - x >= 0
        p0, sl_ = p[..., 0], s[:, 0]
        ty = (e[:, 0] - y).clamp_min(0.0)
        tl = ty / sl_
        left = 4.0 * p0 * p0 * sl_ * _I2 - 4.0 * p0 * sl_ * (tl * _q(tl) + _PHI0 - _phi(tl)) + ty
        # right tail: 1 - F = 2 pK Q(t / s), t = x - e_last >= 0
        pk, sr_ = p[..., -1], s[:, 1]
        ty2 = (y - e[:, -1]).clamp_min(0.0)
        tr = ty2 / sr_
        right = 4.0 * pk * pk * sr_ * _I2 - 4.0 * pk * sr_ * (tr * _q(tr) + _PHI0 - _phi(tr)) + ty2
        return total + left + right

    def pinball(self, logits: Tensor, y: Tensor, q: float) -> Tensor:
        qhat = self.quantile(logits, q)
        return (y - qhat) * (q - (y < qhat).to(y.dtype))

    def sample(self, logits: Tensor, n: int, generator: torch.Generator | None = None) -> Tensor:
        """n draws per distribution by inverse CDF; returns (n, ..., Q). For tests and diagnostics."""
        u = torch.rand((n, *logits.shape[:-1]), generator=generator, dtype=logits.dtype, device=logits.device)
        return self.quantile(logits, u.clamp(1e-7, 1 - 1e-7))


# ---- border construction from prior samples ---------------------------------------------------


def quantile_levels(n_central: int, n_tail: int, tail_min: float = 1e-4, central: float = 0.005) -> np.ndarray:
    """Probability levels: uniform on [central, 1 - central], n_tail log-spaced levels on each side
    down to tail_min / up to 1 - tail_min."""
    mid = np.linspace(central, 1.0 - central, n_central)
    tail = np.geomspace(tail_min, central, n_tail + 1)[:-1]
    return np.concatenate([tail, mid, 1.0 - tail[::-1]])


def edges_from_samples(y: np.ndarray, n_edges: int, zero_halfwidth: float = 5e-4, min_neg_buckets: int = 5,
                       n_tail: int = 10, tail_min: float = 1e-4, min_width: float = 1e-6) -> np.ndarray:
    """Strictly increasing edges (exactly ``n_edges``) for one query from prior draws ``y``:
    quantile edges (dense in the tails), a fixed bucket [-zero_halfwidth, zero_halfwidth] for the
    exact zeros, and at least ``min_neg_buckets`` finite buckets below zero."""
    y = np.asarray(y, dtype=np.float64)
    n_central = n_edges - 2 * n_tail
    e = np.quantile(y, quantile_levels(n_central, n_tail, tail_min))
    e = e[(e <= -zero_halfwidth) | (e >= zero_halfwidth)]
    e = np.unique(np.concatenate([e, [-zero_halfwidth, zero_halfwidth]]))
    # forced negative resolution: finite buckets entirely below zero end at -zero_halfwidth
    neg = e[e <= -zero_halfwidth]
    if len(neg) - 1 < min_neg_buckets:
        lo = min(neg.min(), -zero_halfwidth * (1 + min_neg_buckets), float(np.quantile(y, tail_min)))
        e = np.unique(np.concatenate([e[e > -zero_halfwidth], np.linspace(lo, -zero_halfwidth, min_neg_buckets + 1)]))
    # drop edges closer than min_width
    keep = [e[0]]
    for v in e[1:]:
        if v - keep[-1] >= min_width:
            keep.append(v)
    e = np.array(keep)
    protected = {-zero_halfwidth, zero_halfwidth, e[0], e[-1]}
    # adjust to exactly n_edges: split the widest finite bucket, or merge the narrowest pair
    while len(e) < n_edges:
        w = np.diff(e)
        k = int(np.argmax(w))
        e = np.insert(e, k + 1, 0.5 * (e[k] + e[k + 1]))
    while len(e) > n_edges:
        w = np.diff(e)
        order = np.argsort(w)
        neg_now = int(np.sum(e <= -zero_halfwidth)) - 1
        for k in order:  # remove the right edge of the narrowest bucket unless protected
            cand = k + 1 if e[k + 1] not in protected else k
            if e[cand] in protected or (e[cand] < -zero_halfwidth and neg_now <= min_neg_buckets):
                continue
            e = np.delete(e, cand)
            break
        else:
            raise RuntimeError("cannot reduce edges")
    neg_buckets = int(np.sum(e <= -zero_halfwidth)) - 1
    assert len(e) == n_edges and np.all(np.diff(e) > 0) and neg_buckets >= min_neg_buckets
    return e


def tail_scales(y: np.ndarray, edges: np.ndarray) -> tuple[float, float]:
    """Half-normal maximum-likelihood scales of the prior draws beyond the outermost edges; falls
    back to the adjacent bucket width when fewer than 20 draws exceed an edge."""
    y = np.asarray(y, dtype=np.float64)
    xl = edges[0] - y[y < edges[0]]
    xr = y[y > edges[-1]] - edges[-1]
    sl = float(np.sqrt(np.mean(xl ** 2))) if len(xl) >= 20 else float(edges[1] - edges[0])
    sr = float(np.sqrt(np.mean(xr ** 2))) if len(xr) >= 20 else float(edges[-1] - edges[-2])
    return max(sl, 1e-6), max(sr, 1e-6)
