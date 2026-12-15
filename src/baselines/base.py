"""Common interface of the Phase 1 reserving baselines.

Every baseline receives only :class:`~src.data.schedule_p.ObservedTriangle` objects: the
triangle it predicts and, for methods that learn from other companies (BF prior,
DeepTriangle), the observed triangles of the validation companies. No baseline can reach
a lower triangle, of the target company or of anyone else, so every baseline is
time-consistent: it uses only what was known at the valuation date.

Output contract (:class:`ReservePrediction`), amounts in USD thousands:

* ``ay_point``  (10,)  point estimate of R_i = Paid_{i,10} - Paid_{i,11-i}; R_1 = 0.
* ``point``             point estimate of R_total = sum_i R_i (the method's own estimator).
* ``total_samples`` (S,) draws from the predictive distribution of R_total, used for
  CRPS, quantiles, coverage and interval width.
* ``status``  ``ok`` | ``warning`` (produced as designed, but a convergence diagnostic
  flagged it; counted) | ``fallback`` (a documented fallback was used) | ``failed``
  (no usable distribution; a point mass at ``point`` is returned and counted).
"""

from __future__ import annotations

import dataclasses
import hashlib
import time

import numpy as np

from src.data.schedule_p import N_AY, ObservedTriangle

STATUS_OK = "ok"
STATUS_WARNING = "warning"
STATUS_FALLBACK = "fallback"
STATUS_FAILED = "failed"


@dataclasses.dataclass
class ReservePrediction:
    method: str
    vintage: str
    line: str
    grcode: int
    ay_point: np.ndarray
    point: float
    total_samples: np.ndarray
    status: str = STATUS_OK
    note: str = ""
    seconds: float = float("nan")

    def __post_init__(self) -> None:
        self.ay_point = np.asarray(self.ay_point, dtype=np.float64)
        self.total_samples = np.asarray(self.total_samples, dtype=np.float64).ravel()
        if self.ay_point.shape != (N_AY,):
            raise ValueError("ay_point must have shape (10,)")
        if self.status not in (STATUS_OK, STATUS_WARNING, STATUS_FALLBACK, STATUS_FAILED):
            raise ValueError(f"bad status {self.status!r}")


def require_observed(obs) -> ObservedTriangle:
    if not isinstance(obs, ObservedTriangle):
        raise TypeError("baselines accept only ObservedTriangle inputs (src.data.schedule_p.observe)")
    return obs


def company_rng(global_seed: int, method: str, obs: ObservedTriangle) -> np.random.Generator:
    """Seed that depends only on (seed, method, company): results do not depend on the
    order in which companies are processed or on the number of worker processes."""
    key = f"{method}|{obs.vintage}|{obs.line}|{obs.grcode}".encode()
    digest = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return np.random.default_rng(np.random.SeedSequence([global_seed, digest]))


def point_mass(n: int, value: float) -> np.ndarray:
    return np.full(n, float(value))


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
        return False
