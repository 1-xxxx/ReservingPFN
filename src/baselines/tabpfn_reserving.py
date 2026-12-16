"""Generic TabPFN as a zero-shot reserving benchmark (post hoc benchmark A3, docs/paper_benchmarks_plan.md §5).

Feature construction only reads :class:`~src.data.schedule_p.ObservedTriangle` objects (upper triangle and premiums),
so it cannot see a lower triangle. The ``tabpfn`` package is imported lazily: it lives in a separate environment
(requirements/benchmarks.txt), the feature code and its tests run in the main environment.

F-A (within-triangle): rows = upper cells with finite incremental paid, target = incremental paid / EP_i; queries = the
45 lower cells; r_total = sum_lower EP_i x_ij / sum EP.
F-B (across triangles): one row per triangle, target = r_total; context = the validation triangles.
"""
from __future__ import annotations

import numpy as np

from src.data.schedule_p import LOWER_MASK, UPPER_INDEX, UPPER_MASK, ObservedTriangle, incurred_cum

LINES = ("ppauto", "comauto", "wkcomp", "medmal", "othliab", "prodliab")
VINTAGES = ("cas_1988_1997", "cas_1998_2007")
FA_SETS = ("base", "ay")
FB_SETS = ("full", "diag")
LATEST = 9 - np.arange(10)  # 0-based latest observed lag of accident year i
LOWER_INDEX = np.argwhere(LOWER_MASK)  # (45, 2), ordered by i then j
WEIGHTS_FILE = "tabpfn-v2-regressor.ckpt"
WEIGHTS_SHA256 = "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736"


def _check(obs) -> ObservedTriangle:
    if not isinstance(obs, ObservedTriangle):
        raise TypeError("TabPFN features accept only ObservedTriangle inputs")
    return obs


def _ay_known(obs: ObservedTriangle) -> np.ndarray:
    """(10, 3): latest cumulative paid LR, latest case-incurred LR, case-reserve LR of each accident year."""
    ep = np.asarray(obs.ep_net, float)
    rows = np.arange(10)
    paid = np.asarray(obs.paid_cum, float)[rows, LATEST] / ep
    inc = incurred_cum(obs, "case")[rows, LATEST] / ep
    return np.stack([paid, inc, inc - paid], axis=1)


def fa_frames(obs: ObservedTriangle, feature_set: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """X_train (n, f), y_train (n,), X_query (45, f), weight of each query cell EP_i / sum EP (45,)."""
    obs = _check(obs)
    if feature_set not in FA_SETS:
        raise ValueError(f"feature_set must be one of {FA_SETS}")
    ep = np.asarray(obs.ep_net, float)
    cum = np.asarray(obs.paid_cum, float)
    inc = cum.copy()
    inc[:, 1:] = cum[:, 1:] - cum[:, :-1]
    lr = inc / ep[:, None]
    rel = np.log(ep / ep.mean())
    ay = _ay_known(obs)

    def feats(idx: np.ndarray) -> np.ndarray:
        i, j = idx[:, 0], idx[:, 1]
        base = np.stack([i + 1.0, j + 1.0, i + j + 2.0, rel[i]], axis=1)
        return base if feature_set == "base" else np.concatenate([base, ay[i]], axis=1)

    up = UPPER_INDEX[np.isfinite(lr[UPPER_INDEX[:, 0], UPPER_INDEX[:, 1]])]
    y = lr[up[:, 0], up[:, 1]]
    w = ep[LOWER_INDEX[:, 0]] / ep.sum()
    return feats(up), y, feats(LOWER_INDEX), w


def fb_row(obs: ObservedTriangle, feature_set: str) -> np.ndarray:
    """One feature row; the last two columns are the categorical line and data period codes."""
    obs = _check(obs)
    if feature_set not in FB_SETS:
        raise ValueError(f"feature_set must be one of {FB_SETS}")
    ep = np.asarray(obs.ep_net, float)
    rel = np.log(ep / ep.mean())
    cat = np.array([LINES.index(obs.line), VINTAGES.index(obs.vintage)], dtype=float)
    if feature_set == "full":
        paid = (np.asarray(obs.paid_cum, float) / ep[:, None])[UPPER_MASK]
        inc = (incurred_cum(obs, "case") / ep[:, None])[UPPER_MASK]
        body = np.concatenate([paid, inc])
    else:
        ay = _ay_known(obs)
        body = np.concatenate([ay[:, 0], ay[:, 1]])
    return np.concatenate([body, rel, cat])


def fb_categorical(feature_set: str) -> list[int]:
    n = (55 + 55 if feature_set == "full" else 20) + 10
    return [n, n + 1]


def quantile_levels(k: int = 1000) -> np.ndarray:
    return (np.arange(k) + 0.5) / k


def fa_total(q: np.ndarray, w: np.ndarray, rng: np.random.Generator | None) -> np.ndarray:
    """r_total draws from the per-cell quantiles q (K, 45): independent cells (each column in its own random
    permutation, rng given) or comonotone (rng None: quantiles added level by level)."""
    q = np.asarray(q, float)
    if rng is not None:
        q = np.stack([q[rng.permutation(len(q)), c] for c in range(q.shape[1])], axis=1)
    return q @ w


def make_regressor(n_estimators: int, seed: int, categorical: list[int] | None = None):
    from tabpfn import TabPFNRegressor  # noqa: PLC0415  (separate environment)
    from tabpfn.constants import ModelVersion  # noqa: PLC0415

    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V2, n_estimators=n_estimators, device="cpu", random_state=seed,
        categorical_features_indices=categorical)


def predict_quantiles(reg, x: np.ndarray, k: int = 1000) -> np.ndarray:
    """(K, n) quantiles of each query row's predictive distribution at levels (k - 0.5) / K."""
    q = np.asarray(reg.predict(x, output_type="quantiles", quantiles=list(quantile_levels(k))), dtype=np.float64)
    if q.shape != (k, len(x)) or not np.all(np.isfinite(q)):
        raise FloatingPointError("TabPFN returned non-finite or misshaped quantiles")
    return q
