"""Evaluation metrics for reserve forecasts (Phase 1 onwards).

All metrics are per company on the total reserve R_total = sum_i R_i, on the premium-
normalised scale of the Phase 0 contract (amounts divided by sum_{i=1..10} EP_i), so
companies of different size are comparable.

* error      = (R_hat - R) / sum EP                 (signed; "bias" when averaged)
* RRE        = |R_hat - R| / sum EP                 (Relative Reserve Error)
* APE        = |R_hat - R| / |R|                    (MdAPE = median over companies, in %)
* CRPS       = E|X - y| - 0.5 E|X - X'|  on the normalised scale (sample estimator,
               unbiased for E|X - X'|)
* coverage   = 1{y inside the central interval [q_(1-l)/2, q_(1+l)/2]} for l in LEVELS
* width      = interval length / sum EP
* PIT        = P(X < y) + 0.5 P(X = y)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = (0.75, 0.90, 0.95, 0.995)


def crps_from_samples(samples: np.ndarray, y: float) -> float:
    x = np.sort(np.asarray(samples, dtype=np.float64))
    n = x.size
    if n == 0:
        return float("nan")
    term1 = np.mean(np.abs(x - y))
    if n == 1:
        return float(term1)
    i = np.arange(1, n + 1)
    e_xx = 2.0 / (n * (n - 1)) * np.sum((2 * i - n - 1) * x)
    return float(term1 - 0.5 * e_xx)


def central_interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    lo, hi = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def pit(samples: np.ndarray, y: float) -> float:
    x = np.asarray(samples)
    return float(np.mean(x < y) + 0.5 * np.mean(x == y))


def company_metrics(point: float, samples: np.ndarray, y: float, ep_total: float, levels=LEVELS) -> dict:
    xs = np.asarray(samples, dtype=np.float64) / ep_total
    yn = y / ep_total
    out = {
        "true_reserve": y,
        "true_reserve_lr": yn,
        "point_lr": point / ep_total,
        "error": (point - y) / ep_total,
        "rre": abs(point - y) / ep_total,
        "ape": abs(point - y) / abs(y) if y != 0 else np.nan,
        "crps": crps_from_samples(xs, yn),
        "pit": pit(xs, yn),
    }
    for lv in levels:
        lo, hi = central_interval(xs, lv)
        tag = f"{lv * 100:g}".replace(".", "_")
        out[f"cover_{tag}"] = float(lo <= yn <= hi)
        out[f"width_{tag}"] = hi - lo
    return out


def aggregate(df: pd.DataFrame, by: list[str], levels=LEVELS) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row.update(
            n=len(g),
            rre=g["rre"].mean(),
            bias=g["error"].mean(),
            mdape=100.0 * g["ape"].median(),
            crps=g["crps"].mean(),
        )
        for lv in levels:
            tag = f"{lv * 100:g}".replace(".", "_")
            row[f"cover_{tag}"] = g[f"cover_{tag}"].mean()
            row[f"width_{tag}"] = g[f"width_{tag}"].mean()
        row["seconds"] = g["seconds"].mean()
        row["n_warning"] = int((g["status"] == "warning").sum())
        row["n_fallback"] = int((g["status"] == "fallback").sum())
        row["n_failed"] = int((g["status"] == "failed").sum())
        rows.append(row)
    return pd.DataFrame(rows)
