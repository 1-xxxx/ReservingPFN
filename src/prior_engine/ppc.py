"""Prior predictive check (PPC): synthetic vs real UPPER triangles.

Real triangles enter only as ``ObservedTriangle`` (lower triangle NaN by construction), and
synthetic squares are cut to the same 55 upper cells before any statistic is computed, so
both sides are compared on exactly the information a model sees at the valuation date.

Design discipline (docs/phase2_prior_design.md §2, docs/preregistration.md R2):
prior iterations compare against validation companies only; the comparison against all
companies is run once, on a frozen prior, by ``scripts/run_phase2_ppc.py --final``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.pipeline import observed_triangles
from src.data.schedule_p import UPPER_MASK, ObservedTriangle, incurred_cum

LINES = ("ppauto", "comauto", "wkcomp", "medmal", "othliab", "prodliab")
VINTAGES = ("cas_1988_1997", "cas_1998_2007")
LINE_LABEL = {
    "ppauto": "Private passenger auto", "comauto": "Commercial auto", "wkcomp": "Workers' comp",
    "medmal": "Medical malpractice", "othliab": "Other liability", "prodliab": "Product liability",
}

# summary statistics used for the support metrics (one scalar per triangle)
SUMMARY = (
    "paid_lr_lag1", "paid_lr_latest_ay1", "paid_ata_1", "paid_ata_2", "paid_ata_4", "paid_ata_7",
    "inc_ata_1", "inc_ata_4", "paid_to_inc_lag1", "paid_to_inc_lag5", "inc_to_paid_ay1_lag10",
    "neg_paid_rate", "neg_inc_rate", "paid_inc_skew", "paid_inc_kurt",
)


# ---------------------------------------------------------------------------
# real data
# ---------------------------------------------------------------------------


def load_real(processed_dir: Path, splits: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Upper-triangle loss ratios of the real companies in ``splits``.

    Returns paid and case-incurred cumulative loss ratios, (N, 10, 10) float64 with NaN on
    the lower triangle, and a metadata frame (vintage, line, grcode, split).
    """
    for s in splits:
        if s not in ("validation", "test"):
            raise ValueError(f"unknown split {s!r}")
    paid, inc, meta = [], [], []
    for v in VINTAGES:
        for line in LINES:
            obs, split = observed_triangles(processed_dir, v, line)
            for o, s in zip(obs, split):
                if s not in splits:
                    continue
                if not isinstance(o, ObservedTriangle):
                    raise TypeError("PPC reads ObservedTriangle only")
                ep = o.ep_net[:, None]
                paid.append(o.paid_cum / ep)
                inc.append(incurred_cum(o) / ep)
                meta.append((v, line, o.grcode, s))
    df = pd.DataFrame(meta, columns=["vintage", "line", "grcode", "split"])
    return np.stack(paid), np.stack(inc), df


def mask_upper(square: np.ndarray) -> np.ndarray:
    """Cut full synthetic squares (N, 10, 10) to the observed upper triangle (NaN below)."""
    out = np.array(square, dtype=np.float64, copy=True)
    out[:, ~UPPER_MASK] = np.nan
    return out


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def cell_stats(paid: np.ndarray, inc: np.ndarray) -> dict[str, np.ndarray]:
    """Cell-level arrays on the upper triangle (NaN elsewhere)."""
    if np.isfinite(paid[:, ~UPPER_MASK]).any() or np.isfinite(inc[:, ~UPPER_MASK]).any():
        raise ValueError("PPC statistics accept upper triangles only (lower cells must be NaN)")
    d_paid = np.diff(paid, axis=2)
    d_inc = np.diff(inc, axis=2)
    return {
        "paid_ata": _ratio(paid[:, :, 1:], paid[:, :, :-1]),  # (N, 10, 9): lag j -> j+1
        "inc_ata": _ratio(inc[:, :, 1:], inc[:, :, :-1]),
        "paid_lr": paid,
        "inc_lr": inc,
        "paid_to_inc": _ratio(paid, inc),
        "case_lr": inc - paid,
        "paid_incr": np.concatenate([paid[:, :, :1], d_paid], axis=2),
        "neg_paid": np.where(np.isnan(d_paid), np.nan, (d_paid < 0).astype(float)),
        "neg_inc": np.where(np.isnan(d_inc), np.nan, (d_inc < 0).astype(float)),
    }


def _nanmedian_rows(a: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(a, axis=1)


def _moments(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row sample skewness and excess kurtosis, ignoring NaN."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(x, axis=1, keepdims=True)
        c = x - m
        m2 = np.nanmean(c**2, axis=1)
        m3 = np.nanmean(c**3, axis=1)
        m4 = np.nanmean(c**4, axis=1)
        skew = np.where(m2 > 0, m3 / np.where(m2 > 0, m2, 1.0) ** 1.5, np.nan)
        kurt = np.where(m2 > 0, m4 / np.where(m2 > 0, m2, 1.0) ** 2 - 3.0, np.nan)
    return skew, kurt


def summary_frame(paid: np.ndarray, inc: np.ndarray) -> pd.DataFrame:
    """One row of summary statistics per triangle (columns = SUMMARY)."""
    c = cell_stats(paid, inc)
    n = paid.shape[0]
    s = {}
    s["paid_lr_lag1"] = _nanmedian_rows(c["paid_lr"][:, :, 0])
    s["paid_lr_latest_ay1"] = c["paid_lr"][:, 0, 9]
    for k, j in (("paid_ata_1", 0), ("paid_ata_2", 1), ("paid_ata_4", 3), ("paid_ata_7", 6)):
        s[k] = _nanmedian_rows(c["paid_ata"][:, :, j])
    s["inc_ata_1"] = _nanmedian_rows(c["inc_ata"][:, :, 0])
    s["inc_ata_4"] = _nanmedian_rows(c["inc_ata"][:, :, 3])
    s["paid_to_inc_lag1"] = _nanmedian_rows(c["paid_to_inc"][:, :, 0])
    s["paid_to_inc_lag5"] = _nanmedian_rows(c["paid_to_inc"][:, :6, 4])
    s["inc_to_paid_ay1_lag10"] = _ratio(inc[:, 0, 9], paid[:, 0, 9])
    s["neg_paid_rate"] = np.nanmean(c["neg_paid"].reshape(n, -1), axis=1)
    s["neg_inc_rate"] = np.nanmean(c["neg_inc"].reshape(n, -1), axis=1)
    skew, kurt = _moments(c["paid_incr"].reshape(n, -1))
    s["paid_inc_skew"] = skew
    s["paid_inc_kurt"] = kurt
    return pd.DataFrame(s, columns=list(SUMMARY))


# ---------------------------------------------------------------------------
# support metrics
# ---------------------------------------------------------------------------


def percentile_in_reference(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Empirical CDF of ``reference`` (NaN dropped) evaluated at ``values`` (mid-rank)."""
    ref = np.sort(reference[np.isfinite(reference)])
    if ref.size == 0:
        return np.full(values.shape, np.nan)
    lo = np.searchsorted(ref, values, side="left")
    hi = np.searchsorted(ref, values, side="right")
    out = (lo + hi) / 2.0 / ref.size
    return np.where(np.isfinite(values), out, np.nan)


def support_table(real: pd.DataFrame, syn: pd.DataFrame, lo: float = 0.01, hi: float = 0.99) -> pd.DataFrame:
    """Per statistic: share of real triangles inside the synthetic [lo, hi] quantile range
    (too narrow if low) and share of synthetic triangles outside the real range (too wide if high)."""
    rows = []
    for col in SUMMARY:
        r = real[col].to_numpy()
        s = syn[col].to_numpy()
        rf, sf = r[np.isfinite(r)], s[np.isfinite(s)]
        if rf.size == 0 or sf.size == 0:
            rows.append((col, rf.size, np.nan, np.nan, np.nan, np.nan))
            continue
        q_lo, q_hi = np.quantile(sf, [lo, hi])
        inside = float(np.mean((rf >= q_lo) & (rf <= q_hi)))
        r_lo, r_hi = np.quantile(rf, [0.0, 1.0])
        outside = float(np.mean((sf < r_lo) | (sf > r_hi)))
        pit = percentile_in_reference(rf, sf)
        rows.append((col, rf.size, inside, outside, float(np.mean(pit < 0.05)), float(np.mean(pit > 0.95))))
    return pd.DataFrame(rows, columns=["statistic", "n_real", "real_inside_syn_1_99",
                                       "syn_outside_real_range", "real_below_syn_p5", "real_above_syn_p95"])


def _standardise(real: np.ndarray, syn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rank-based transform fitted on the synthetic sample (robust to heavy tails)."""
    rz, sz = np.empty_like(real), np.empty_like(syn)
    for k in range(real.shape[1]):
        ref = syn[:, k]
        rz[:, k] = percentile_in_reference(real[:, k], ref)
        sz[:, k] = percentile_in_reference(syn[:, k], ref)
    return np.nan_to_num(rz, nan=0.5), np.nan_to_num(sz, nan=0.5)


def nearest_neighbour_check(real: pd.DataFrame, syn: pd.DataFrame, syn_ref: pd.DataFrame) -> dict:
    """Distance from each real triangle to its nearest synthetic one, compared with the same
    distance for held-out synthetic triangles (a real triangle far outside that distribution
    sits outside the prior's support)."""
    r, s, h = real[list(SUMMARY)].to_numpy(), syn[list(SUMMARY)].to_numpy(), syn_ref[list(SUMMARY)].to_numpy()
    rz, sz = _standardise(r, s)
    hz, _ = _standardise(h, s)

    def nn(a: np.ndarray) -> np.ndarray:
        out = np.empty(a.shape[0])
        for k0 in range(0, a.shape[0], 256):
            blk = a[k0:k0 + 256]
            d = np.sqrt(((blk[:, None, :] - sz[None, :, :]) ** 2).sum(-1))
            out[k0:k0 + 256] = d.min(axis=1)
        return out

    d_real, d_ref = nn(rz), nn(hz)
    thr = float(np.quantile(d_ref, 0.99))
    return {"d_real": d_real, "d_ref": d_ref, "threshold_p99": thr,
            "real_beyond_p99": float(np.mean(d_real > thr)), "median_ratio": float(np.median(d_real) / np.median(d_ref))}


def markdown_table(df: pd.DataFrame, digits: int = 3) -> str:
    """Plain Markdown table (no optional dependency)."""
    def cell(v) -> str:
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + " --- |" * len(df.columns)
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])
