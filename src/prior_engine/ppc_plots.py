"""Figures for the prior predictive check (matplotlib, Agg backend, written as PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.prior_engine.ppc import LINES, SUMMARY, percentile_in_reference  # noqa: E402

SYN_COLOR = "#4C72B0"
REAL_COLOR = "#C44E52"
LINE_COLORS = dict(zip(LINES, ("#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02")))
QS = (5, 25, 50, 75, 95)


def _by_lag(a: np.ndarray, lag: int) -> np.ndarray:
    x = a[:, :, lag].ravel()
    return x[np.isfinite(x)]


def _q(x: np.ndarray) -> np.ndarray:
    return np.percentile(x, QS) if x.size else np.full(len(QS), np.nan)


def _fan(ax, syn: np.ndarray, real: np.ndarray, meta: pd.DataFrame, n_lag: int, clip: tuple[float, float],
         log: bool, title: str, ylabel: str, xlabels: list[str]) -> None:
    x = np.arange(n_lag)
    sq = np.array([_q(np.clip(_by_lag(syn, k), *clip)) for k in range(n_lag)])
    ax.fill_between(x, sq[:, 0], sq[:, 4], color=SYN_COLOR, alpha=0.18, label="synthetic 5–95%")
    ax.fill_between(x, sq[:, 1], sq[:, 3], color=SYN_COLOR, alpha=0.35, label="synthetic 25–75%")
    ax.plot(x, sq[:, 2], color=SYN_COLOR, lw=1.5, label="synthetic median")
    rq = np.array([_q(np.clip(_by_lag(real, k), *clip)) for k in range(n_lag)])
    ax.plot(x, rq[:, 0], color=REAL_COLOR, ls="--", lw=1, label="real 5% / 95%")
    ax.plot(x, rq[:, 4], color=REAL_COLOR, ls="--", lw=1)
    for line in LINES:
        sel = (meta["line"] == line).to_numpy()
        if not sel.any():
            continue
        med = [np.median(v) if (v := np.clip(_by_lag(real[sel], k), *clip)).size else np.nan for k in range(n_lag)]
        ax.plot(x, med, marker="o", ms=3, lw=0.8, color=LINE_COLORS[line], label=f"real median: {line}")
    if log:
        ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)


def make_plots(out_dir: Path, syn_cells: dict, real_cells: dict, real_meta: pd.DataFrame,
               syn_summary: pd.DataFrame, real_summary: pd.DataFrame, nn: dict, tag: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    ata_labels = [f"{k}-{k + 1}" for k in range(1, 10)]
    lag_labels = [str(k) for k in range(1, 11)]

    panels = (
        ("ata_paid", "paid_ata", 9, (0.5, 50.0), True, "Paid age-to-age factors", "factor", ata_labels),
        ("ata_incurred", "inc_ata", 9, (0.5, 50.0), True, "Case-incurred age-to-age factors", "factor", ata_labels),
        ("paid_lr_by_lag", "paid_lr", 10, (-0.5, 3.0), False, "Cumulative paid loss ratio by lag", "paid / EP", lag_labels),
        ("incurred_lr_by_lag", "inc_lr", 10, (-0.5, 3.0), False, "Cumulative case-incurred loss ratio by lag", "incurred / EP", lag_labels),
        ("paid_to_incurred_by_lag", "paid_to_inc", 10, (0.0, 1.5), False, "Paid / case incurred by lag", "ratio", lag_labels),
        ("case_reserve_lr_by_lag", "case_lr", 10, (-0.2, 2.0), False, "Case reserve loss ratio by lag", "case / EP", lag_labels),
    )
    for name, key, n_lag, clip, log, title, ylabel, xl in panels:
        fig, ax = plt.subplots(figsize=(9, 5))
        _fan(ax, syn_cells[key], real_cells[key], real_meta, n_lag, clip, log, f"{title} ({tag})", ylabel, xl)
        ax.legend(fontsize=7, ncol=2, loc="best")
        fig.tight_layout()
        p = out_dir / f"{name}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        files.append(p)

    # negative increments, skewness, kurtosis: per-triangle histograms
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    specs = (("neg_paid_rate", (0, 0.4)), ("neg_inc_rate", (0, 0.8)), ("paid_inc_skew", (-3, 8)), ("paid_inc_kurt", (-3, 40)))
    for ax, (col, rng) in zip(axes.ravel(), specs):
        s = syn_summary[col].to_numpy()
        r = real_summary[col].to_numpy()
        bins = np.linspace(*rng, 41)
        ax.hist(np.clip(s[np.isfinite(s)], *rng), bins=bins, density=True, alpha=0.5, color=SYN_COLOR, label="synthetic")
        ax.hist(np.clip(r[np.isfinite(r)], *rng), bins=bins, density=True, alpha=0.5, color=REAL_COLOR, label="real")
        ax.set_title(col, fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle(f"Per-triangle negative-increment share and moments of paid increments ({tag})", fontsize=11)
    fig.tight_layout()
    p = out_dir / "negatives_and_moments.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    files.append(p)

    # where each real triangle's statistic falls inside the synthetic distribution
    ncol = 5
    nrow = int(np.ceil(len(SUMMARY) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(16, 3 * nrow))
    for ax, col in zip(axes.ravel(), SUMMARY):
        pit = percentile_in_reference(real_summary[col].to_numpy(), syn_summary[col].to_numpy())
        pit = pit[np.isfinite(pit)]
        ax.hist(pit, bins=np.linspace(0, 1, 21), color=REAL_COLOR, alpha=0.7)
        ax.axhline(pit.size / 20 if pit.size else 0, color="k", lw=0.8, ls=":")
        ax.set_title(col, fontsize=9)
        ax.set_xlim(0, 1)
    for ax in axes.ravel()[len(SUMMARY):]:
        ax.axis("off")
    fig.suptitle(f"Percentile of each real triangle's statistic within the synthetic distribution ({tag}); "
                 "flat = inside support, piles at 0 or 1 = outside", fontsize=10)
    fig.tight_layout()
    p = out_dir / "real_percentiles_in_prior.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    files.append(p)

    fig, ax = plt.subplots(figsize=(8, 5))
    hi = float(np.quantile(np.concatenate([nn["d_ref"], nn["d_real"]]), 0.995))
    bins = np.linspace(0, hi, 50)
    ax.hist(nn["d_ref"], bins=bins, density=True, alpha=0.5, color=SYN_COLOR, label="held-out synthetic")
    ax.hist(nn["d_real"], bins=bins, density=True, alpha=0.5, color=REAL_COLOR, label="real")
    ax.axvline(nn["threshold_p99"], color="k", ls="--", lw=1, label="synthetic 99th percentile")
    ax.set_xlabel("distance to nearest synthetic triangle (rank-standardised summary statistics)")
    ax.set_title(f"Nearest-neighbour distance to the prior sample ({tag})", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = out_dir / "nearest_neighbour_distance.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    files.append(p)
    return files
