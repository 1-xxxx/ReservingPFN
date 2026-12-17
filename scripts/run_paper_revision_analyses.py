"""Analyses added in the paper revision (docs/paper_revision_plan.md, section 9). All post hoc; no training, no new
predictions: every number comes from committed per-triangle metrics and prediction files.

1. Company-cluster robust (CR1) t-tests of the pre-registered comparisons: ReservingPFN (zero-shot and R8) minus each
   of the six pre-registered benchmarks, CRPS, 750 test triangles. Triangle-weighted (cluster-robust standard error,
   t with G - 1 df) and company-weighted (mean over companies of the company mean difference, t with G - 1 df); Holm
   within each model over the six benchmarks. Same comparisons as cluster_bootstrap.csv, another inference.
2. CCL convergence subsets: ReservingPFN minus CCL (hierarchical level prior) on subsets of the test triangles defined
   by the convergence diagnostics of the CCL fits.
3. TabPFN within-triangle framing without its single most extreme test triangle.
4. Case-reserve basis ablation summaries (registered analysis in reports/phase4/ablation_significance.csv): the mean
   of the three paired differences (expected minus realized basis), and each expected-basis run against BF and
   DeepTriangle; company-cluster bootstrap intervals (10,000 resamples) and cluster-robust t-tests.
5. Descriptive numbers: the within-bin bound of Proposition 3 on the test predictions, the CCL fit without a
   convergence summary, and the raw coverage of the six 5M runs (realized and expected basis).

Outputs: reports/paper_revision/revision_comparisons.csv (one row per comparison, counted by
scripts/run_phase4_comparison_count.py) and reports/paper_revision/revision_descriptive.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_phase4_cluster_bootstrap import boot  # noqa: E402

P4, PB, OUT = ROOT / "reports/phase4", ROOT / "reports/paper_benchmarks", ROOT / "reports/paper_revision"
KEY = ["vintage", "line", "grcode"]
BENCH = ["mack", "odp_bootstrap", "bf", "bayes_csr", "bayes_csr_r4", "deep_triangle"]
CASE_PAIRS = [("case_exp_5m", "full_5m_main"), ("case_exp_5m_s2", "full_5m_s2"), ("case_exp_5m_s3", "full_5m_s3")]
SEED = 20261299


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def t_tri(d: pd.Series, g: pd.Series) -> tuple[float, float, float]:
    """Triangle-weighted mean difference, CR1 cluster-robust standard error, two-sided t p-value with G - 1 df."""
    n, G = len(d), g.nunique()
    m = d.mean()
    s = (d - m).groupby(g.to_numpy()).sum()
    se = float(np.sqrt(G / (G - 1) * (s ** 2).sum() / n ** 2))
    return float(m), se, float(2 * stats.t.sf(abs(m / se), G - 1))


def t_com(d: pd.Series, g: pd.Series) -> tuple[float, float, float]:
    """Company-weighted mean difference (mean of company means), its standard error and t p-value with G - 1 df."""
    c = d.groupby(g.to_numpy()).mean()
    G = len(c)
    se = float(c.std(ddof=1) / np.sqrt(G))
    return float(c.mean()), se, float(2 * stats.t.sf(abs(c.mean() / se), G - 1))


def p_dm(d: pd.Series) -> float:
    return float(2 * stats.norm.sf(abs(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))))


def row(analysis: str, a: str, b: str, group: str, xa: pd.Series, xb: pd.Series, with_boot: bool) -> dict:
    d = (xa - xb).dropna()
    g = pd.Series(d.index.get_level_values("grcode"), index=d.index)
    mt, st, pt = t_tri(d, g)
    mc, sc, pc = t_com(d, g)
    r = dict(analysis=analysis, model_a=a, model_b=b, loss="crps", group=group, n=len(d), companies=g.nunique(),
             mean_a=float(xa.reindex(d.index).mean()), mean_b=float(xb.reindex(d.index).mean()),
             delta_tri=mt, se_tri=st, p_cluster_tri=pt, delta_com=mc, se_com=sc, p_cluster_com=pc,
             p_dm=p_dm(d), share_a_better=float((d < 0).mean()))
    if with_boot:
        o = boot(d.to_numpy(), g.to_numpy(), np.random.default_rng(SEED))
        r.update(lo_tri=o["lo_tri"], hi_tri=o["hi_tri"], lo_com=o["lo_com"], hi_com=o["hi_com"])
    return r


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cm = pd.read_csv(P4 / "company_metrics.csv")
    t = cm[cm.split == "test"]
    m = {k: v.set_index(KEY).sort_index() for k, v in t.groupby("method")}
    idx = m["pfn"].index
    comps, desc = [], []

    # 1. cluster-robust t-tests of the pre-registered comparisons
    for model in ("pfn", "pfn_r8"):
        rs = [row("cluster_t", model, b, "test_all", m[model].crps, m[b].crps.reindex(idx), False) for b in BENCH]
        for k, v in zip(("p_cluster_tri_holm", "p_cluster_com_holm"),
                        (holm([r["p_cluster_tri"] for r in rs]), holm([r["p_cluster_com"] for r in rs]))):
            for r, p in zip(rs, v):
                r[k] = p
        comps += rs

    # 2. CCL convergence subsets
    a2 = pd.read_csv(PB / "a2_company_metrics.csv")
    ccl_all = a2[a2.method == "ccl_b"]
    ccl = ccl_all[ccl_all.split == "test"].set_index(KEY).reindex(idx)
    subsets = [("test_all", np.ones(len(idx), bool)),
               ("test_ccl_rhat_le_1.05", (ccl.rhat <= 1.05).to_numpy()),
               ("test_ccl_divergences_le_5pct", ((ccl.n_divergent >= 0) & (ccl.n_divergent <= 200)).to_numpy()),
               ("test_ccl_no_warning", (ccl.status == "ok").to_numpy())]
    for group, keep in subsets:
        comps.append(row("ccl_subsets", "pfn", "ccl_b", group, m["pfn"].crps[keep], ccl.crps[keep], False))
    no_rhat = ccl_all[ccl_all.rhat.isna()]
    for r in no_rhat.itertuples():
        desc.append(dict(analysis="ccl_fit_without_rhat", item=f"{r.split}:{r.vintage}:{r.line}:{r.grcode}",
                         value=float("nan"), note=str(r.status)))

    # 3. TabPFN within-triangle without its most extreme test triangle
    a3 = pd.read_csv(PB / "a3_company_metrics.csv")
    tab = a3[(a3.method == "tabpfn_fa") & (a3.split == "test")].set_index(KEY).crps.reindex(idx)
    worst = tab.idxmax()
    keep = tab.index != worst
    comps.append(row("tabpfn_fa_without_worst", "pfn", "tabpfn_fa", "test_without_" + "_".join(map(str, worst)),
                     m["pfn"].crps[keep], tab[keep], False))
    desc += [dict(analysis="tabpfn_fa_worst_triangle", item="crps_tabpfn_fa", value=float(tab[worst]), note=":".join(map(str, worst))),
             dict(analysis="tabpfn_fa_worst_triangle", item="crps_pfn", value=float(m["pfn"].crps[worst]), note=":".join(map(str, worst)))]

    # 4. case-reserve basis ablation summaries
    ab = pd.read_csv(P4 / "ablations_company_metrics.csv", low_memory=False)
    ab = ab[(ab.split == "test") & (ab.variant == "raw")]
    s = {k: v.set_index(KEY).sort_index().reindex(idx) for k, v in ab.groupby("model")}
    mean_exp = pd.concat([s[e].crps for e, _ in CASE_PAIRS], axis=1).mean(axis=1)
    mean_real = pd.concat([s[r].crps for _, r in CASE_PAIRS], axis=1).mean(axis=1)
    comps.append(row("case_basis_mean_of_pairs", "case_exp_5m_mean3:raw", "full_5m_mean3:raw", "test_all",
                     mean_exp, mean_real, True))
    for e, _ in CASE_PAIRS:
        for b in ("bf", "deep_triangle"):
            comps.append(row("case_basis_vs_benchmark", f"{e}:raw", b, "test_all", s[e].crps, m[b].crps.reindex(idx), True))
    for e, r in CASE_PAIRS:
        for name in (e, r):
            for c in ("cover_90", "cover_95", "width_95"):
                desc.append(dict(analysis="case_basis_raw_coverage", item=f"{name}:{c}", value=float(s[name][c].mean()), note=""))

    # 5. Proposition 3: within-bin bound on the test predictions (total-reserve query)
    z = np.load(P4 / "pfn_predictions.npz", allow_pickle=True)
    bd = np.load(ROOT / "configs/phase3_borders.npz", allow_pickle=True)
    e = bd["edges"][-1].astype(float)
    lg = z["logits"][:, -1, :].astype(float)
    lg -= lg.max(1, keepdims=True)
    w = np.exp(lg)
    w /= w.sum(1, keepdims=True)
    te = z["split"] == "test"
    width, wi = np.diff(e), w[:, 1:-1]
    interior = (width * wi ** 2).sum(1)
    F = np.concatenate([w[:, :1], w[:, :1] + np.cumsum(wi, 1)], 1)
    Fa, Fb = F[:, :-1], F[:, 1:]
    self_int = (width * ((Fa + Fb) / 2 - (Fa ** 2 + Fa * Fb + Fb ** 2) / 3)).sum(1)
    tail = w[:, 0] + w[:, -1]
    ratio = interior[te] / self_int[te]
    for item, v in [("n_test", te.sum()), ("interior_mean", interior[te].mean()), ("interior_median", np.median(interior[te])),
                    ("interior_p90", np.quantile(interior[te], 0.9)), ("interior_max", interior[te].max()),
                    ("ratio_to_self_crps_median", np.median(ratio)), ("ratio_to_self_crps_p90", np.quantile(ratio, 0.9)),
                    ("tail_mass_median", np.median(tail[te])), ("tail_mass_p90", np.quantile(tail[te], 0.9)),
                    ("tail_mass_max", tail[te].max()), ("max_bin_probability_median", np.median(w[te].max(1)))]:
        desc.append(dict(analysis="prop3_within_bin_bound", item=item, value=float(v), note=""))

    cols = ["analysis", "model_a", "model_b", "loss", "group", "n", "companies", "mean_a", "mean_b", "delta_tri", "se_tri",
            "p_cluster_tri", "p_cluster_tri_holm", "delta_com", "se_com", "p_cluster_com", "p_cluster_com_holm", "lo_tri",
            "hi_tri", "lo_com", "hi_com", "p_dm", "share_a_better"]
    out = pd.DataFrame(comps).reindex(columns=cols)
    out.to_csv(OUT / "revision_comparisons.csv", index=False)
    pd.DataFrame(desc).to_csv(OUT / "revision_descriptive.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.drop(columns=["loss"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        print(pd.DataFrame(desc).to_string(index=False))


if __name__ == "__main__":
    main()
