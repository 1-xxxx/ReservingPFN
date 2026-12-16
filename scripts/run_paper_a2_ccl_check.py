"""Check of the A2 correlated chain ladder against Meyers (2015), from the saved predictions only (no refitting).

Descriptive diagnostics, not comparisons (reports/paper_benchmarks/ccl_check.md):

1. Meyers' own validation: the percentile of the realised outcome sum_w C^inc_{w,10} (case incurred at lag 10) in
   the CCL predictive distribution, its uniformity (Meyers' K-S statistic D = max |p_(i) - 100 i / n| against
   136 / sqrt(n), and the usual one-sample K-S test) and the coverage of the central 90% and 95% intervals. The
   outcome is the base quantity of version (a); the percentile does not depend on C_{1,10} (observed) or on k_line.
   Subsets: the 1988-1997 triangles of Meyers' 200 insurer groups (Meyers 2015, Appendix A, Table 12) that are in our
   data, all 1988-1997 triangles of his four lines, and all triangles. Official predictions (hierarchical level
   prior); for the validation fold also the validation-only run with the monograph prior.
2. Bias decomposition of the CCL point estimate (predictive mean) on the test fold: error = (E[U] - U)
   (forecast error on incurred) + (U - P) (case reserves still open at lag 10, AY 2-10: the paid/incurred gap of the
   target) + residual, where U and P are case incurred and paid at lag 10 summed over AY 2-10, divided by total EP.
3. Convergence diagnostics (divergent transitions, R-hat, tree depth, ESS) by data period and line.

Reads reports/paper_benchmarks/a2_ccl_predictions.npz, a2_ccl_validation_monograph.npz (the validation-only
selection run with the monograph prior, copied from runs/), the Phase 0 targets and configs/paper_benchmarks.yaml.
Writes reports/paper_benchmarks/ccl_check_*.csv and ccl_check_pp.png. Meyers (2019) is CAS Monograph No. 8, the
second edition (Stan), whose CAY model is the CCL model with slightly different priors.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.paper_benchmarks_common import KEY, OUT, load, load_checked, processed_dir, read_config  # noqa: E402
from src.data.pipeline import load_targets  # noqa: E402
from src.data.schedule_p import incurred_cum  # noqa: E402

N_DRAWS = 4000
# Meyers (2015), CAS Monograph No. 1, Appendix A, Table 12: group codes of the 50 selected insurers per line.
MEYERS = {
    "comauto": [353, 388, 620, 833, 1066, 1090, 1538, 1767, 2135, 2208, 2623, 2712, 3240, 3492, 4839, 5185, 6408, 6459,
                6947, 7080, 8427, 10022, 10308, 11037, 11118, 13420, 13439, 13641, 13889, 14044, 14176, 14257, 14320,
                14974, 15199, 18163, 18767, 19020, 21270, 25275, 27022, 27065, 29440, 31550, 32301, 34606, 35483,
                37036, 38733, 44598],
    "ppauto": [353, 388, 620, 692, 715, 1066, 1090, 1538, 1767, 2003, 2143, 3240, 4839, 5185, 6947, 7080, 8427, 8559,
               10022, 13420, 13439, 13501, 13528, 13587, 13595, 13641, 13889, 14044, 14176, 14257, 14311, 14443,
               15199, 15393, 15660, 16373, 16799, 18163, 18791, 23574, 25275, 27022, 27065, 27499, 27766, 29440,
               31550, 34509, 34592, 34606],
    "wkcomp": [86, 337, 353, 388, 671, 715, 1252, 1538, 1767, 2135, 2712, 3034, 3240, 5185, 6408, 6807, 7080, 8559,
               8672, 9466, 10385, 10699, 11347, 11703, 13439, 13528, 14176, 14320, 14508, 14974, 15148, 15199, 15334,
               18309, 18538, 18767, 18791, 21172, 23108, 26433, 27529, 30589, 32875, 33499, 34576, 35408, 37370,
               38687, 38733, 41300],
    "othliab": [620, 669, 671, 683, 715, 833, 1538, 1767, 2003, 2135, 2143, 2208, 3240, 5185, 5320, 6459, 6947, 7625,
                10657, 13501, 13919, 13994, 14044, 14176, 14257, 14370, 14915, 15113, 15148, 15210, 15571, 17043,
                17450, 17493, 18163, 18686, 24830, 26797, 27065, 28550, 30449, 30651, 32301, 33049, 36315, 38733,
                41068, 41580, 42439, 43354],
}
# Meyers' K-S D on incurred losses, critical values 19.2 (n = 50) and 9.6 (n = 200): the CCL model of the first edition
# (Meyers 2015, Figure 9, JAGS) and the correlated accident year (CAY) model of the second edition (Meyers 2019, CAS
# Monograph No. 8, Figure 8.5, Stan; CCL with rho = 2 Beta(2, 2) - 1 and normal priors on logelr, alpha and beta).
MEYERS_D = {"comauto": 10.2, "ppauto": 10.8, "wkcomp": 10.8, "othliab": 19.1, "all four": 7.4}
MEYERS_2019_CAY_D = {"comauto": 8.3, "ppauto": 15.9, "wkcomp": 12.5, "othliab": 20.8, "all four": 10.8}
# The illustrative insurer of both editions (commercial auto, group 353, 1988-1997): predictive mean and standard
# deviation of sum_w C_{w,10} (case incurred) and the percentile of the outcome 40,061.
ILLUSTRATIVE = [("Meyers 2015 CCL (Table 7)", 39161, 1901, 73.72), ("Meyers 2015 LCL (Table 7)", 39116, 1551, 76.38),
                ("Meyers 2015 Mack (Table 7)", 38914, 1057, 86.03), ("Meyers 2019 CAY (Table 8.2)", 39193, 1859, 73.24)]
FOUR = list(MEYERS)
OLD = "cas_1988_1997"


def truth(meta: pd.DataFrame) -> pd.DataFrame:
    """Lag-10 case incurred and paid summed over AY 2-10, the target r_total, all divided by total EP."""
    rows = []
    for (v, ln), grp in meta.groupby(["vintage", "line"], sort=False):
        t = load_targets(processed_dir(), v, ln)
        pos = {int(g): n for n, g in enumerate(t["grcode"])}
        for k in grp.index:
            n = pos[int(meta.at[k, "grcode"])]
            ep = float(meta.at[k, "ep_total"])
            inc = t["incurred_total_lower"][n][1:, 9] - t["bulk_lower"][n][1:, 9]
            paid = t["paid_ultimate"][n][1:]
            rows.append({"u_true": float(np.sum(inc)) / ep, "p_true": float(np.sum(paid)) / ep,
                         "y": float(t["reserve_total_lr"][n])})
    return pd.DataFrame(rows, index=meta.index)


def finite(u: np.ndarray) -> np.ndarray:
    """Non-finite predictive draws as NaN (the scoring uses the finite draws only)."""
    u = np.asarray(u, dtype=np.float64)
    return np.where(np.isfinite(u), u, np.nan)


def percentiles(u: np.ndarray, u_true: np.ndarray) -> pd.DataFrame:
    u = finite(u)
    p = 100.0 * np.sum(u <= u_true[:, None], axis=1) / np.sum(np.isfinite(u), axis=1)
    lo90, hi90, lo95, hi95 = np.nanquantile(u, [0.05, 0.95, 0.025, 0.975], axis=1)
    return pd.DataFrame({"percentile": p, "cover90": (u_true >= lo90) & (u_true <= hi90),
                         "cover95": (u_true >= lo95) & (u_true <= hi95)})


def chain_ladder_u(o) -> float:
    """Volume-weighted chain ladder on the case-incurred upper triangle: sum of the AY 2-10 ultimates (no tail)."""
    c = incurred_cum(o, "case")
    f = np.ones(9)
    for j in range(9):
        a, b = c[: 9 - j, j], c[: 9 - j, j + 1]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.any() and a[ok].sum() > 0:
            f[j] = b[ok].sum() / a[ok].sum()
    return float(sum(c[w, 9 - w] * np.prod(f[9 - w:]) for w in range(1, 10) if np.isfinite(c[w, 9 - w])))


def ks_row(d: pd.DataFrame, subset: str, line: str) -> dict:
    p = np.sort(d.percentile.to_numpy())
    n = len(p)
    if n == 0:
        return {"subset": subset, "line": line, "n": 0}
    f = 100.0 * np.arange(1, n + 1) / n
    ks = stats.kstest(p / 100.0, "uniform")
    return {"subset": subset, "line": line, "n": n, "meyers_D": float(np.max(np.abs(p - f))),
            "critical_D": 136.0 / np.sqrt(n), "ks_D": float(ks.statistic), "ks_p": float(ks.pvalue),
            "cover90": float(d.cover90.mean()), "cover95": float(d.cover95.mean()),
            "share_below_5": float(np.mean(p < 5)), "share_above_95": float(np.mean(p > 95)),
            "mean_percentile": float(np.mean(p)), "meyers_2015_ccl_D": MEYERS_D.get(line, np.nan),
            "meyers_2019_cay_D": MEYERS_2019_CAY_D.get(line, np.nan)}


def calibration(pc: pd.DataFrame, prior: str) -> list[dict]:
    rows = []
    old4 = pc[(pc.vintage == OLD) & pc.line.isin(FOUR)]
    mey = old4[old4.in_meyers]
    for name, d in [("meyers_groups_1988_1997", mey), ("all_1988_1997_four_lines", old4)]:
        for ln in FOUR:
            rows.append(ks_row(d[d.line == ln], name, ln))
        rows.append(ks_row(d, name, "all four"))
    if prior == "hierarchical":
        rows.append(ks_row(pc[pc.split == "test"], "all_test", "all six"))
        rows.append(ks_row(pc, "all_885", "all six"))
        for v in sorted(pc.vintage.unique()):
            rows.append(ks_row(pc[pc.vintage == v], f"all_{v}", "all six"))
        for st in ("ok", "warning"):
            rows.append(ks_row(old4[old4.status == st], f"all_1988_1997_four_lines_status_{st}", "all four"))
    return [{"prior": prior, **r} for r in rows]


def main() -> None:
    obs, meta = load()
    meta = meta.reset_index(drop=True)

    def obs353_c1(k: int) -> float:  # observed case incurred of accident year 1 at lag 10
        return float(obs[k].incurred_total[0, 9] - obs[k].bulk[0, 9])

    z, _ = load_checked(OUT / "a2_ccl_predictions.npz")
    key = pd.DataFrame({"vintage": z["vintage"], "line": z["line"], "grcode": z["grcode"].astype(int)})
    assert key.equals(meta[KEY].astype({"grcode": int}).reset_index(drop=True)), "prediction order differs"
    t = truth(meta)
    ok = z["status"] != "failed"
    base = meta[KEY + ["split", "stratum", "ep_total"]].assign(status=z["status"])
    base["in_meyers"] = [int(g) in MEYERS.get(ln, []) for ln, g in zip(base.line, base.grcode)]

    # 1. Meyers' validation on incurred, official predictions (hierarchical prior), failed triangle left out
    use = ok & np.isfinite(t.u_true.to_numpy())
    pc = pd.concat([base[use].reset_index(drop=True), percentiles(z["u_lr"][use], t.u_true.to_numpy()[use])], axis=1)
    pc["n_finite_draws"] = np.isfinite(z["u_lr"][use]).sum(axis=1)
    rows = calibration(pc, "hierarchical")
    # the validation-only selection run with the monograph prior (135 validation triangles)
    zm = np.load(OUT / "a2_ccl_validation_monograph.npz", allow_pickle=False)
    km = pd.DataFrame({"vintage": zm["vintage"], "line": zm["line"], "grcode": zm["grcode"].astype(int)})
    vidx = km.merge(meta[KEY].reset_index(), on=KEY, how="left")["index"].to_numpy()
    um = (zm["status"] != "failed") & np.isfinite(t.u_true.to_numpy()[vidx])
    pm = pd.concat([base.iloc[vidx[um]].reset_index(drop=True),
                    percentiles(zm["u_lr"][um], t.u_true.to_numpy()[vidx[um]])], axis=1)
    ph = pc[pc.split == "validation"]
    rows += calibration(pm, "monograph (validation fold)") + calibration(ph, "hierarchical (validation fold)")
    cal = pd.DataFrame(rows)
    cal.to_csv(OUT / "ccl_check_calibration.csv", index=False)
    pc.to_csv(OUT / "ccl_check_percentiles.csv", index=False)

    # Meyers' illustrative insurer: commercial auto 353 (1988-1997), in our test fold
    k = int(np.where((meta.vintage == OLD) & (meta.line == "comauto") & (meta.grcode == 353))[0][0])
    t353 = load_targets(processed_dir(), OLD, "comauto")
    n353 = list(t353["grcode"]).index(353)
    c1 = float(obs353_c1(k))
    tot = finite(z["u_lr"][k][None, :])[0] * float(meta.at[k, "ep_total"]) + c1
    outcome = c1 + float(np.sum(t353["incurred_total_lower"][n353][1:, 9] - t353["bulk_lower"][n353][1:, 9]))
    ill = [{"model": "This study, CCL with the hierarchical level prior", "mean": float(np.nanmean(tot)),
            "sd": float(np.nanstd(tot)), "outcome": outcome,
            "percentile": float(100.0 * np.nansum(tot <= outcome) / np.sum(np.isfinite(tot)))}]
    ill += [{"model": m, "mean": mu_, "sd": sd_, "outcome": 40061.0, "percentile": pc_} for m, mu_, sd_, pc_ in ILLUSTRATIVE]
    pd.DataFrame(ill).to_csv(OUT / "ccl_check_illustrative.csv", index=False)

    # monograph prior on the validation fold: predictive mean and median of r_total, version (a)
    fm = finite(zm["u_lr"])
    mono = km.assign(mean_r_total=np.nanmean(fm, axis=1) - zm["lat_lr"],
                     median_r_total=np.nanmedian(fm, axis=1) - zm["lat_lr"],
                     q99_r_total=np.nanquantile(fm, 0.99, axis=1) - zm["lat_lr"],
                     n_pos_paid=meta.n_pos_paid.to_numpy()[vidx], y=t.y.to_numpy()[vidx],
                     sd_log_u=np.nanstd(np.log(np.where(fm > 0, fm, np.nan)), axis=1))
    mono.sort_values("mean_r_total", ascending=False).to_csv(OUT / "ccl_check_monograph_prior.csv", index=False)

    # width of the predictive distribution of U under the two priors, same validation triangles
    fh = finite(z["u_lr"][vidx])

    def iqr(x: np.ndarray) -> np.ndarray:
        q = np.nanquantile(x, [0.25, 0.75], axis=1)
        return q[1] - q[0]

    def sdlog(x: np.ndarray) -> np.ndarray:
        return np.nanstd(np.log(np.where(x > 0, x, np.nan)), axis=1)

    w = km.assign(iqr_ratio=iqr(fm) / iqr(fh), sdlog_ratio=sdlog(fm) / sdlog(fh),
                  median_ratio=np.nanmedian(fm, axis=1) / np.nanmedian(fh, axis=1))
    w["in_meyers"] = [int(g) in MEYERS.get(ln, []) for ln, g in zip(w.line, w.grcode)]
    old4w = (w.vintage == OLD) & w.line.isin(FOUR)
    width = []
    for name, g in [("all validation", w), ("1988-1997 four lines", w[old4w]), ("Meyers groups", w[old4w & w.in_meyers])]:
        width.append({"subset": name, "n": len(g), "iqr_ratio_median": g.iqr_ratio.median(),
                      "iqr_ratio_q25": g.iqr_ratio.quantile(0.25), "iqr_ratio_q75": g.iqr_ratio.quantile(0.75),
                      "sdlog_ratio_median": g.sdlog_ratio.median(), "median_ratio_median": g.median_ratio.median()})
    pd.DataFrame(width).to_csv(OUT / "ccl_check_prior_width.csv", index=False)

    # location: the CCL predictive median of U against the volume-weighted chain ladder on the same case-incurred upper
    # triangle (no fitting) and against the outcome
    cl_u = np.array([chain_ladder_u(o) for o in obs]) / meta.ep_total.to_numpy()
    ccl_median = np.full(len(base), np.nan)
    ccl_median[ok] = np.nanmedian(finite(z["u_lr"][ok]), axis=1)
    loc = pc.merge(base[KEY].assign(cl_u=cl_u, ccl_median=ccl_median, u_true=t.u_true.to_numpy()), on=KEY)
    old4l = loc[(loc.vintage == OLD) & loc.line.isin(FOUR)]
    locs = []
    for name, g in [("meyers_groups_1988_1997", old4l[old4l.in_meyers]),
                    *[(f"meyers_groups_1988_1997 {ln}", x) for ln, x in old4l[old4l.in_meyers].groupby("line")],
                    ("all_1988_1997_four_lines", old4l), ("all", loc)]:
        g = g[(g.cl_u > 0) & (g.u_true > 0) & (g.ccl_median > 0)]
        locs.append({"subset": name, "n": len(g), "share_outcome_below_cl": float(np.mean(g.u_true < g.cl_u)),
                     "share_outcome_below_ccl_median": float(np.mean(g.u_true < g.ccl_median)),
                     "median_log_ccl_median_over_cl": float(np.median(np.log(g.ccl_median / g.cl_u))),
                     "median_log_outcome_over_cl": float(np.median(np.log(g.u_true / g.cl_u)))})
    pd.DataFrame(locs).to_csv(OUT / "ccl_check_location.csv", index=False)

    # 2. bias decomposition on the test fold (version (a) and (b), predictive mean as in the scoring)
    k_line = read_config()["ccl"]["k_line"]
    u = finite(z["u_lr"])
    eu, mu = np.full(len(u), np.nan), np.full(len(u), np.nan)
    eu[ok], mu[ok] = np.nanmean(u[ok], axis=1), np.nanmedian(u[ok], axis=1)
    d = base.assign(eu=eu, mu=mu, lat=z["lat_lr"], cl=z["cl_lr"], u_true=t.u_true, p_true=t.p_true, y=t.y)
    d["k"] = d.line.map(k_line)
    d["err_a"] = np.where(ok, d.eu - d.lat - d.y, d.cl - d.y)
    d["err_b"] = np.where(ok, d.k * d.eu - d.lat - d.y, d.cl - d.y)
    d["forecast_inc"] = d.eu - d.u_true  # E[U] - U: CCL's error on its own target (incurred at lag 10)
    d["forecast_inc_median"] = d.mu - d.u_true
    d["case_gap"] = d.u_true - d.p_true  # case reserves open at lag 10, AY 2-10
    d["case_gap_b"] = d.k * d.u_true - d.p_true
    d["residual_a"] = d.err_a - d.forecast_inc - d.case_gap  # latest paid missing taken as 0, failed triangle
    test = d[d.split == "test"]
    out = []
    for name, g in [("all", test), *[(f"{v}", x) for v, x in test.groupby("vintage")],
                    *[(f"{ln}", x) for ln, x in test.groupby("line")],
                    *[(f"{v} {ln}", x) for (v, ln), x in test.groupby(["vintage", "line"])],
                    *[(f"stratum {s}", x) for s, x in test.groupby("stratum")]]:
        out.append({"group": name, "n": len(g), "n_failed": int((g.status == "failed").sum()),
                    "bias_a": g.err_a.mean(), "bias_b": g.err_b.mean(),
                    "forecast_inc_mean": g.forecast_inc.mean(), "case_gap_mean": g.case_gap.mean(),
                    "case_gap_b_mean": g.case_gap_b.mean(), "residual_a_mean": g.residual_a.mean(),
                    "forecast_inc_median_point": g.forecast_inc_median.mean(),
                    "median_err_a": g.err_a.median(), "median_forecast_inc": g.forecast_inc.median(),
                    "median_case_gap": g.case_gap.median(), "share_case_gap_pos": float(np.mean(g.case_gap > 0))})
    pd.DataFrame(out).to_csv(OUT / "ccl_check_bias.csv", index=False)

    # 3. convergence by data period and line (both folds)
    c = base.assign(div_frac=z["n_divergent"] / N_DRAWS, rhat=z["rhat"], ess=z["ess"],
                    max_depth_frac=z["n_max_depth"] / N_DRAWS, seconds=z["seconds"])
    c = c[ok]
    conv = []
    for name, g in [("all", c), *[(f"{v} {ln}", x) for (v, ln), x in c.groupby(["vintage", "line"])],
                    *[(f"{ln}", x) for ln, x in c.groupby("line")], *[(f"stratum {s}", x) for s, x in c.groupby("stratum")]]:
        conv.append({"group": name, "n": len(g), "warning": int((g.status == "warning").sum()),
                     "div_frac_median": g.div_frac.median(), "div_frac_p90": g.div_frac.quantile(0.9),
                     "div_frac_max": g.div_frac.max(), "share_div_gt_1pct": float(np.mean(g.div_frac > 0.01)),
                     "share_div_gt_5pct": float(np.mean(g.div_frac > 0.05)),
                     "rhat_median": g.rhat.median(), "rhat_max": g.rhat.max(), "n_rhat_gt_105": int((g.rhat > 1.05).sum()),
                     "n_rhat_gt_110": int((g.rhat > 1.10).sum()), "ess_median": g.ess.median(),
                     "max_depth_frac_median": g.max_depth_frac.median(), "seconds_median": g.seconds.median()})
    pd.DataFrame(conv).to_csv(OUT / "ccl_check_convergence.csv", index=False)

    # p-p plots in Meyers' layout: the four lines and their union, Meyers' groups in our 1988-1997 data
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    old4 = pc[(pc.vintage == OLD) & pc.line.isin(FOUR) & pc.in_meyers]
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.4))
    for a, (ln, g) in zip(ax, [*[(ln, old4[old4.line == ln]) for ln in FOUR], ("all four", old4)]):
        p = np.sort(g.percentile.to_numpy())
        n = len(p)
        e = 100.0 * np.arange(1, n + 1) / (n + 1)
        crit = 136.0 / np.sqrt(n)
        a.plot(e, p, ".", ms=3)
        a.plot([0, 100], [0, 100], "k-", lw=0.8)
        a.plot([0, 100], [crit, 100 + crit], "k--", lw=0.6)
        a.plot([0, 100], [-crit, 100 - crit], "k--", lw=0.6)
        r = cal[(cal.prior == "hierarchical") & (cal.subset == "meyers_groups_1988_1997") & (cal.line == ln)].iloc[0]
        a.set_title(f"{ln}: n = {n}, D = {r.meyers_D:.1f} (crit. {crit:.1f})", fontsize=8)
        a.set_xlim(0, 100)
        a.set_ylim(0, 100)
        a.set_xlabel("Expected", fontsize=8)
    ax[0].set_ylabel("Predicted percentile", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "ccl_check_pp.png", dpi=150)

    pd.set_option("display.width", 250)
    print(cal.round(4).to_string(index=False))
    print(pd.DataFrame(ill).round(2).to_string(index=False))
    print(pd.DataFrame(out).round(4).to_string(index=False))
    print(pd.DataFrame(conv).round(4).to_string(index=False))
    print(mono.sort_values("mean_r_total", ascending=False).head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
