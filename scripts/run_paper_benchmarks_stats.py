"""Statistics and tables of the post hoc benchmark comparisons A1-A3 (docs/paper_benchmarks_plan.md §2).

Reads only committed per-triangle files: reports/phase4/company_metrics.csv and pic_company_metrics.csv (ReservingPFN,
ReservingPFN + R8 and the uncalibrated benchmarks) and reports/paper_benchmarks/a1_*.csv, a2_company_metrics.csv,
a3_company_metrics.csv. Re-derives every s_b of A1 from the committed validation objective. All comparisons are post
hoc, outside the pre-registered R9 family, without Holm correction.

Outputs: reports/paper_benchmarks/benchmarks_summary.csv (descriptive, test and validation, by data period, line and
R3 stratum), benchmarks_significance.csv (Wilcoxon, DM, company cluster bootstrap), and
reports/paper_tables/table_benchmarks_{a1,new,tests}.tex.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_paper_outputs import latex  # noqa: E402
from scripts.paper_benchmarks_common import KEY, OUT, read_config  # noqa: E402
from scripts.run_phase4_cluster_bootstrap import boot  # noqa: E402
from scripts.run_phase4_test import LABEL, summarise  # noqa: E402
from src.eval.calibration import S_GRID  # noqa: E402
from src.eval.significance import diebold_mariano, wilcoxon_p  # noqa: E402

P4 = ROOT / "reports/phase4"
TEX = ROOT / "reports/paper_tables"
SEED = 20261285
A1_BASE = ["mack", "odp_bootstrap", "bf", "bayes_csr", "bayes_csr_r4", "deep_triangle", "pic"]
LAB = {**LABEL, "pic": "PIC", "ccl_a": "CCL, version (a)", "ccl_b": "CCL, version (b)",
       "tabpfn_fa": "TabPFN, within-triangle", "tabpfn_fa_comonotone": "TabPFN, within-triangle (comonotone)",
       "tabpfn_fb": "TabPFN, across-triangle"}
for _m in A1_BASE:
    LAB[f"{_m}_cal"] = f"{LAB[_m]} (calibrated)"
COLS = ["vintage", "line", "grcode", "split", "stratum", "method", "point_lr", "error", "rre", "ape", "crps", "pit",
        "cover_75", "width_75", "cover_90", "width_90", "cover_95", "width_95", "cover_99_5", "width_99_5",
        *[f"pinball_{t:g}" for t in (0.0025, 0.025, 0.05, 0.125, 0.875, 0.95, 0.975, 0.9975)], "status"]


def load() -> tuple[pd.DataFrame, dict]:
    cm = pd.read_csv(P4 / "company_metrics.csv")
    pic = pd.read_csv(P4 / "pic_company_metrics.csv")
    strat = cm[cm.method == "pfn"][KEY + ["stratum"]]
    pic = pic.drop(columns=[c for c in ("stratum",) if c in pic.columns]).merge(strat, on=KEY)
    a1 = pd.read_csv(OUT / "a1_company_metrics.csv")
    a2 = pd.read_csv(OUT / "a2_company_metrics.csv")
    a3 = pd.read_csv(OUT / "a3_company_metrics.csv")
    frames = [cm[cm.method.isin(["pfn", "pfn_r8", *A1_BASE])], pic]  # PIC metrics carry no pinball columns (NaN)
    df = pd.concat([f.reindex(columns=COLS) for f in [*frames, a1, a2, a3]], ignore_index=True)
    df["grcode"] = df.grcode.astype(int)
    # a calibrated benchmark keeps the failure status of its raw predictions (a point mass stays a point mass)
    for m in A1_BASE:
        cal = (df.method == f"{m}_cal").to_numpy()
        raw = df[df.method == m][KEY + ["status"]]
        df.loc[cal, "status"] = df.loc[cal, KEY].merge(raw, on=KEY, how="left").status.to_numpy()
    cfg = read_config()
    return df, cfg


def check_a1() -> pd.DataFrame:
    obj = pd.read_csv(OUT / "a1_objective.csv")
    sc = pd.read_csv(OUT / "a1_scales.csv")
    for _, r in sc.iterrows():
        o = obj[obj.method == r.method]
        assert np.allclose(o.s.to_numpy(), S_GRID), "grid differs from src.eval.calibration.S_GRID"
        s = float(o.s.to_numpy()[int(np.argmin(o.val_crps_mean.to_numpy()))])
        assert s == r.s_b, f"{r.method}: s_b {r.s_b} is not the argmin {s} of the committed validation objective"
    return sc


def describe(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    test = df[df.split == "test"]
    for grp, sub, by in [("validation_all", df[df.split == "validation"], []), ("test_all", test, []),
                         ("test_vintage", test, ["vintage"]), ("test_line", test, ["line"]),
                         ("test_stratum", test, ["stratum"])]:
        s = summarise(sub, by + ["method"])
        s.insert(0, "group", grp)
        out.append(s)
    res = pd.concat(out, ignore_index=True)
    st = df.groupby(["split", "method"]).status.apply(lambda s: int((s.astype(str).str.startswith("failed")).sum()))
    res["n_failed_split"] = [st.get(("validation" if g == "validation_all" else "test", m), np.nan)
                             for g, m in zip(res.group, res.method)]
    return res


def tests(df: pd.DataFrame, primary_ccl: str) -> pd.DataFrame:
    test = df[df.split == "test"]
    wide = {loss: test.pivot_table(index=KEY, columns="method", values=loss) for loss in ("crps", "rre")}
    plan = [("A1", f"{m}_cal", ("crps",)) for m in A1_BASE] + [("A2", f"ccl_{primary_ccl}", ("crps", "rre"))] + \
           [("A3", "tabpfn_fa", ("crps", "rre")), ("A3", "tabpfn_fb", ("crps", "rre"))]
    rows = []
    for ei, (exp, comp, losses) in enumerate(plan):
        if comp not in wide["crps"].columns:
            continue
        for mi, model in enumerate(("pfn", "pfn_r8")):
            for loss in losses:
                j = wide[loss][[model, comp]].dropna().reset_index()
                a, b = j[model].to_numpy(), j[comp].to_numpy()
                rng = np.random.default_rng([SEED, ei, mi, ("crps", "rre").index(loss)])
                r = boot(a - b, j.grcode.to_numpy(), rng)
                rows.append({"experiment": exp, "model": model, "comparator": comp, "loss": loss, "n": len(j),
                             "mean_model": a.mean(), "mean_comparator": b.mean(), "median_diff": float(np.median(a - b)),
                             "share_model_better": float(np.mean(a < b)), "dm_stat": diebold_mariano(a, b)[0],
                             "p_dm": diebold_mariano(a, b)[1], "p_wilcoxon": wilcoxon_p(a, b), **r})
    return pd.DataFrame(rows)


def main() -> None:
    df, cfg = load()
    sc = check_a1()
    primary = cfg["ccl"]["primary_version"]
    desc = describe(df)
    desc.to_csv(OUT / "benchmarks_summary.csv", index=False)
    sig = tests(df, primary)
    sig.to_csv(OUT / "benchmarks_significance.csv", index=False)

    lab = lambda s: s.map(LAB)  # noqa: E731
    t = desc[desc.group == "test_all"].set_index("method")
    # A1 table: raw versus calibrated, test fold
    rows = []
    for m in sc.method:
        r, c = t.loc[m], t.loc[f"{m}_cal"]
        rows.append({"Benchmark": LAB[m], "Factor": sc.set_index("method").at[m, "s_b"], "CRPS raw": r.crps_mean,
                     "CRPS cal.": c.crps_mean, "CRPS med. cal.": c.crps_median, "Cov95 raw": 100 * r.cover_95,
                     "Cov95 cal.": 100 * c.cover_95, "W95 raw": r.width_95, "W95 cal.": c.width_95})
    for m in ("pfn", "pfn_r8"):
        r = t.loc[m]
        rows.append({"Benchmark": LAB[m], "Factor": 1.43 if m == "pfn_r8" else 1.0, "CRPS raw": r.crps_mean,
                     "CRPS cal.": np.nan, "CRPS med. cal.": r.crps_median, "Cov95 raw": 100 * r.cover_95,
                     "Cov95 cal.": np.nan, "W95 raw": r.width_95, "W95 cal.": np.nan})
    latex(pd.DataFrame(rows), TEX / "table_benchmarks_a1.tex",
          "Validation-fold calibration of every benchmark by the procedure used for ReservingPFN (post hoc): widening "
          "factor $s_b$ (column Factor) fitted on the 135 validation triangles, test-fold mean CRPS, median CRPS, 95% "
          "coverage (%) and mean 95% interval width of the total outstanding reserve divided by net earned premium, "
          "before and after calibration (750 test triangles). BF and DeepTriangle were fitted on the validation "
          "companies, so their $s_b$ is fitted in sample. For ReservingPFN the row gives "
          "the raw model and the model with its own factor $s = 1.43$; the calibrated median CRPS column holds the "
          "median CRPS of that row.",
          "tab:bench_a1", {"Factor": "{:.2f}", "Cov95 raw": "{:.1f}", "Cov95 cal.": "{:.1f}"})

    new = ["pfn", "pfn_r8", f"ccl_{primary}", "ccl_" + ("b" if primary == "a" else "a"), "tabpfn_fa",
           "tabpfn_fa_comonotone", "tabpfn_fb"]
    tab = t.loc[[m for m in new if m in t.index]].reset_index()
    tab = pd.DataFrame({"Method": lab(tab.method), "CRPS": tab.crps_mean, "CRPS med.": tab.crps_median,
                        "RRE": tab.rre_mean, "RRE med.": tab.rre_median, "Bias": tab.bias,
                        "Cov75": 100 * tab.cover_75, "Cov90": 100 * tab.cover_90, "Cov95": 100 * tab.cover_95,
                        "Cov99.5": 100 * tab.cover_99_5, "W95": tab.width_95, "Failed": tab.n_failed_split})
    latex(tab, TEX / "table_benchmarks_new.tex",
          "Additional benchmarks on the 750 test triangles (post hoc): Meyers' correlated chain ladder on reported "
          f"incurred (primary version ({primary}) chosen on validation CRPS; the other version is a sensitivity "
          "analysis) and the generic TabPFN v2 regressor, zero-shot, within each triangle (cells independent; "
          "comonotone as a sensitivity analysis) and across triangles (context: the 135 validation triangles). Mean "
          "and median CRPS and RRE of the total outstanding reserve divided by net earned premium, bias, coverage (%) of the central 75, 90, 95 and 99.5% intervals, "
          "mean 95% interval width and the number of failures (point mass at the chain-ladder reserve).",
          "tab:bench_new", {c: "{:.1f}" for c in ("Cov75", "Cov90", "Cov95", "Cov99.5")} | {"Failed": "{:.0f}"})

    st = sig.copy()
    st = pd.DataFrame({"Model": lab(st.model), "Comparator": lab(st.comparator), "Loss": st.loss.str.upper(),
                       "Mean diff.": st.delta_tri, "Tri. CI": [f"[{a:.4f}, {b:.4f}]" for a, b in zip(st.lo_tri, st.hi_tri)],
                       "Comp. diff.": st.delta_com, "Comp. CI": [f"[{a:.4f}, {b:.4f}]" for a, b in zip(st.lo_com, st.hi_com)],
                       "p Wilcoxon": st.p_wilcoxon, "p DM": st.p_dm})
    latex(st, TEX / "table_benchmarks_tests.tex",
          "Paired comparisons of ReservingPFN and ReservingPFN + R8 with the additional benchmarks on the 750 test "
          "triangles (post hoc, outside the pre-registered test family, no multiplicity correction): mean loss "
          "difference (model minus comparator; negative favours ReservingPFN) with 95% company cluster bootstrap "
          "intervals (10,000 resamples; columns Tri. CI and Comp. CI), triangle-weighted and company-weighted, and two-sided p-values of the "
          "Wilcoxon signed-rank and Diebold-Mariano tests as computed (normal approximations, N = 750).",
          "tab:bench_tests", {"p Wilcoxon": "{:.2g}", "p DM": "{:.2g}"})
    print(tab.to_string(index=False))
    print(sig[["experiment", "model", "comparator", "loss", "delta_tri", "lo_tri", "hi_tri", "delta_com", "lo_com",
               "hi_com", "p_wilcoxon", "p_dm"]].to_string(index=False))


if __name__ == "__main__":
    main()
