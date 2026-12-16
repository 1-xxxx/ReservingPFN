"""Phase 4 publication outputs: vector figures (reports/paper_figures/*.pdf) and LaTeX tables (reports/paper_tables/*.tex).

Reads only files written by the Phase 4 scripts, so every number traces back to the saved predictions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_phase4_test import LABEL  # noqa: E402

P4 = ROOT / "reports/phase4"
FIG = ROOT / "reports/paper_figures"
TEX = ROOT / "reports/paper_tables"
MAIN = ["pfn", "pfn_r8", "mack", "odp_bootstrap", "bf", "bayes_csr", "deep_triangle"]
COLOR = {"pfn": "#1f4e79", "pfn_r8": "#4a90c2", "mack": "#9b9b9b", "odp_bootstrap": "#5f5f5f", "bf": "#c47a2c",
         "bayes_csr": "#7a9a3a", "bayes_csr_r4": "#a9c46a", "deep_triangle": "#8e4a8e"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def latex(df: pd.DataFrame, path: Path, caption: str, label: str, fmt: dict | None = None) -> None:
    fmt = fmt or {}
    cols = list(df.columns)
    caption = caption.replace("%", r"\%")  # a bare % starts a LaTeX comment
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\begin{tabular}{" + "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in cols) + "}",
             r"\toprule", " & ".join(c.replace("_", r"\_") for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("--" if not np.isfinite(v) else fmt.get(c, "{:.4f}").format(v))
            else:
                cells.append(str(v).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%"))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def pct(df: pd.DataFrame, cols) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        df[c] = 100 * df[c]
    return df


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TEX.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(P4 / "company_metrics.csv")
    test = m[m.split == "test"]
    cov = ["cover_75", "cover_90", "cover_95", "cover_99_5"]
    pf = {c: "{:.1f}" for c in cov} | {"n": "{:.0f}", "mdape": "{:.1f}"}

    # ---- tables
    # Columns added to the summary tables in the third review round (n_mdape and the 75 %, 90 % and 99.5 % widths)
    # go into a separate interval table, so the existing LaTeX tables keep their layout.
    r9_extra = ["n_mdape", "width_75", "width_90", "width_99_5"]
    t = pd.read_csv(P4 / "table_test_all.csv")
    n_mdape = sorted(set(t.n_mdape.astype(int)))
    assert len(n_mdape) == 1, n_mdape
    latex(pct(t.drop(columns=r9_extra), cov), TEX / "table_main_test.tex",
          "Test triangles (N = 750 from 241 companies). Target: total outstanding reserve, i.e. cumulative paid losses "
          "at development year 10 (called the ultimate here; no tail beyond year 10) minus the latest paid diagonal, "
          "divided by the triangle's net earned premium. Point estimate: predictive median (ReservingPFN) or the "
          f"method's own point estimate (baselines). MdAPE over the {n_mdape[0]} triangles with a non-zero true reserve "
          f"({int(t.n.iloc[0]) - n_mdape[0]} have a true reserve of 0). Coverage in per cent.", "tab:main", pf)
    wcols = ["width_75", "width_90", "width_95", "width_99_5"]
    latex(pct(t[["method", "n", *cov, *wcols]], cov), TEX / "table_main_intervals.tex",
          "Test triangles (N = 750): empirical coverage (per cent) and mean width (share of net earned premium) of the "
          "central 75 %, 90 %, 95 % and 99.5 % predictive intervals.", "tab:main_intervals",
          {c: "{:.1f}" for c in cov} | {c: "{:.3f}" for c in wcols} | {"n": "{:.0f}"})
    for k, cap in [("test_vintage", "by data vintage"), ("test_line", "by line of business"),
                   ("test_r3", "by sparsity stratum (sparse: at most 27 positive cumulative paid cells in the upper triangle)")]:
        t = pd.read_csv(P4 / f"table_{k}.csv")
        latex(pct(t.drop(columns=r9_extra), cov), TEX / f"table_{k}.tex", f"Test triangles {cap}.", f"tab:{k}", pf)
    s = pd.read_csv(P4 / "significance.csv")
    s = s[s.group == "test_all"][["model", "loss", "baseline", "n", "mean_model", "mean_baseline",
                                   "share_model_better", "p_wilcoxon", "p_dm", "p_wilcoxon_holm", "p_dm_holm"]].copy()
    s["model"] = s.model.map(LABEL)
    s["baseline"] = s.baseline.map(LABEL)
    latex(s, TEX / "table_significance.tex", "Paired tests on test triangles (two-sided Wilcoxon signed-rank and "
          "Diebold-Mariano tests). Losses per triangle: CRPS and absolute error of the point estimate. Both p-values "
          "use the normal approximation (Diebold-Mariano: mean loss difference over its standard error; Wilcoxon: "
          "no continuity correction, N = 750). Holm adjustment "
          "over the six pre-specified baseline comparisons within each model and loss.", "tab:sig",
          {"n": "{:.0f}", "share_model_better": "{:.3f}", "p_wilcoxon": "{:.2e}", "p_dm": "{:.2e}",
           "p_wilcoxon_holm": "{:.2e}", "p_dm_holm": "{:.2e}"})
    boundary_caption = {
        "b2a_trend": "Calendar-year trend change: test triangles in the top third of the deviation of the latest three "
                     "paid diagonals from their chain-ladder expectation, against the rest.",
        "b2b_inflation": "Semi-synthetic calendar-year inflation step: every paid increment from the latest diagonal "
                         "onwards, future cells included, multiplied by 1.05 or 1.10; every method is refitted on the "
                         "modified upper triangle (Bayes CSR on commercial auto and workers' compensation only).",
        "b3_long_tail": "Long-tailed lines (medical malpractice, workers' compensation), test triangles.",
        "b4_negative": "Test triangles with and without negative paid increments in the upper triangle.",
        "b5_size": "Test triangles by company size (terciles of ten-year net earned premium)."}
    for f in sorted(P4.glob("table_boundary_*.csv")):
        t = pd.read_csv(f)
        t = t.drop(columns=[c for c in r9_extra if c in t])
        latex(pct(t, [c for c in cov if c in t]), TEX / f"{f.stem}.tex", boundary_caption.get(f.stem[15:], f.stem[15:]),
              f"tab:{f.stem}", pf)
    if (P4 / "table_ablations.csv").exists():
        t = pd.read_csv(P4 / "table_ablations.csv")
        latex(pct(t, ["cover_90", "cover_95"]), TEX / "table_ablations.tex", "Ablations and controls on test triangles: synthetic training "
              "size, prior mechanisms, information channels, seeds, network capacity and architecture. Raw: zero-shot; "
              "own s: after the model's own interval scale factor fitted on validation triangles.",
              "tab:ablations", {"n": "{:.0f}", "triangles": "{:,.0f}", "s_own": "{:.2f}", "cover_90": "{:.1f}", "cover_95": "{:.1f}"})

    # ---- boundary 1 (cold-start extension model) and post hoc reviewer analyses
    if (P4 / "table_coldstart.csv").exists():
        t = pd.read_csv(P4 / "table_coldstart.csv")
        t = t[t.split == "test"].drop(columns=["split"])
        latex(pct(t, ["cover_90", "cover_95"]), TEX / "table_coldstart.tex",
              "Cold start: test triangles truncated to the latest k accident years. Extension model "
              "(variable-length cold-start version), trained on synthetic data from the same prior only.", "tab:coldstart",
              {"n": "{:.0f}", "k": "{:.0f}", "mdape": "{:.1f}", "cover_90": "{:.1f}", "cover_95": "{:.1f}"})
    if (P4 / "cluster_bootstrap.csv").exists():
        t = pd.read_csv(P4 / "cluster_bootstrap.csv")
        t = t[(t.loss == "crps") & t.model.isin(["pfn", "pfn_r8"]) & ~t.baseline.str.startswith("pfn")]
        t = t[["group", "model", "baseline", "n_triangles", "n_companies", "delta_tri", "lo_tri", "hi_tri", "delta_com", "lo_com", "hi_com"]].copy()
        t["model"], t["baseline"] = t.model.map(LABEL), t.baseline.map(LABEL)
        latex(t, TEX / "table_cluster_bootstrap.tex",
              "Company (GRCODE) cluster bootstrap, 10,000 resamples: mean CRPS difference (model minus baseline) with "
              "95% intervals, triangle-weighted and company-weighted (post hoc).", "tab:cluster",
              {"n_triangles": "{:.0f}", "n_companies": "{:.0f}"})
    if (P4 / "review_tail_metrics.csv").exists():
        t = pd.read_csv(P4 / "review_tail_metrics.csv")
        t["method"] = t.method.map(LABEL)
        latex(t, TEX / "table_tail.tex", "Tail metrics on test companies (post hoc): pinball loss at 0.99 and 0.995, "
              "threshold-weighted CRPS, exceedance rates of the upper 99% and 99.5% quantiles with Wilson and "
              "company-cluster intervals.", "tab:tail", {"n": "{:.0f}"})
    if (P4 / "paid_only_comparison.csv").exists():
        t = pd.read_csv(P4 / "paid_only_comparison.csv")
        t = t[(t.group == "test_all") & (t.loss == "crps") & (t.model == "pfn_paid_only")]
        t = t[["baseline", "n_triangles", "delta_tri", "lo_tri", "hi_tri", "lo_com", "hi_com", "p_wilcoxon", "p_dm", "p_wilcoxon_holm", "p_dm_holm"]].copy()
        t["baseline"] = t.baseline.map(LABEL)
        latex(t, TEX / "table_paid_only.tex", "Paid-only ReservingPFN (ablation model, 2M triangles, incurred features "
              "set to zero) against paid-only baselines and DeepTriangle, CRPS, test companies (post hoc).", "tab:paidonly",
              {"n_triangles": "{:.0f}", "p_wilcoxon": "{:.2e}", "p_dm": "{:.2e}", "p_wilcoxon_holm": "{:.2e}", "p_dm_holm": "{:.2e}"})

    # ---- PIT histograms
    fig, axes = plt.subplots(2, 4, figsize=(9, 4), sharey=True)
    for ax, meth in zip(axes.flat, MAIN + ["bayes_csr_r4"]):
        p = test[test.method == meth].pit.dropna()
        ax.hist(p, bins=10, range=(0, 1), color=COLOR[meth], edgecolor="white")
        ax.axhline(len(p) / 10, color="k", lw=0.8, ls=":")
        ax.set_title(LABEL[meth], fontsize=8)
    fig.supxlabel("PIT of the true total reserve (test companies)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_pit.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    # ---- coverage versus width
    levels = [(0.75, "75"), (0.90, "90"), (0.95, "95"), (0.995, "99_5")]
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.8))
    for ax, (lv, tag) in zip(axes, levels):
        for meth in MAIN:
            d = test[test.method == meth]
            ax.scatter(d[f"width_{tag}"].median(), d[f"cover_{tag}"].mean(), color=COLOR[meth], label=LABEL[meth], s=22)
        ax.axhline(lv, color="k", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_title(f"{lv:.1%} interval".replace(".0%", "%"))
        ax.set_xlabel("median width (share of EP)")
    axes[0].set_ylabel("empirical coverage")
    axes[-1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_coverage_width.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    # ---- scaling law and ablations
    if (P4 / "table_ablations.csv").exists():
        t = pd.read_csv(P4 / "table_ablations.csv")
        # seed replicates (full_500k_s2, ...) are averaged; bars show their min and max
        sc = t[t.model.str.match(r"^full_(100k|500k|2m|5m)(_main)?(_s\d)?$")].copy()
        sc["size"] = sc.model.str.extract(r"^full_(100k|500k|2m|5m)")[0]
        fig, ax = plt.subplots(figsize=(4.4, 3.2))
        for (split, var), g in sc.groupby(["split", "variant"]):
            a_ = g.groupby("size").agg(tri=("triangles", "mean"), m=("crps_mean", "mean"), lo=("crps_mean", "min"),
                                       hi=("crps_mean", "max"), n=("crps_mean", "size")).sort_values("tri")
            ax.errorbar(a_.tri, a_.m, yerr=[a_.m - a_.lo, a_.hi - a_.m], marker="o", capsize=2,
                        ls="-" if split == "test" else "--", label=f"{split}, {'raw' if var == 'raw' else 'calibrated (own s)'}")
        # capacity points are nudged left and right of 2M so they do not hide the seed bars
        extra = [("cap_small_2m", "v", "0.8M-param model, 2M", 0.85), ("cap_large_2m", "^", "21M-param model, 2M", 1.18),
                 ("mlp_5m", "x", "MLP (same prior), 5M", 1.0)]
        for m_, mk, lab_, dx in extra:
            g = t[(t.model == m_) & (t.split == "test") & (t.variant == "raw")]
            if len(g):
                ax.scatter(g.triangles * dx, g.crps_mean, marker=mk, color="black", zorder=5, label=f"{lab_}: test, raw")
        ax.set_xscale("log")
        ax.set_xlabel("synthetic training triangles")
        ax.set_ylabel("mean CRPS of total reserve")
        # legend below the axes: inside it covered the curves (second-round review)
        ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        fig.set_size_inches(4.6, 4.4)
        fig.tight_layout()
        fig.savefig(FIG / "fig_scaling.pdf", metadata={"CreationDate": None})
        plt.close(fig)
        ab = t[(t.split == "test") & (t.variant == "raw") & t.model.isin(["odp_2m", "odp_infl_2m", "full_2m", "paid_only_2m"])]
        fig, ax = plt.subplots(figsize=(4.5, 3))
        ax.bar(ab.model, ab.crps_mean, color=["#9b9b9b", "#c47a2c", "#1f4e79", "#8e4a8e"][: len(ab)])
        ax.set_ylabel("mean CRPS, test companies")
        ax.tick_params(axis="x", labelrotation=20)
        fig.tight_layout()
        fig.savefig(FIG / "fig_ablations.pdf", metadata={"CreationDate": None})
        plt.close(fig)

    # ---- boundary conditions
    parts = []
    for f, col in [("b2a_trend", "trend_group"), ("b3_long_tail", "line"), ("b4_negative", "neg_inc"), ("b5_size", "size")]:
        p = P4 / f"table_boundary_{f}.csv"
        if p.exists():
            d = pd.read_csv(p)
            parts.append(d.rename(columns={col: "subset"}))
    if parts:
        d = pd.concat(parts)
        d = d[d.subset != "undefined"]
        show = [LABEL[k] for k in ("pfn", "pfn_r8", "bf", "deep_triangle", "odp_bootstrap")]
        subsets = list(dict.fromkeys(d.subset))
        x = np.arange(len(subsets))
        fig, ax = plt.subplots(figsize=(9, 3))
        w = 0.8 / len(show)
        inv = {v: k for k, v in LABEL.items()}
        for k, meth in enumerate(show):
            vals = [d[(d.subset == s_) & (d.method == meth)].crps_mean.mean() for s_ in subsets]
            ax.bar(x + k * w, vals, w, label=meth, color=COLOR[inv[meth]])
        ax.set_xticks(x + 0.4 - w / 2)
        ax.set_xticklabels([s_.replace("_", " ") for s_ in subsets], rotation=20, fontsize=7)
        ax.set_ylabel("mean CRPS")
        ax.legend(fontsize=7, frameon=False, ncol=5)
        fig.tight_layout()
        fig.savefig(FIG / "fig_boundaries.pdf", metadata={"CreationDate": None})
        plt.close(fig)

    # ---- boundary 1: cold start (extension model, variable-length cold-start version)
    p = P4 / "table_coldstart.csv"
    if p.exists():
        d = pd.read_csv(p)
        d = d[d.split == "test"]
        meths = [("coldstart_pfn", "extension model", COLOR["pfn"]), ("coldstart_pfn_r8", "extension model, calibrated", COLOR["pfn_r8"]),
                 ("coldstart_bf", "BF (peer ELR)", COLOR["bf"]), ("coldstart_cl_peer_tail", "CL + peer tail (point)", COLOR["mack"])]
        ks = sorted(d.k.unique())
        x = np.arange(len(ks))
        w = 0.8 / len(meths)
        fig, ax = plt.subplots(figsize=(4.5, 3))
        for j, (m, lab, col) in enumerate(meths):
            ax.bar(x + j * w, [d[(d.k == k) & (d.method == m)].crps_mean.mean() for k in ks], w, label=lab, color=col)
        ax.set_xticks(x + 0.4 - w / 2)
        ax.set_xticklabels([f"latest {k} AYs observed" for k in ks])
        ax.set_ylabel("mean CRPS, test companies")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / "fig_coldstart.pdf", metadata={"CreationDate": None})
        plt.close(fig)

    # ---- boundary 1, full cold-start curve (post hoc): k = 1..10 retained accident years
    p = P4 / "table_coldstart_curve.csv"
    if p.exists():
        d = pd.read_csv(p)
        d = d[d.split == "test"]
        tt = d[["k", "method", "n", "crps_mean", "crps_median", "rre_median", "bias", "cover_95", "width_95", "in_training_support"]]
        latex(pct(tt.assign(in_training_support=tt.in_training_support.map({True: "yes", False: "no"})), ["cover_95"]),
              TEX / "table_coldstart_curve.tex",
              "Full cold-start curve (post hoc): test triangles truncated to the latest k accident years. "
              "The extension model was trained with k = 3 to 10; k = 1 and 2 are outside its training support. "
              "r8: interval scale factor s = 1.21, fitted on validation triangles truncated to k = 4 and 5 by the "
              "procedure specified before the cold-start evaluation (no test outcome used), and reused for every k; "
              "s143: the main model's validation-fitted factor 1.43; s10: fitted on validation triangles at k = 10.",
              "tab:coldstart_curve",
              {"n": "{:.0f}", "k": "{:.0f}", "cover_95": "{:.1f}"})
        lab = {"coldstart_pfn": ("extension model", COLOR["pfn"], "o", "-"),
               "coldstart_pfn_r8": ("+ calibration (s = 1.21, fixed)", COLOR["pfn_r8"], "s", "-"),
               "coldstart_pfn_s143": ("+ s = 1.43 (post hoc)", "#2a9d8f", "^", "--"),
               "coldstart_pfn_s10": ("+ s fitted at k = 10 (post hoc)", "#6c5b7b", "v", ":"),
               "coldstart_bf": ("BF (peer ELR)", COLOR["bf"], "D", "-"),
               "coldstart_cl_peer_tail": ("CL + peer tail (point)", COLOR["mack"], "x", "-")}
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3))
        for ax in axes:
            ax.axvspan(0.5, 2.5, color="#eeeeee", zorder=0)
        for m in ("coldstart_pfn", "coldstart_pfn_r8", "coldstart_bf", "coldstart_cl_peer_tail"):
            g = d[d.method == m].sort_values("k")
            axes[0].plot(g.k, g.crps_median, marker=lab[m][2], ls=lab[m][3], color=lab[m][1], label=lab[m][0])
        axes[0].set_ylabel("median CRPS, test companies")
        for m in ("coldstart_pfn", "coldstart_pfn_r8", "coldstart_pfn_s143", "coldstart_pfn_s10", "coldstart_bf"):
            g = d[d.method == m].sort_values("k")
            axes[1].plot(g.k, 100 * g.cover_95, marker=lab[m][2], ls=lab[m][3], color=lab[m][1], label=lab[m][0])
        axes[1].axhline(95, color="black", lw=0.6)
        axes[1].set_ylabel("95% interval coverage (%)")
        for ax in axes:
            ax.set_xlabel("latest k accident years observed")
            ax.set_xticks(sorted(d.k.unique()))
            ax.legend(fontsize=6.5, frameon=False)
        axes[0].text(1.5, axes[0].get_ylim()[1] * 0.97, "outside\ntraining\nsupport", ha="center", va="top", fontsize=6.5)
        fig.tight_layout()
        fig.savefig(FIG / "fig_coldstart_curve.pdf", metadata={"CreationDate": None})
        plt.close(fig)
    # ---- boundary 1, extension model minus BF with company-cluster intervals (post hoc, second-round review)
    p = P4 / "coldstart_vs_bf.csv"
    if p.exists():
        v = pd.read_csv(p)
        v = v[v.model == "pfn"]
        base = {"bf": ("BF, ELR risk only (pre-specified)", COLOR["bf"], "D", -0.12),
                "bf_param_process": ("BF + development-factor, ELR-median and process risk", "#6c5b7b", "o", 0.12)}
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
        for ax, (w, title) in zip(axes, (("tri", "triangle-weighted"), ("com", "company-weighted"))):
            ax.axvspan(0.5, 2.5, color="#eeeeee", zorder=0)
            ax.axhline(0, color="black", lw=0.6)
            for b_, (lab_, col, mk, dx) in base.items():
                g = v[v.baseline == b_].sort_values("k")
                ax.errorbar(g.k + dx, g[f"delta_{w}"], yerr=[g[f"delta_{w}"] - g[f"lo_{w}"], g[f"hi_{w}"] - g[f"delta_{w}"]],
                            marker=mk, ls="none", color=col, capsize=2, ms=4, label=lab_)
            ax.set_title(title, fontsize=8)
            ax.set_xlabel("latest k accident years observed")
            ax.set_xticks(sorted(v.k.unique()))
        axes[0].set_ylabel("mean CRPS: extension model minus BF")
        h, l_ = axes[0].get_legend_handles_labels()
        fig.legend(h, l_, loc="lower center", ncol=2, fontsize=6.5, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(FIG / "fig_coldstart_vs_bf.pdf", metadata={"CreationDate": None})
        plt.close(fig)
    p = P4 / "coldstart_bf_sensitivity.csv"
    if p.exists():
        t = pd.read_csv(p)
        t = t[t.method.isin(["pfn", "pfn_r8", "bf", "bf_peer_pattern", "bf_param", "bf_param_process"])]
        w = t.pivot_table(index="k", columns="method", values="crps_mean")[["pfn", "pfn_r8", "bf", "bf_peer_pattern", "bf_param", "bf_param_process"]]
        c = t.pivot_table(index="k", columns="method", values="cover_95")[["bf", "bf_param_process"]] * 100
        c.columns = [f"cover95_{x}" for x in c.columns]
        latex(w.join(c).reset_index(), TEX / "table_coldstart_bf_sensitivity.tex",
              "Cold-start BF sensitivity (post hoc): mean CRPS on test triangles truncated to the latest k "
              "accident years. bf: ELR uncertainty only (pre-specified); bf_peer_pattern: peer development pattern only; "
              "bf_param: adds resampling of peers and of the company's retained accident years (development-factor and "
              "ELR-median risk); bf_param_process: adds gamma process risk. Coverage of the 95% interval in %.",
              "tab:coldstart_bf_sensitivity", {"k": "{:.0f}", "cover95_bf": "{:.1f}", "cover95_bf_param_process": "{:.1f}"})

    # ---- boundary 2b: semi-synthetic calendar-year inflation step
    p = P4 / "table_boundary_b2b_inflation.csv"
    if p.exists():
        d = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=(4.5, 3))
        inv = {v: k for k, v in LABEL.items()}
        for k in ("pfn", "pfn_r8", "bf", "deep_triangle", "odp_bootstrap", "mack"):
            g = d[d.method == LABEL[k]].sort_values("f")
            ax.plot((g.f - 1) * 100, g.crps_mean, marker="o", label=LABEL[k], color=COLOR[inv[LABEL[k]]])
        ax.set_xticks([0, 5, 10])
        ax.set_xlabel("calendar-year inflation step injected (%)")
        ax.set_ylabel("mean CRPS, test companies")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / "fig_inflation.pdf", metadata={"CreationDate": None})
        plt.close(fig)

    # ---- conjugate analytic-posterior check (post hoc, reviewer P1)
    p = P4 / "conjugate_check.csv"
    if p.exists():
        d = pd.read_csv(p)
        rows = []
        for c, lab_ in [("w1_net_sd", "W1 / posterior sd, network"), ("w1_plugin_sd", "W1 / posterior sd, plug-in"),
                        ("mean_err_sd", "mean error / posterior sd"), ("sd_ratio", "sd ratio, network / exact"),
                        ("qerr_0.05", "5% quantile error / sd"), ("qerr_0.5", "median error / sd"),
                        ("qerr_0.95", "95% quantile error / sd"), ("qerr_0.995", "99.5% quantile error / sd"),
                        ("cond_cover_0.5", "exact mass in network 50% interval"), ("cond_cover_0.9", "exact mass in network 90% interval"),
                        ("cond_cover_0.95", "exact mass in network 95% interval")]:
            rows.append({"metric": lab_, "mean": d[c].mean(), "p10": d[c].quantile(0.1), "median": d[c].median(), "p90": d[c].quantile(0.9)})
        rows.append({"metric": "CRPS ratio, network / exact posterior", "mean": d.crps_net.mean() / d.crps_exact.mean(),
                     "p10": np.nan, "median": np.nan, "p90": np.nan})
        latex(pd.DataFrame(rows), TEX / "table_conjugate_check.tex",
              f"Analytic-posterior check (post hoc): a network with the ReservingPFN architecture trained only on a "
              f"conjugate Poisson-Gamma prior, compared with the exact posterior predictive of the total reserve on "
              f"{len(d):,} fresh triangles from that prior.", "tab:conjugate_check")
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3))
        bins = np.linspace(0, max(d.w1_plugin_sd.quantile(0.99), d.w1_net_sd.quantile(0.99)), 40)
        axes[0].hist(d.w1_net_sd, bins=bins, alpha=0.7, color=COLOR["pfn"], label="network")
        axes[0].hist(d.w1_plugin_sd, bins=bins, alpha=0.6, color=COLOR["bf"], label="plug-in (no parameter uncertainty)")
        axes[0].set_xlabel("W1 distance to exact posterior (posterior sd)")
        axes[0].set_ylabel("triangles")
        axes[0].legend(fontsize=7, frameon=False)
        taus = ["0.05", "0.25", "0.5", "0.75", "0.95", "0.995"]
        axes[1].boxplot([d[f"qerr_{t}"] for t in taus], showfliers=False)
        axes[1].set_xticks(range(1, len(taus) + 1))
        axes[1].set_xticklabels(taus)
        axes[1].axhline(0, color="black", lw=0.6)
        axes[1].set_xlabel("quantile level")
        axes[1].set_ylabel("network - exact quantile (post. sd)")
        fig.tight_layout()
        fig.savefig(FIG / "fig_conjugate_check.pdf", metadata={"CreationDate": None})
        plt.close(fig)

    # ---- large-claim behaviour (Phase 3, validation companies)
    sv = ROOT / "reports/phase3b_sanity_claim_type.csv"
    if sv.exists():
        d = pd.read_csv(sv)
        fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
        for ax, kind, title in [(axes[0], "A", "settled large claim (paid and incurred)"), (axes[1], "B", "open large claim (incurred only)")]:
            g = d[d.kind == kind].groupby("f")[["mean_ay", "var95_ay"]].median()
            ax.plot(g.index, g.mean_ay, marker="o", label="posterior mean")
            ax.plot(g.index, g.var95_ay, marker="s", label="95% VaR")
            ax.set_title(title, fontsize=8)
            ax.set_xlabel("claim added to AY 8 (share of EP)")
        axes[0].set_ylabel("AY 8 reserve (median of 30 triangles)")
        axes[0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / "fig_large_claim.pdf", metadata={"CreationDate": None})
        plt.close(fig)
    print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))
    print("tables:", sorted(p.name for p in TEX.glob("*.tex")))


if __name__ == "__main__":
    main()
