"""Company (GRCODE) cluster bootstrap and paid-only comparisons on the test set (reviewer request, post hoc).

Triangles of one company (all its lines and both data periods) move in and out of a bootstrap sample together.
For each pair (model, baseline) and loss, the paired difference d = loss_model - loss_baseline is averaged two ways:
triangle-weighted (each triangle counts once) and company-weighted (mean over companies of the company's mean d).
95% percentile intervals from B resamples of the test companies, for all test triangles and for each data period.
Also: paid-only ReservingPFN (ablation model paid_only_2m) against the paid-only baselines.
Outputs reports/phase4/cluster_bootstrap.csv, paid_only_comparison.csv and cluster_bootstrap.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import md_table  # noqa: E402
from src.eval.significance import diebold_mariano, holm, wilcoxon_p  # noqa: E402

B = 10_000
SEED = 20261261
KEY = ["vintage", "line", "grcode"]
BASELINES = ["mack", "odp_bootstrap", "bf", "bayes_csr", "bayes_csr_r4", "deep_triangle"]
PAID_BASELINES = ["mack", "odp_bootstrap", "bf", "bayes_csr", "bayes_csr_r4"]
OUT = ROOT / "reports/phase4"


def load() -> pd.DataFrame:
    main = pd.read_csv(OUT / "company_metrics.csv")
    main = main[main.split == "test"][KEY + ["method", "crps", "rre"]]
    ab = pd.read_csv(OUT / "ablations_company_metrics.csv")
    ab = ab[(ab.split == "test") & (ab.model == "paid_only_2m")]
    ab = ab.assign(method=np.where(ab.variant == "raw", "pfn_paid_only", "pfn_paid_only_r8"))[KEY + ["method", "crps", "rre"]]
    return pd.concat([main, ab], ignore_index=True)


def boot(d: np.ndarray, company: np.ndarray, rng: np.random.Generator) -> dict:
    codes, inv = np.unique(company, return_inverse=True)
    g = len(codes)
    s = np.bincount(inv, weights=d, minlength=g)
    n = np.bincount(inv, minlength=g).astype(float)
    m = s / n
    idx = rng.integers(0, g, size=(B, g))
    w = np.zeros((B, g))
    np.add.at(w, (np.repeat(np.arange(B), g), idx.ravel()), 1.0)
    tri = (w @ s) / (w @ n)
    com = (w @ m) / g
    out = {"n_triangles": len(d), "n_companies": g, "delta_tri": s.sum() / n.sum(), "delta_com": m.mean()}
    for name, x in (("tri", tri), ("com", com)):
        out[f"lo_{name}"], out[f"hi_{name}"] = np.percentile(x, [2.5, 97.5])
        out[f"share_ge0_{name}"] = float(np.mean(x >= 0))
    return out


def main() -> None:
    d = load()
    wide = {loss: d.pivot_table(index=KEY, columns="method", values=loss) for loss in ("crps", "rre")}
    rng = np.random.default_rng(SEED)
    pairs = [(m, b) for m in ("pfn", "pfn_r8") for b in BASELINES]
    pairs += [(m, b) for m in ("pfn_paid_only", "pfn_paid_only_r8") for b in PAID_BASELINES + ["deep_triangle"]]
    pairs += [("pfn", "pfn_paid_only"), ("pfn_r8", "pfn_paid_only_r8")]
    rows = []
    for loss, w in wide.items():
        for a, b in pairs:
            j = w[[a, b]].dropna().reset_index()
            for grp, sub in [("test_all", j)] + [(f"test_{v}", s) for v, s in j.groupby("vintage")]:
                diff = (sub[a] - sub[b]).to_numpy()
                r = boot(diff, sub.grcode.to_numpy(), rng)
                rows.append({"group": grp, "loss": loss, "model": a, "baseline": b, **r,
                             "p_wilcoxon": wilcoxon_p(sub[a].to_numpy(), sub[b].to_numpy()),
                             "p_dm": diebold_mariano(sub[a].to_numpy(), sub[b].to_numpy())[1]})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "cluster_bootstrap.csv", index=False)

    po = t[t.model.str.startswith("pfn_paid_only") & t.baseline.isin(PAID_BASELINES + ["deep_triangle"])].copy()
    po["p_dm_holm"] = np.nan
    po["p_wilcoxon_holm"] = np.nan
    for _, idx in po.groupby(["group", "loss", "model"]).groups.items():
        fam = po.loc[idx]
        fam = fam[fam.baseline.isin(PAID_BASELINES)]  # Holm family: the five paid-only comparators (CSR raw and R4)
        po.loc[fam.index, "p_dm_holm"] = holm(fam.p_dm.to_numpy())
        po.loc[fam.index, "p_wilcoxon_holm"] = holm(fam.p_wilcoxon.to_numpy())
    po.to_csv(OUT / "paid_only_comparison.csv", index=False)

    show = ["group", "loss", "model", "baseline", "n_triangles", "n_companies", "delta_tri", "lo_tri", "hi_tri",
            "delta_com", "lo_com", "hi_com"]
    md = ["# 公司整群 bootstrap 与只用已付对比（测试集；审稿意见要求，测试集打开后增加）", "",
          f"- 按 GRCODE 整群重抽 {B:,} 次（种子 {SEED}）；Δ = 模型损失 − 基准损失，负值表示模型更好。",
          "- tri：三角形等权；com：公司等权（先在公司内平均，再对公司平均）。区间为 2.5% 与 97.5% 百分位。",
          "- pfn_paid_only：消融模型 paid_only_2m（200 万个合成三角形，训练与推理都把已报案相关特征置 0）。", "",
          "## CRPS", "", md_table(t[t.loss == "crps"][show]), "", "## RRE", "", md_table(t[t.loss == "rre"][show]), "",
          "## 只用已付 PFN 对比只用已付的基准（含 Holm，检验族为 5 个只用已付的比较）", "",
          md_table(po[["group", "loss", "model", "baseline", "n_triangles", "delta_tri", "lo_tri", "hi_tri",
                       "p_wilcoxon", "p_dm", "p_wilcoxon_holm", "p_dm_holm"]]), ""]
    (OUT / "cluster_bootstrap.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))
    print(md_table(t[(t.loss == "crps") & (t.group == "test_all")][show]))


if __name__ == "__main__":
    main()
