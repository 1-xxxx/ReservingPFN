"""Sparse-triangle failure diagnostic (reviewer item P2, post hoc).

R3 sparse stratum: at most 27 positive cumulative paid cells in the upper triangle. For each sparse triangle the
script lists the PFN and baseline results, and it measures how often the frozen Phase 2 prior produces triangles
that sparse (200,000 fresh prior draws, fixed seed), against the share among the real validation triangles.
Outputs reports/phase4/sparse_diagnostic.csv and sparse_diagnostic.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import SPARSE_MAX_POSITIVE_CELLS, md_table  # noqa: E402
from src.prior_engine.generator import PriorConfig, generate  # noqa: E402

OUT = ROOT / "reports/phase4"
N_PRIOR, SEED = 200_000, 20261263
PAID_CUM_COL = 4


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs/phase3_pfn.yaml").read_text(encoding="utf-8"))
    prior = PriorConfig.from_dict(yaml.safe_load((ROOT / cfg["prior_config"]).read_text(encoding="utf-8"))["prior"])
    gen = torch.Generator().manual_seed(SEED)
    npos, ytot = [], []
    for k in range(0, N_PRIOR, 10_000):
        b = generate(prior, 10_000, gen)
        npos.append((b.tokens[:, :, PAID_CUM_COL] > 0).sum(1).numpy())
        ytot.append(b.target_r_total.numpy())
    npos, ytot = np.concatenate(npos), np.concatenate(ytot)

    m = pd.read_csv(OUT / "company_metrics.csv")
    key = ["vintage", "line", "grcode"]
    real = m[m.method == "pfn"][key + ["split", "n_pos_paid", "stratum", "ep_total", "true_reserve_lr"]]
    share = {
        "prior": float(np.mean(npos <= SPARSE_MAX_POSITIVE_CELLS)),
        "validation": float(np.mean(real[real.split == "validation"].n_pos_paid <= SPARSE_MAX_POSITIVE_CELLS)),
        "test": float(np.mean(real[real.split == "test"].n_pos_paid <= SPARSE_MAX_POSITIVE_CELLS)),
    }
    q = np.percentile(npos, [0.5, 1, 5, 25, 50])

    sp = m[(m.split == "test") & (m.stratum == "sparse")]
    wide = sp.pivot_table(index=key, columns="method", values=["crps", "point_lr", "pit"])
    det = real.set_index(key).loc[wide.index][["n_pos_paid", "ep_total", "true_reserve_lr"]]
    det["prior_share_at_most_this_sparse"] = [float(np.mean(npos <= n)) for n in det.n_pos_paid]
    for meth in ("pfn", "pfn_r8", "bf", "deep_triangle", "mack"):
        det[f"crps_{meth}"] = wide[("crps", meth)]
    for meth in ("pfn", "bf", "deep_triangle"):
        det[f"point_{meth}"] = wide[("point_lr", meth)]
    det["pit_pfn"] = wide[("pit", "pfn")]
    ab = pd.read_csv(OUT / "ablations_company_metrics.csv")
    ab = ab[(ab.split == "test") & (ab.variant == "raw")].pivot_table(index=key, columns="model", values="crps")
    for mdl in ("paid_only_2m", "full_500k", "full_2m"):
        det[f"crps_{mdl}"] = ab.loc[det.index, mdl]
    det = det.reset_index().sort_values("crps_pfn", ascending=False)
    det.to_csv(OUT / "sparse_diagnostic.csv", index=False)

    summ = pd.DataFrame([{"method": c.replace("crps_", ""), "crps_mean": det[c].mean(), "crps_median": det[c].median()}
                         for c in det.columns if c.startswith("crps_")])
    worst = det.head(3)
    contrib = det.crps_pfn.head(3).sum() / det.crps_pfn.sum()
    md = ["# 稀疏三角形失效诊断（测试集；事后分析）", "",
          f"- 稀疏的定义（R3）：上三角累计已付为正的单元格 ≤ {SPARSE_MAX_POSITIVE_CELLS} 个（共 55 个）。",
          f"- 稀疏三角形所占比例：冻结先验 {share['prior']:.4f}（{N_PRIOR:,} 次新抽样），验证集 {share['validation']:.4f}，测试集 {share['test']:.4f}。",
          f"- 先验下正单元格数的分位数（0.5%、1%、5%、25%、50%）：{', '.join(f'{x:g}' for x in q)}。",
          f"- 稀疏测试三角形共 {len(det)} 个；CRPS 最差的 3 个贡献了 PFN 稀疏层 CRPS 总和的 {contrib:.1%}。", "",
          "## 各方法在稀疏层上的 CRPS", "", md_table(summ), "", "## 逐个三角形", "", md_table(det), ""]
    (OUT / "sparse_diagnostic.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))
    print(md_table(summ))
    print(md_table(det[key + ["n_pos_paid", "ep_total", "true_reserve_lr", "prior_share_at_most_this_sparse", "crps_pfn", "crps_bf",
                              "crps_deep_triangle", "point_pfn", "point_bf", "pit_pfn"]]))


if __name__ == "__main__":
    main()
