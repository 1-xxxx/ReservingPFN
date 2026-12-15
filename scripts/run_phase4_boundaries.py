"""Phase 4 boundary conditions 2a, 3, 4, 5 (slices of the one-time test evaluation) and the 2b summary.

Reads reports/phase4/company_metrics.csv (written by run_phase4_test.py) and, if present,
reports/phase4/boundary2_inflation_company_metrics.csv. Subsets are defined from upper triangles and premiums
only (docs/phase4_plan.md). Writes reports/phase4/boundaries.md and table_boundary_*.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import md_table  # noqa: E402
from scripts.run_phase4_test import LABEL, summarise  # noqa: E402
from src.data.pipeline import Phase0Config, observed_triangles  # noqa: E402
from src.data.schedule_p import LINES, UPPER_MASK  # noqa: E402
from src.prior_engine.ppc import VINTAGES  # noqa: E402

OUT = ROOT / "reports/phase4"
ORDER = list(LABEL)


def trend_change(paid_cum: np.ndarray) -> float:
    """|log(actual / chain-ladder expected)| of paid increments on the last 3 observed diagonals (upper triangle only)."""
    c = np.where(UPPER_MASK, paid_cum, np.nan)
    f = np.full(9, np.nan)
    for j in range(9):
        rows = np.isfinite(c[:, j]) & np.isfinite(c[:, j + 1])
        den = c[rows, j].sum()
        f[j] = c[rows, j + 1].sum() / den if den > 0 else np.nan
    act = exp = 0.0
    for i in range(10):
        for j in range(1, 10):
            if 8 <= i + j + 1 <= 10 and np.isfinite(c[i, j]) and np.isfinite(f[j - 1]):
                act += c[i, j] - c[i, j - 1]
                exp += c[i, j - 1] * (f[j - 1] - 1.0)
    if act <= 0 or exp <= 0:
        return np.nan
    return float(abs(np.log(act / exp)))


def tab(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    t = summarise(df, by + ["method"])
    t["_o"] = t.method.map(ORDER.index)
    t = t.sort_values(by + ["_o"]).drop(columns="_o")
    t["method"] = t.method.map(LABEL)
    return t


def main() -> None:
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    m = pd.read_csv(OUT / "company_metrics.csv")
    test = m[m.split == "test"].copy()

    stat = []
    for v in VINTAGES:
        for ln in LINES:
            obs, split = observed_triangles(p0.processed_dir, v, ln)
            for o, sp in zip(obs, split):
                if sp == "test":
                    stat.append({"vintage": v, "line": ln, "grcode": int(o.grcode), "trend_change": trend_change(o.paid_cum)})
    stat = pd.DataFrame(stat)
    cut = stat.trend_change.quantile(2 / 3)
    stat["trend_group"] = np.where(stat.trend_change >= cut, "high_trend_change", "rest")
    stat.loc[stat.trend_change.isna(), "trend_group"] = "undefined"
    test = test.merge(stat, on=["vintage", "line", "grcode"], how="left")
    ep = test[test.method == "pfn"][["vintage", "line", "grcode", "ep_total"]].copy()
    ep["size"] = pd.qcut(ep.ep_total, 3, labels=["small", "medium", "large"]).astype(str)
    test = test.merge(ep[["vintage", "line", "grcode", "size"]], on=["vintage", "line", "grcode"])
    test["neg_inc"] = np.where(test.neg_paid_inc, "negative_increments", "no_negative_increments")

    tables = {
        "b2a_trend": ("边界 2a：日历年趋势变化（真实子集，测试集）", tab(test, ["trend_group"])),
        "b3_long_tail": ("边界 3：长尾险种（测试集）", tab(test[test.line.isin(["medmal", "wkcomp"])], ["line"])),
        "b4_negative": ("边界 4：负增量（测试集）", tab(test, ["neg_inc"])),
        "b5_size": ("边界 5：公司体量（测试集，按 10 年保费三等分）", tab(test, ["size"])),
    }
    md = ["# Phase 4 边界条件（自动生成）", "",
          f"- 边界 2a 的“高趋势变化”子集：最近 3 条对角线已付增量相对链梯法期望的 |log(A/E)| ≥ {cut:.3f}（测试集前三分之一）",
          f"- 体量三等分的保费分界：{ep.ep_total.quantile(1 / 3):,.0f} 和 {ep.ep_total.quantile(2 / 3):,.0f}（千美元）", ""]
    for k, (title, t) in tables.items():
        t.to_csv(OUT / f"table_boundary_{k}.csv", index=False)
        md += [f"## {title}", "", md_table(t), ""]
    inf = OUT / "boundary2_inflation_company_metrics.csv"
    if inf.exists():
        d = pd.read_csv(inf)
        base = test[test.method.isin(d.method.unique())].assign(f=1.0)
        both = pd.concat([base[d.columns.intersection(base.columns)], d], ignore_index=True)
        t = both.groupby(["f", "method"], sort=False).agg(
            n=("crps", "size"), rre_median=("rre", "median"), bias=("error", "mean"), crps_mean=("crps", "mean"),
            crps_median=("crps", "median"), cover_95=("cover_95", "mean"), width_95=("width_95", "mean")).reset_index()
        t["_o"] = t.method.map(ORDER.index)
        t = t.sort_values(["f", "_o"]).drop(columns="_o")
        t["method"] = t.method.map(LABEL)
        t.to_csv(OUT / "table_boundary_b2b_inflation.csv", index=False)
        md += ["## 边界 2b：半合成日历年通胀阶跃（测试集；Bayes CSR 只在 Commercial Auto 与 Workers' Comp 上）", "",
               "f = 1 为未注入的主结果（同一批三角形）。", "", md_table(t), ""]
        csr_lines = ["comauto", "wkcomp"]
        sub = both[both.line.isin(csr_lines)]
        t2 = sub.groupby(["f", "method"], sort=False).agg(n=("crps", "size"), rre_median=("rre", "median"),
                                                          crps_mean=("crps", "mean"), cover_95=("cover_95", "mean")).reset_index()
        t2["_o"] = t2.method.map(ORDER.index)
        t2 = t2.sort_values(["f", "_o"]).drop(columns="_o")
        t2["method"] = t2.method.map(LABEL)
        md += ["### 只看 Commercial Auto 与 Workers' Comp（全部方法可比）", "", md_table(t2), ""]
    (OUT / "boundaries.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
