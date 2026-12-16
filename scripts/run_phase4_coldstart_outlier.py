"""Cold-start comparator outlier: trace and sensitivity (post hoc, second-round review of 2026-12-16).

At k = 6 one test triangle dominates the mean CRPS of chain ladder with peer tail. This script
1. finds, for every k, the triangle with the largest chain-ladder CRPS and its share of the total;
2. traces that triangle at k = 6: the retained rows of the paid triangle, every development factor (own or peer,
   with its numerator and denominator), the cumulative factors, the chain-ladder reserve per accident year, the
   premium denominator and the target;
3. repeats the cold-start means without that one triangle (all methods, every k) as a sensitivity analysis.
The full-sample results stay the primary ones. Only committed per-triangle metrics and the observed upper triangle
of the flagged company are read; no prediction is changed.
Outputs: reports/phase4/coldstart_outlier.md, coldstart_outlier_trace.csv, coldstart_outlier_sensitivity.csv.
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
from scripts.run_phase4_coldstart import LATEST, N, peer_factors, validation_peers  # noqa: E402
from scripts.run_phase4_test import load_all  # noqa: E402
from src.data.pipeline import Phase0Config, load_targets  # noqa: E402

OUT = ROOT / "reports/phase4"
KEY = ["vintage", "line", "grcode"]
K_TRACE = 6
METHODS = ["coldstart_pfn", "coldstart_pfn_r8", "coldstart_bf", "coldstart_cl_peer_tail"]


def main() -> None:
    d = pd.read_csv(OUT / "coldstart_curve_company_metrics.csv", low_memory=False)
    d = d[(d.split == "test") & d.method.isin(METHODS)]
    cl = d[d.method == "coldstart_cl_peer_tail"]
    top = []
    for k, g in cl.groupby("k"):
        i = g.crps.idxmax()
        top.append({"k": k, **{c: g.at[i, c] for c in KEY}, "true_reserve_lr": g.at[i, "true_reserve_lr"],
                    "cl_point_lr": g.at[i, "point_lr"], "cl_crps": g.at[i, "crps"], "share_of_cl_crps_sum": g.at[i, "crps"] / g.crps.sum()})
    top = pd.DataFrame(top)
    flag = top[top.k == K_TRACE].iloc[0]
    v, ln, gc = flag.vintage, flag.line, int(flag.grcode)

    # ---- trace at k = 6
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    obs, meta = load_all(p0.processed_dir)
    o = next(x for x, (_, m) in zip(obs, meta.iterrows()) if m.vintage == v and m.line == ln and int(m.grcode) == gc and m.split == "test")
    pf = peer_factors(validation_peers(obs, meta, v, ln))
    cum = np.asarray(o.paid_cum, float)
    rows_k = np.arange(N - K_TRACE, N)
    fac = []
    for j in range(N - 1):
        r = rows_k[rows_k <= N - 2 - j]
        a, b = (cum[r, j], cum[r, j + 1]) if r.size else (np.array([]), np.array([]))
        ok = np.isfinite(a) & np.isfinite(b)
        own = bool(r.size and ok.any() and a[ok].sum() > 0)
        fac.append({"dev": f"{j + 1}-{j + 2}", "source": "own retained rows" if own else "validation peers",
                    "rows_used": ",".join(str(int(x) + 1) for x in r[ok]) if own else "-",
                    "numerator": b[ok].sum() if own else np.nan, "denominator": a[ok].sum() if own else np.nan,
                    "factor": b[ok].sum() / a[ok].sum() if own else pf[j], "peer_factor": pf[j]})
    fac = pd.DataFrame(fac)
    f = fac.factor.to_numpy()
    t = load_targets(p0.processed_dir, v, ln)
    pos = {int(c): n for n, c in enumerate(t["grcode"])}[gc]
    ay = []
    for a in rows_k:
        cdf = float(np.prod(f[LATEST[a]:]))
        lat = float(np.nan_to_num(cum[a, LATEST[a]]))
        ay.append({"accident_year": int(a) + 1, "latest_dev": int(LATEST[a]) + 1, "latest_paid": lat, "cdf_to_10": cdf,
                   "cl_reserve": lat * (cdf - 1.0), "ep": float(o.ep_net[a]), "true_reserve": float(t["reserve"][pos][a])})
    ay = pd.DataFrame(ay)
    ep_k = ay.ep.sum()
    paid_rows = pd.DataFrame(cum[rows_k], index=[f"AY{a + 1}" for a in rows_k], columns=[f"d{j + 1}" for j in range(N)])
    trace = pd.concat([fac.assign(table="factors"), ay.assign(table="accident_years")], ignore_index=True)
    trace.to_csv(OUT / "coldstart_outlier_trace.csv", index=False)

    # ---- sensitivity: drop the flagged triangle (all k)
    sens = []
    drop = (d.vintage == v) & (d.line == ln) & (d.grcode == gc)
    for k, g in d.groupby("k"):
        for m in METHODS:
            full, red = g[g.method == m], g[(g.method == m) & ~drop.loc[g.index]]
            sens.append({"k": k, "method": m, "n_full": len(full), "crps_mean_full": full.crps.mean(),
                         "n_without": len(red), "crps_mean_without": red.crps.mean(),
                         "rre_mean_full": full.rre.mean(), "rre_mean_without": red.rre.mean()})
    sens = pd.DataFrame(sens)
    sens.to_csv(OUT / "coldstart_outlier_sensitivity.csv", index=False)
    wide = sens.pivot_table(index="k", columns="method", values=["crps_mean_full", "crps_mean_without"])
    wide.columns = [f"{a.replace('crps_mean_', '')}:{b.replace('coldstart_', '')}" for a, b in wide.columns]

    # ---- k = 1: the target itself has an extreme value (tiny premium of the one retained accident year)
    g1 = d[d.k == 1]
    j = g1[g1.method == "coldstart_bf"].true_reserve_lr.abs().idxmax()
    v1, ln1, gc1 = g1.at[j, "vintage"], g1.at[j, "line"], int(g1.at[j, "grcode"])
    hit = (g1.vintage == v1) & (g1.line == ln1) & (g1.grcode == gc1)
    k1 = []
    for m in METHODS:
        gm = g1[g1.method == m]
        hm = gm[hit.loc[gm.index]]
        k1.append({"method": m, "crps_on_triangle": float(hm.crps.iloc[0]), "share_of_crps_sum": float(hm.crps.iloc[0] / gm.crps.sum()),
                   "crps_mean_full": gm.crps.mean(), "crps_mean_without": gm[~hit.loc[gm.index]].crps.mean(),
                   "crps_median_full": gm.crps.median(), "bias_full": gm.error.mean(), "bias_without": gm[~hit.loc[gm.index]].error.mean()})
    k1 = pd.DataFrame(k1)
    k1.to_csv(OUT / "coldstart_outlier_k1.csv", index=False)

    lr_cl = ay.cl_reserve.sum() / ep_k
    md = ["# 冷启动比较方法的极端值：追查与敏感性分析（测试集打开后，第二轮审稿意见，post hoc）", "",
          "全样本结果仍是主结果；这里只解释极端值的来源，并给出剔除它之后的均值。", "",
          "## 每个 k 下链梯法 CRPS 最大的三角形", "", md_table(top.astype({"k": str, "grcode": str})), "",
          f"## 追查：{v}，{ln}，GRCODE {gc}，k = {K_TRACE}", "",
          f"- 分母（保留的 {K_TRACE} 个事故年的保费之和）：{ep_k:,.0f}；真实准备金率 {flag.true_reserve_lr:.4f}；"
          f"链梯法准备金率 {lr_cl:.2f}。", "",
          "保留行的累计已付（上三角）：", "", md_table(paid_rows.reset_index().rename(columns={"index": "row"})), "",
          "进展因子（自身保留行能估计的用自身，否则用验证集同业）：", "", md_table(fac), "",
          "各事故年：", "", md_table(ay.astype({"accident_year": str, "latest_dev": str})), "",
          "## 剔除该三角形后的 CRPS 均值（所有 k）", "", md_table(wide.reset_index().astype({"k": str})), "",
          f"## k = 1 的目标极端值：{v1}，{ln1}，GRCODE {gc1}（真实准备金率 {g1.at[j, 'true_reserve_lr']:.2f}）", "",
          "只保留一个事故年时，分母只有该事故年的保费；保费很小时目标值会极端。下表为各方法在这个三角形上的 CRPS、"
          "它占该方法 k = 1 CRPS 总和的比例，以及剔除它前后的均值与偏差。", "", md_table(k1), ""]
    (OUT / "coldstart_outlier.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
