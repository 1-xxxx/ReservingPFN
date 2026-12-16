"""Reviewer-requested analyses on the saved predictions (post hoc; no new training, nothing is selected on test).

A3 strict out-of-time R8: refit s on the 1988-1997 validation triangles only, score the 1998-2007 test triangles
   (and the reverse direction). The Phase 2 prior itself was designed with validation triangles of both periods.
A4 coherence of the accident-year and total queries: E[r_total] against sum_i EP_i E[r_i] / sum_i EP_i.
A5 tail metrics on the test set: pinball at 0.99 and 0.995, exceedance rates of the 99% and 99.5% upper quantiles
   (Wilson and company cluster bootstrap intervals), threshold-weighted CRPS with w(z) = 1{z >= t}, t the line's
   90% quantile of the validation r_total (computed as the CRPS of max(X, t) against max(y, t)).
Outputs in reports/phase4/: review_oot_r8.csv, review_coherence.csv, review_tail_metrics.csv,
review_tail_company.csv and review_extras.md.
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

from scripts.eval_pfn_validation import md_table  # noqa: E402
from scripts.run_phase4_test import BASELINES, P1_RUN, R4_MIN_CELLS, load_all, targets  # noqa: E402
from scripts.train_pfn import load_bar  # noqa: E402
from src.data.pipeline import Phase0Config  # noqa: E402
from src.eval.calibration import ScaledBar, fit_scale  # noqa: E402
from src.model.bar_distribution import BarDistribution  # noqa: E402

OUT = ROOT / "reports/phase4"
SEED = 20261262
N_Q = 2000  # equal-weight quantile draws used for the PFN sample-based tail CRPS
TAIL_TAUS = (0.99, 0.995)


def crps_samples(x: np.ndarray, y: float) -> float:
    x = np.sort(x[np.isfinite(x)])
    n = x.size
    if n == 0:
        return np.nan
    i = np.arange(1, n + 1)
    return float(np.mean(np.abs(x - y)) - np.sum((2 * i - n - 1) * x) / n**2)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def cluster_ci(x: np.ndarray, company: np.ndarray, rng, b: int = 10_000) -> tuple[float, float]:
    codes, inv = np.unique(company, return_inverse=True)
    s = np.bincount(inv, weights=x, minlength=len(codes))
    n = np.bincount(inv, minlength=len(codes)).astype(float)
    idx = rng.integers(0, len(codes), size=(b, len(codes)))
    est = s[idx].sum(1) / n[idx].sum(1)
    return tuple(np.percentile(est, [2.5, 97.5]))


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs/phase3_pfn.yaml").read_text(encoding="utf-8"))
    s_main = float(yaml.safe_load((ROOT / "configs/phase4_r8.yaml").read_text(encoding="utf-8"))["s"])
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    obs, meta = load_all(p0.processed_dir)
    z = np.load(OUT / "pfn_predictions.npz", allow_pickle=True)
    assert (z["grcode"] == meta.grcode.to_numpy()).all() and (z["split"] == meta.split.to_numpy()).all()
    logits = torch.as_tensor(z["logits"])
    y = targets(p0.processed_dir, meta)
    bar = load_bar(cfg)
    val, test = (meta.split == "validation").to_numpy(), (meta.split == "test").to_numpy()
    rng = np.random.default_rng(SEED)
    md = ["# 应审稿意见增加的分析（测试集打开后，事后分析；不用于选择模型）", ""]

    # ---- A3 strict out-of-time R8 ----------------------------------------------------------------
    rows = []
    vint = meta.vintage.to_numpy()
    for fit_v, eval_v in (("cas_1988_1997", "cas_1998_2007"), ("cas_1998_2007", "cas_1988_1997")):
        fm, em = val & (vint == fit_v), test & (vint == eval_v)
        s_v, _ = fit_scale(bar, logits[fm], y[fm])
        yt = torch.as_tensor(y[em], dtype=torch.float32)
        # fit metadata per variant: raw fits nothing; the pre-registered s = 1.43 was fitted on both periods' validation
        # triangles (all 135); the out-of-time s on one period's validation triangles only
        fits = {"raw": ("-", 0), "r8_pooled_validation": ("cas_1988_1997 + cas_1998_2007 validation", int(val.sum())),
                f"r8_{fit_v}_validation_only": (fit_v + " validation", int(fm.sum()))}
        for name, s in (("raw", None), ("r8_pooled_validation", s_main), (f"r8_{fit_v}_validation_only", s_v)):
            b = bar if s is None else ScaledBar(bar, s)
            lg = logits[em]
            crps = b.crps(lg, yt.view(-1, 1).expand(-1, lg.shape[1]).contiguous())[:, -1].numpy()
            lo, hi = b.quantile(lg, 0.025)[:, -1].numpy(), b.quantile(lg, 0.975)[:, -1].numpy()
            lo9, hi9 = b.quantile(lg, 0.05)[:, -1].numpy(), b.quantile(lg, 0.95)[:, -1].numpy()
            rows.append({"fit_on": fits[name][0], "evaluate_on": eval_v + " test",
                         "variant": name, "s": s, "n_fit": fits[name][1], "n_eval": int(em.sum()),
                         "crps_mean": crps.mean(), "crps_median": float(np.median(crps)),
                         "cover_90": float(np.mean((y[em] >= lo9) & (y[em] <= hi9))),
                         "cover_95": float(np.mean((y[em] >= lo) & (y[em] <= hi))), "width_95": float(np.mean(hi - lo))})
    oot = pd.DataFrame(rows)
    oot.to_csv(OUT / "review_oot_r8.csv", index=False)
    md += ["## A3 严格跨期的 R8", "", "R8 系数只用一个数据期的验证集拟合，在另一个数据期的测试集上评估。Phase 2 先验在设计时看过两个数据期的验证集公司，所以先验这一层不是严格跨期。", "",
           md_table(oot), ""]

    # ---- A4 coherence ------------------------------------------------------------------------------
    ep = np.stack([o.ep_net for o in obs]).astype(float)
    with torch.no_grad():
        mean = bar.mean(logits).numpy()  # (n, 10): AY2..AY10, total
        med = bar.quantile(logits, 0.5).numpy()
    ay_sum_mean = (ep[:, 1:] * mean[:, :9]).sum(1) / ep.sum(1)
    ay_sum_med = (ep[:, 1:] * med[:, :9]).sum(1) / ep.sum(1)
    coh = meta[["vintage", "line", "grcode", "split", "stratum"]].assign(
        y=y, total_mean=mean[:, 9], ay_sum_mean=ay_sum_mean, total_median=med[:, 9], ay_sum_median=ay_sum_med)
    coh["diff_mean"] = coh.total_mean - coh.ay_sum_mean
    coh["rel_diff_mean"] = coh.diff_mean.abs() / coh.total_mean.abs().clip(lower=1e-6)
    coh.to_csv(OUT / "review_coherence.csv", index=False)
    crow = []
    for split in ("validation", "test"):
        c = coh[coh.split == split]
        crow.append({"split": split, "n": len(c), "mean_diff": c.diff_mean.mean(), "median_abs_diff": c.diff_mean.abs().median(),
                     "p90_abs_diff": c.diff_mean.abs().quantile(0.9), "max_abs_diff": c.diff_mean.abs().max(),
                     "median_rel_diff": c.rel_diff_mean.median(), "p90_rel_diff": c.rel_diff_mean.quantile(0.9),
                     "rre_mean_total_query": (c.total_mean - c.y).abs().mean(), "rre_mean_ay_sum": (c.ay_sum_mean - c.y).abs().mean(),
                     "rre_median_total_query": (c.total_median - c.y).abs().median(),
                     "rre_median_ay_sum_of_medians": (c.ay_sum_median - c.y).abs().median()})
    ct = pd.DataFrame(crow)
    md += ["## A4 事故年查询与总量查询的一致性", "",
           "两种总量点估计：总量查询的均值，以及按保费加权的事故年查询均值之和（均值可加，中位数不可加，中位数之和只作参考）。差值单位为准备金率。", "",
           md_table(ct), ""]
    # extreme cases (second-round review): |difference| > 0.1 on test triangles, and which query is closer to the truth
    ex = coh[(coh.split == "test") & (coh.diff_mean.abs() > 0.1)].copy()
    ex["closer"] = np.where((ex.total_mean - ex.y).abs() < (ex.ay_sum_mean - ex.y).abs(), "total query", "AY sum")
    ex = ex.reindex(ex.diff_mean.abs().sort_values(ascending=False).index)
    tst = coh[coh.split == "test"]
    n_total_closer = int(((tst.total_mean - tst.y).abs() < (tst.ay_sum_mean - tst.y).abs()).sum())
    md += [f"### |差值| > 0.1 的测试集三角形（{len(ex)} 个；全部 {len(tst)} 个测试集三角形中，总量查询更接近真实值的有 {n_total_closer} 个）", "",
           md_table(ex[["vintage", "line", "grcode", "stratum", "y", "total_mean", "ay_sum_mean", "diff_mean", "closer"]]
                    .astype({"grcode": str})), ""]

    # ---- A5 tail metrics ---------------------------------------------------------------------------
    thr = meta[val].assign(y=y[val]).groupby("line").y.quantile(0.9).to_dict()
    tm = meta[test].reset_index(drop=True)
    yt_np = y[test]
    t_line = tm.line.map(thr).to_numpy()
    u = (np.arange(N_Q) + 0.5) / N_Q
    comp = []
    lg = logits[test]
    bar1 = BarDistribution(bar.edges[-1:].clone(), bar.tail_scale[-1:].clone())  # total query only
    lg1 = lg[:, -1:, :].contiguous()
    for name, b, b1 in (("pfn", bar, bar1), ("pfn_r8", ScaledBar(bar, s_main), ScaledBar(bar1, s_main))):
        with torch.no_grad():
            qd = np.concatenate([b1.quantile(lg1, torch.as_tensor(u[k:k + 200], dtype=torch.float32).view(-1, 1, 1))[..., 0].numpy()
                                 for k in range(0, N_Q, 200)], axis=0).T  # (n, N_Q)
            qt = {t: b.quantile(lg, t)[:, -1].numpy() for t in TAIL_TAUS}
        for i in range(len(tm)):
            r = {"method": name, **tm.loc[i, ["vintage", "line", "grcode"]].to_dict()}
            for t in TAIL_TAUS:
                d = yt_np[i] - qt[t][i]
                r[f"pinball_{t:g}"], r[f"exceed_{t:g}"] = max(t * d, (t - 1) * d), float(yt_np[i] > qt[t][i])
            r["tw_crps"] = crps_samples(np.maximum(qd[i], t_line[i]), max(yt_np[i], t_line[i]))
            comp.append(r)
    p1 = pd.read_csv(ROOT / "reports/phase4/company_metrics.csv")
    mk = p1[(p1.method == "mack")].set_index(["vintage", "line", "grcode"])
    ep_tot = mk.ep_total
    cl_pt = mk.point_lr
    npos = mk.n_pos_paid
    if not (P1_RUN / "predictions").exists():  # clean checkout: Phase 1 samples are not committed
        old = pd.read_csv(OUT / "review_tail_company.csv")
        comp += old[~old.method.isin(["pfn", "pfn_r8"])].to_dict("records")
    for m in ((*BASELINES, "bayes_csr_r4") if (P1_RUN / "predictions").exists() else ()):
        src = "bayes_csr" if m == "bayes_csr_r4" else m
        for (v, ln), grp in tm.groupby(["vintage", "line"]):
            zz = np.load(P1_RUN / "predictions" / v / ln / f"{src}.npz", allow_pickle=True)
            pos = {int(g): k for k, g in enumerate(zz["grcode"])}
            for i in grp.index:
                key = (v, ln, int(tm.at[i, "grcode"]))
                smp = zz["total_samples"][pos[key[2]]] / ep_tot.loc[key]
                if m == "bayes_csr_r4" and npos.loc[key] < R4_MIN_CELLS:
                    smp = np.array([cl_pt.loc[key]])
                smp = smp[np.isfinite(smp)]
                r = {"method": m, "vintage": v, "line": ln, "grcode": key[2]}
                for t in TAIL_TAUS:
                    q = float(np.quantile(smp, t)) if smp.size else np.nan
                    d = yt_np[i] - q
                    r[f"pinball_{t:g}"], r[f"exceed_{t:g}"] = max(t * d, (t - 1) * d), float(yt_np[i] > q)
                r["tw_crps"] = crps_samples(np.maximum(smp, t_line[i]), max(yt_np[i], t_line[i]))
                comp.append(r)
    tc = pd.DataFrame(comp)
    tc.to_csv(OUT / "review_tail_company.csv", index=False)
    trow = []
    for m, g in tc.groupby("method", sort=False):
        r = {"method": m, "n": len(g), "pinball_0.99": g["pinball_0.99"].mean(), "pinball_0.995": g["pinball_0.995"].mean(),
             "tw_crps_mean": g.tw_crps.mean()}
        for t in TAIL_TAUS:
            k = int(g[f"exceed_{t:g}"].sum())
            r[f"exceed_{t:g}"] = k / len(g)
            r[f"exceed_{t:g}_wilson"] = "[{:.3f}, {:.3f}]".format(*wilson(k, len(g)))
            r[f"exceed_{t:g}_cluster"] = "[{:.3f}, {:.3f}]".format(*cluster_ci(g[f"exceed_{t:g}"].to_numpy(), g.grcode.to_numpy(), rng))
        trow.append(r)
    tt = pd.DataFrame(trow)
    tt.to_csv(OUT / "review_tail_metrics.csv", index=False)
    md += ["## A5 尾部指标（测试集 750 个三角形）", "",
           f"- 上尾加权 CRPS 的阈值 t 为各险种验证集 r_total 的 90% 分位数：{ {k: round(v, 4) for k, v in thr.items()} }。",
           "- 超出率的期望值：0.99 分位为 1%，0.995 分位为 0.5%。区间：Wilson（把三角形当独立样本）与按公司整群 bootstrap（1 万次）。",
           f"- PFN 的尾部 CRPS 用 {N_Q} 个等权分位点近似；基准方法用 Phase 1 保存的 4000 次抽样。", "", md_table(tt), ""]
    (OUT / "review_extras.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
