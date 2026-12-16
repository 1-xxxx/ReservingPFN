"""Monte Carlo precision of the cold-start cluster-bootstrap intervals (third-round review, post hoc).

The cold-start intervals of the extension model against BF use 10,000 company-cluster resamples. Where an interval
end lies close to 0, a different random stream can put it on the other side (the reviewer found +0.000175 with
500,000 resamples for k = 8, company-weighted, where the report had +0.000100). For every k, the extension model
(raw and s = 1.21) against the pre-specified BF and against BF with parameter and process risk (CRPS), this script
draws R = 50 independent runs of B = 10,000 resamples (the same resampling scheme as
scripts/run_phase4_cluster_bootstrap.py: companies drawn with replacement, triangle-weighted and company-weighted
mean differences) and reports
- the interval ends of the pooled 500,000 resamples;
- the standard deviation of each end across the 50 runs of 10,000 (the Monte Carlo error of the reported intervals);
- "borderline": the pooled end lies within 2 Monte Carlo standard deviations of 0, i.e. whether the 10,000-resample
  interval contains 0 depends on the random stream.
Input: reports/phase4/coldstart_bf_sensitivity_crps.csv (per-triangle CRPS, written by
scripts/run_phase4_coldstart_bf_sensitivity.py). Outputs coldstart_bootstrap_mc.csv and coldstart_bootstrap_mc.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import md_table  # noqa: E402

OUT = ROOT / "reports/phase4"
SEED = 20261295
R, B = 50, 10_000


def ends(d: np.ndarray, company: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """R x 2 x 2 array: run, (triangle-weighted, company-weighted), (2.5%, 97.5%); plus the pooled resamples."""
    codes, inv = np.unique(company, return_inverse=True)
    g = len(codes)
    s = np.bincount(inv, weights=d, minlength=g)
    n = np.bincount(inv, minlength=g).astype(float)
    m = s / n
    runs, pooled = [], []
    for _ in range(R):
        idx = rng.integers(0, g, size=(B, g))
        w = np.bincount((np.arange(B)[:, None] * g + idx).ravel(), minlength=B * g).reshape(B, g).astype(float)
        x = np.stack([(w @ s) / (w @ n), (w @ m) / g])  # 2 x B
        pooled.append(x)
        runs.append(np.percentile(x, [2.5, 97.5], axis=1).T)
    return np.stack(runs), np.percentile(np.concatenate(pooled, axis=1), [2.5, 97.5], axis=1).T


def main() -> None:
    d = pd.read_csv(OUT / "coldstart_bf_sensitivity_crps.csv")
    rows = []
    for k, g in d.groupby("k"):
        for mi, m in enumerate(("pfn", "pfn_r8")):
            for bi, b in enumerate(("bf", "bf_param_process")):
                rng = np.random.default_rng([SEED, int(k), mi, bi])
                runs, pool = ends((g[m] - g[b]).to_numpy(), g.grcode.to_numpy(), rng)
                for wi, w in enumerate(("tri", "com")):
                    for ei, e in enumerate(("lo", "hi")):
                        sd = float(runs[:, wi, ei].std(ddof=1))
                        v = float(pool[wi, ei])
                        rows.append({"k": int(k), "model": m, "baseline": b, "weighting": w, "end": e,
                                     "pooled_500k": v, "mc_sd_10k": sd, "min_10k": float(runs[:, wi, ei].min()),
                                     "max_10k": float(runs[:, wi, ei].max()),
                                     "share_runs_contain_0": float(np.mean((runs[:, wi, 0] <= 0) & (runs[:, wi, 1] >= 0))),
                                     "borderline": bool(abs(v) < 2 * sd)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "coldstart_bootstrap_mc.csv", index=False)
    bl = t[t.borderline]
    md = ["# 冷启动整群 bootstrap 区间的蒙特卡洛精度（第三轮审稿，post hoc）", "",
          f"- 每个比较独立抽 {R} 次、每次 {B:,} 个公司整群重抽样；pooled_500k 为合并 {R * B:,} 次重抽样的区间端点，"
          "mc_sd_10k 为 1 万次重抽样端点在 50 次之间的标准差（报告中 1 万次区间的蒙特卡洛误差）。",
          "- borderline：合并端点与 0 的距离小于 2 个蒙特卡洛标准差，即 1 万次区间是否包含 0 取决于随机数流。",
          "- share_runs_contain_0：50 次 1 万次区间中包含 0 的比例（同一比较、同一加权口径）。", "",
          "## 边界性端点", "", md_table(bl) if len(bl) else "（无）", "",
          "## 全部端点", "", md_table(t), ""]
    (OUT / "coldstart_bootstrap_mc.md").write_text("\n".join(md), encoding="utf-8")
    print(md_table(bl))


if __name__ == "__main__":
    main()
