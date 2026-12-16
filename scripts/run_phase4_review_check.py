"""Recompute, inside the repository, the numbers of the third-round review's independent check (post hoc).

The third-round (AI-assisted) review reported company-cluster bootstrap intervals with 500,000 resamples. This
script recomputes them from the committed per-triangle metrics (no checkpoint, no inference), so the report can
quote the repository's own numbers and keep the reviewer's only as a consistency check:
- CRPS differences on the 750 test triangles: ReservingPFN minus BF, ReservingPFN minus DeepTriangle, ReservingPFN-R8
  minus ReservingPFN (reports/phase4/company_metrics.csv);
- three-run averages (raw predictions, reports/phase4/ablations_company_metrics.csv): per triangle, the mean over the
  three independent training runs of a size. 5M minus 500k for CRPS; 5M minus 500k and 5M minus 2M for the coverage
  of the central 95 % interval (percentage points).
Resampling: companies (GRCODE) drawn with replacement, B = 500,000 in chunks of 10,000, as
scripts/run_phase4_cluster_bootstrap.py (triangle-weighted and company-weighted mean differences, 2.5 % and 97.5 %
percentiles); one random stream per comparison from a fixed seed. The intervals cover the sampling of test
triangles (companies) only, not the randomness of retraining.
Outputs reports/phase4/review_check_bootstrap.csv and review_check_bootstrap.md.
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
SEED = 20261297
B, CHUNK = 500_000, 10_000
KEY = ["vintage", "line", "grcode"]
RUNS = {"500k": ["full_500k", "full_500k_s2", "full_500k_s3"], "2m": ["full_2m", "full_2m_s2", "full_2m_s3"],
        "5m": ["full_5m_main", "full_5m_s2", "full_5m_s3"]}
# Reported by the third-round review (triangle-weighted, 500,000 resamples); kept for comparison only.
REVIEWER = {"pfn_minus_bf": (-0.00991, -0.01477, -0.00535), "pfn_minus_deep_triangle": (-0.01267, -0.01831, -0.00713),
            "r8_minus_pfn": (-0.00111, -0.00174, -0.00060), "crps_5m_minus_500k_avg3": (0.00201, -0.00075, 0.00502),
            "cover95_5m_minus_500k_avg3": (-13.42, -15.70, -11.19), "cover95_5m_minus_2m_avg3": (-3.20, -4.68, -1.78)}


def cluster_interval(d: np.ndarray, company: np.ndarray, rng: np.random.Generator) -> dict:
    """Point differences and 95 % percentile intervals, both weightings, from B company-cluster resamples."""
    codes, inv = np.unique(company, return_inverse=True)
    g = len(codes)
    s = np.bincount(inv, weights=d, minlength=g)
    n = np.bincount(inv, minlength=g).astype(float)
    m = s / n
    tri, com = [], []
    for _ in range(B // CHUNK):
        idx = rng.integers(0, g, size=(CHUNK, g))
        w = np.bincount((np.arange(CHUNK)[:, None] * g + idx).ravel(), minlength=CHUNK * g).reshape(CHUNK, g).astype(float)
        tri.append((w @ s) / (w @ n))
        com.append((w @ m) / g)
    lo_t, hi_t = np.percentile(np.concatenate(tri), [2.5, 97.5])
    lo_c, hi_c = np.percentile(np.concatenate(com), [2.5, 97.5])
    return {"n_triangles": len(d), "n_companies": g, "delta_tri": float(d.mean()), "lo_tri": float(lo_t),
            "hi_tri": float(hi_t), "delta_com": float(m.mean()), "lo_com": float(lo_c), "hi_com": float(hi_c)}


def main() -> None:
    cm = pd.read_csv(OUT / "company_metrics.csv")
    piv = cm[cm.split == "test"].pivot_table(index=KEY, columns="method", values="crps")
    ab = pd.read_csv(OUT / "ablations_company_metrics.csv", low_memory=False)
    ab = ab[(ab.split == "test") & (ab.variant == "raw")]
    avg = {}
    for col in ("crps", "cover_95"):
        p = ab.pivot_table(index=KEY, columns="model", values=col)
        avg[col] = pd.DataFrame({size: p[models].mean(axis=1) for size, models in RUNS.items()})
        assert avg[col].notna().all().all() and len(avg[col]) == 750
    # the main model in the ablation file is the same evaluation as in company_metrics.csv
    assert np.allclose(ab[ab.model == "full_5m_main"].set_index(KEY).crps.reindex(piv.index), piv.pfn, atol=1e-9)
    comps = [
        ("pfn_minus_bf", "pfn", "bf", "crps", "CRPS", piv.pfn - piv.bf),
        ("pfn_minus_deep_triangle", "pfn", "deep_triangle", "crps", "CRPS", piv.pfn - piv.deep_triangle),
        ("r8_minus_pfn", "pfn_r8", "pfn", "crps", "CRPS", piv.pfn_r8 - piv.pfn),
        ("crps_5m_minus_500k_avg3", "full_5m_avg3", "full_500k_avg3", "crps", "CRPS", avg["crps"]["5m"] - avg["crps"]["500k"]),
        ("cover95_5m_minus_500k_avg3", "full_5m_avg3", "full_500k_avg3", "cover_95", "percentage points",
         100 * (avg["cover_95"]["5m"] - avg["cover_95"]["500k"])),
        ("cover95_5m_minus_2m_avg3", "full_5m_avg3", "full_2m_avg3", "cover_95", "percentage points",
         100 * (avg["cover_95"]["5m"] - avg["cover_95"]["2m"])),
    ]
    rows = []
    for i, (name, a, b, loss, unit, diff) in enumerate(comps):
        diff = diff.dropna()
        r = cluster_interval(diff.to_numpy(), diff.index.get_level_values("grcode").to_numpy(), np.random.default_rng([SEED, i]))
        rv = REVIEWER[name]
        rows.append({"comparison": name, "model_a": a, "model_b": b, "loss": loss, "unit": unit, **r, "B": B,
                     "reviewer_delta_tri": rv[0], "reviewer_lo_tri": rv[1], "reviewer_hi_tri": rv[2]})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "review_check_bootstrap.csv", index=False)
    md = ["# 第三轮审稿独立复核数字的仓库复算（post hoc）", "",
          f"- 公司整群 bootstrap，{B:,} 次（每块 {CHUNK:,} 次），种子 {SEED}，每个比较单独一个随机数流；区间为 2.5% 和 97.5% 百分位。",
          "- 三次运行平均：每个三角形先对同一训练量的 3 次独立训练运行取平均（原版预测），再作差。区间只反映测试三角形（公司）的抽样不确定性，不含重新训练的不确定性。",
          "- reviewer_*：审稿人（AI 辅助复核）报告的三角形等权数字，只作一致性核对。", "",
          md_table(t), ""]
    (OUT / "review_check_bootstrap.md").write_text("\n".join(md), encoding="utf-8")
    print(md_table(t[["comparison", "delta_tri", "lo_tri", "hi_tri", "reviewer_delta_tri", "reviewer_lo_tri", "reviewer_hi_tri"]]))


if __name__ == "__main__":
    main()
