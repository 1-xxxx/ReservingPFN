"""Rule R5 appendix: chain ladder with zero cells treated as missing (the chainladder-package convention),
against the textbook chain ladder (zero is an observation) used in the main results. Point estimates only,
test companies. Marked as a sensitivity analysis; it does not replace any main result.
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
from src.data.pipeline import Phase0Config, load_targets, observed_triangles  # noqa: E402
from src.data.schedule_p import LINES  # noqa: E402
from src.prior_engine.ppc import VINTAGES  # noqa: E402

N = 10
LATEST = N - 1 - np.arange(N)


def cl_zero_missing(cum: np.ndarray) -> float:
    c = np.where(np.isfinite(cum) & (cum != 0), cum, np.nan)
    f = np.ones(N - 1)
    for k in range(N - 1):
        rows = np.arange(N - 1 - k)
        ok = np.isfinite(c[rows, k]) & np.isfinite(c[rows, k + 1])
        den = c[rows[ok], k].sum()
        f[k] = c[rows[ok], k + 1].sum() / den if ok.any() and den > 0 else 1.0
    total = 0.0
    for a in range(N):
        lat = c[a, LATEST[a]]
        if np.isfinite(lat):  # a missing (zero) latest cell cannot be projected: reserve 0, as in the package
            total += lat * (np.prod(f[LATEST[a]:]) - 1.0)
    return float(total)


def main() -> None:
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    rows = []
    for v in VINTAGES:
        for ln in LINES:
            obs, split = observed_triangles(p0.processed_dir, v, ln)
            t = load_targets(p0.processed_dir, v, ln)
            pos = {int(g): n for n, g in enumerate(t["grcode"])}
            for o, sp in zip(obs, split):
                if sp != "test":
                    continue
                ep = float(np.nansum(o.ep_net))
                y = float(t["reserve_total_lr"][pos[int(o.grcode)]])
                pt = cl_zero_missing(np.asarray(o.paid_cum)) / ep
                rows.append({"vintage": v, "line": ln, "grcode": int(o.grcode), "point_lr": pt, "true_reserve_lr": y,
                             "rre": abs(pt - y), "ape": abs(pt - y) / abs(y) if y != 0 else np.nan, "error": pt - y})
    z = pd.DataFrame(rows).assign(method="cl_zero_as_missing")
    m = pd.read_csv(ROOT / "reports/phase4/company_metrics.csv")
    m = m[(m.split == "test") & m.method.isin(["mack", "pfn"])]
    z = z.merge(m[m.method == "mack"][["vintage", "line", "grcode", "stratum"]], on=["vintage", "line", "grcode"])
    both = pd.concat([m[["vintage", "line", "grcode", "stratum", "method", "rre", "ape", "error"]], z], ignore_index=True)
    both["method"] = both.method.map({"mack": "CL textbook (main)", "pfn": "ReservingPFN", "cl_zero_as_missing": "CL zero as missing (R5)"})
    out = []
    for grp, d in [("all", both)] + [(s, both[both.stratum == s]) for s in ("non_sparse", "sparse")]:
        g = d.groupby("method").agg(n=("rre", "size"), rre_mean=("rre", "mean"), rre_median=("rre", "median"),
                                    bias=("error", "mean"), mdape=("ape", lambda s: 100 * s.median())).reset_index()
        out.append(g.assign(stratum=grp))
    t = pd.concat(out)[["stratum", "method", "n", "rre_mean", "rre_median", "bias", "mdape"]]
    t.to_csv(ROOT / "reports/phase4/table_r5_cl_zero_sensitivity.csv", index=False)
    md = "# R5 附录：链梯法 0 单元格口径敏感性（测试集，事后敏感性分析，不替换主结果）\n\n" + md_table(t) + "\n"
    (ROOT / "reports/phase4/r5_sensitivity.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
