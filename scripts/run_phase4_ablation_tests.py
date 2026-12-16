"""Paired tests between ablation models on test companies (raw predictions, per-triangle CRPS), R9 procedure."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import md_table  # noqa: E402
from src.eval.significance import diebold_mariano, wilcoxon_p  # noqa: E402

PAIRS = [("full_2m", "odp_2m"), ("full_2m", "odp_infl_2m"), ("odp_infl_2m", "odp_2m"), ("full_2m", "paid_only_2m"),
         ("full_500k", "full_100k"), ("full_2m", "full_500k"), ("full_5m_main", "full_2m"), ("full_5m_main", "full_500k")]


def main() -> None:
    d = pd.read_csv(ROOT / "reports/phase4/ablations_company_metrics.csv")
    rows = []
    for variant in ("raw", "r8_own"):
        t = d[(d.split == "test") & (d.variant == variant)]
        piv = t.pivot_table(index=["vintage", "line", "grcode"], columns="model", values="crps")
        for a, b in PAIRS:
            j = piv[[a, b]].dropna()
            z, p = diebold_mariano(j[a].to_numpy(), j[b].to_numpy())
            rows.append({"variant": variant, "model_a": a, "model_b": b, "n": len(j), "crps_a": j[a].mean(),
                         "crps_b": j[b].mean(), "share_a_better": float((j[a] < j[b]).mean()),
                         "p_wilcoxon": wilcoxon_p(j[a].to_numpy(), j[b].to_numpy()), "p_dm": p})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "reports/phase4/ablation_significance.csv", index=False)
    print(md_table(out))


if __name__ == "__main__":
    main()
