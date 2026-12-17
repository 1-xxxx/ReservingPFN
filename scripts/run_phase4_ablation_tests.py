"""Paired tests between ablation models on test companies (per-triangle CRPS), R9 procedure, with the GRCODE
cluster bootstrap (10,000 resamples) of the mean difference. Pairs whose models are not evaluated yet are skipped.
Added after Jingxi asked for all reviewer items (2026-12-16, post hoc): same-prior MLP, seed replicates, capacity."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import md_table  # noqa: E402
from scripts.run_phase4_cluster_bootstrap import boot  # noqa: E402
from src.eval.significance import diebold_mariano, wilcoxon_p  # noqa: E402

PAIRS = [("full_2m", "odp_2m"), ("full_2m", "odp_infl_2m"), ("odp_infl_2m", "odp_2m"), ("full_2m", "paid_only_2m"),
         ("full_500k", "full_100k"), ("full_2m", "full_500k"), ("full_5m_main", "full_2m"), ("full_5m_main", "full_500k"),
         # post hoc (reviewer items, 2026-12-16)
         ("full_5m_main", "mlp_5m"),
         ("full_2m_s2", "full_500k_s2"), ("full_2m_s3", "full_500k_s3"), ("full_5m_main", "full_2m_s2"), ("full_5m_main", "full_2m_s3"),
         ("full_2m", "cap_small_2m"), ("cap_large_2m", "full_2m"),
         # second-round review: 5M runs 2 and 3 against 2M runs 2 and 3. Independently trained runs (every run has
         # its own init_seed and data_seed, configs/phase3_pfn.yaml), paired on the same test triangles.
         ("full_5m_s2", "full_2m_s2"), ("full_5m_s3", "full_2m_s3"),
         # paper revision (docs/paper_revision_plan.md): expected-basis case reserves against the realized basis,
         # same init and data seeds within each pair
         ("case_exp_5m", "full_5m_main"), ("case_exp_5m_s2", "full_5m_s2"), ("case_exp_5m_s3", "full_5m_s3")]


def main() -> None:
    d = pd.read_csv(ROOT / "reports/phase4/ablations_company_metrics.csv", low_memory=False)
    rows = []
    for vi, variant in enumerate(("raw", "r8_own")):
        t = d[(d.split == "test") & (d.variant == variant)]
        piv = t.pivot_table(index=["vintage", "line", "grcode"], columns="model", values="crps")
        for pi, (a, b) in enumerate(PAIRS):
            if a not in piv.columns or b not in piv.columns:
                continue
            rng = np.random.default_rng([20261268, vi, pi])  # one stream per pair: adding pairs leaves the others unchanged
            j = piv[[a, b]].dropna()
            z, p = diebold_mariano(j[a].to_numpy(), j[b].to_numpy())
            cb = boot((j[a] - j[b]).to_numpy(), j.index.get_level_values("grcode").to_numpy(), rng)
            rows.append({"variant": variant, "model_a": a, "model_b": b, "n": len(j), "crps_a": j[a].mean(),
                         "crps_b": j[b].mean(), "share_a_better": float((j[a] < j[b]).mean()),
                         "p_wilcoxon": wilcoxon_p(j[a].to_numpy(), j[b].to_numpy()), "p_dm": p,
                         **{k: cb[k] for k in ("lo_tri", "hi_tri", "lo_com", "hi_com")}})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "reports/phase4/ablation_significance.csv", index=False)
    print(md_table(out))


if __name__ == "__main__":
    main()
