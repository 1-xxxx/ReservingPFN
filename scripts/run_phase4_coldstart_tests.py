"""Paired tests for boundary 1 (cold start) on the test set: extension model against BF and chain ladder with
peer tail, per truncation k; Wilcoxon, DM and company cluster bootstrap (as scripts/run_phase4_cluster_bootstrap.py).

Holm (third-round review): the family is the 2 baselines for the same k, loss and model, as in
scripts/run_phase4_coldstart_curve.py. The full bootstrap output (point differences, share of resamples >= 0) is
kept so that coldstart_vs_bf.csv can quote these intervals instead of drawing its own; the random draws are the
same as before (one stream, same order)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import md_table  # noqa: E402
from scripts.run_phase4_cluster_bootstrap import boot  # noqa: E402
from src.eval.significance import diebold_mariano, holm, wilcoxon_p  # noqa: E402

KEY = ["vintage", "line", "grcode"]


def main() -> None:
    d = pd.read_csv(ROOT / "reports/phase4/coldstart_company_metrics.csv")
    d = d[d.split == "test"]
    rng = np.random.default_rng(20261265)
    rows = []
    for k, g in d.groupby("k"):
        for loss in ("crps", "rre"):
            w = g.pivot_table(index=KEY, columns="method", values=loss)
            for a in ("coldstart_pfn", "coldstart_pfn_r8"):
                fam = []
                for b in ("coldstart_bf", "coldstart_cl_peer_tail"):
                    j = w[[a, b]].dropna()
                    r = boot((j[a] - j[b]).to_numpy(), j.index.get_level_values("grcode").to_numpy(), rng)
                    fam.append({"k": k, "loss": loss, "model": a, "baseline": b, "n": len(j), "mean_model": j[a].mean(),
                                "mean_baseline": j[b].mean(), "share_model_better": float(np.mean(j[a] < j[b])),
                                "p_wilcoxon": wilcoxon_p(j[a].to_numpy(), j[b].to_numpy()),
                                "p_dm": diebold_mariano(j[a].to_numpy(), j[b].to_numpy())[1],
                                "lo_tri": r["lo_tri"], "hi_tri": r["hi_tri"], "lo_com": r["lo_com"], "hi_com": r["hi_com"],
                                **{c: r[c] for c in ("n_companies", "delta_tri", "delta_com", "share_ge0_tri", "share_ge0_com")}})
                for key in ("p_wilcoxon", "p_dm"):
                    for row, ph in zip(fam, holm(np.array([f[key] for f in fam]))):
                        row[key + "_holm"] = ph
                rows += fam
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "reports/phase4/coldstart_significance.csv", index=False)
    print(md_table(t))


if __name__ == "__main__":
    main()
