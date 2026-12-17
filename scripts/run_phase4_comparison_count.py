"""Number of distinct post hoc comparisons (third-round review, item 13).

The paper notes used to quote 392, the sum of the rows of the post hoc result tables. Some rows are the same
comparison reported twice, so 392 is a row count, not a count of distinct comparisons. Here every row is mapped to
a comparison key (model A, model B, loss, triangle set) and the keys are deduplicated:
- coldstart_vs_bf.csv repeats, for the pre-specified BF (k = 1..10, raw and s = 1.21, CRPS), the 20 comparisons of
  coldstart_significance.csv (k = 4, 5) and coldstart_curve_significance.csv (other k). Their interval columns are
  copied from those tables (run_phase4_coldstart_bf_sensitivity.py); this script checks that they agree.
- pic_threshold_sensitivity.csv, registered threshold (max_log_sd = 2.0): the same comparison as pic_significance.csv
  (test, ReservingPFN, CRPS), from a second PIC fit with another random stream (its PIC mean differs slightly).
- The other thresholds stay separate comparisons, also 5.0 and none, whose results coincide (no triangle reaches 5.0).
- review_check_bootstrap.csv (added in report version 6): ReservingPFN minus BF and minus DeepTriangle repeat
  comparisons of cluster_bootstrap.csv with 500,000 resamples; R8 minus raw and the three-run averages are new.
cluster_bootstrap.csv rows that compare ReservingPFN (raw or R8) with one of the six baselines of the pre-registered
analysis on the test set or one data vintage are company-cluster intervals for comparisons that significance.csv
(pre-registered, R9) already tests; they are counted apart from the new post hoc comparisons. paid_only_comparison.csv
is a subset of cluster_bootstrap.csv and coldstart_bootstrap_mc.csv only re-estimates existing intervals; neither adds
comparisons.
- reports/paper_benchmarks/benchmarks_significance.csv (the post hoc benchmark comparisons A1-A3,
  docs/paper_benchmarks_plan.md): 26 comparisons of ReservingPFN (raw and R8) with the validation-calibrated
  benchmarks (A1), the correlated chain ladder (A2) and TabPFN (A3) on the 750 test triangles; all new. The CCL check
  and its diagnostic refit (reports/paper_benchmarks/ccl_check.md) are descriptive diagnostics of CCL alone, with no
  comparison between methods, and are not counted.
- reports/paper_revision/revision_comparisons.csv (paper revision, docs/paper_revision_plan.md section 9): the
  company-cluster robust t-tests repeat the twelve ReservingPFN-versus-benchmark CRPS comparisons of
  cluster_bootstrap.csv with another inference and are duplicates; the CCL subset over all test triangles repeats a
  comparison of benchmarks_significance.csv; the other CCL subsets, TabPFN without its most extreme triangle and the
  case-reserve basis summaries are new. The descriptive numbers in revision_descriptive.csv are not comparisons.
Output: reports/phase4/posthoc_comparison_count.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P4 = ROOT / "reports/phase4"
PB = ROOT / "reports/paper_benchmarks"


def keys(name: str, d: pd.DataFrame) -> list[tuple]:
    """One key (model A, model B, loss, triangle set) per row of a result table."""
    if name in ("cluster_bootstrap", "significance"):
        return [(r.model, r.baseline, r.loss, r.group) for r in d.itertuples()]
    if name in ("coldstart_significance", "coldstart_curve_significance"):
        return [(r.model, r.baseline, r.loss, f"test_k{r.k}") for r in d.itertuples()]
    if name == "coldstart_vs_bf":
        return [(f"coldstart_{r.model}", f"coldstart_{r.baseline}", "crps", f"test_k{r.k}") for r in d.itertuples()]
    if name == "ablation_significance":
        return [(f"{r.model_a}:{r.variant}", f"{r.model_b}:{r.variant}", "crps", "test_all") for r in d.itertuples()]
    if name == "pic_significance":
        return [(r.model, "pic", r.loss, f"{r.split}_all") for r in d.itertuples()]
    if name == "pic_ok_significance":
        return [(r.model, "pic", r.loss, f"test_{r.subset}_{r.line}") for r in d.itertuples()]
    if name == "review_check_bootstrap":
        return [(r.model_a, r.model_b, r.loss, "test_all") for r in d.itertuples()]
    if name == "benchmarks_significance":
        return [(r.model, r.comparator, r.loss, "test_all") for r in d.itertuples()]
    if name == "revision_comparisons":
        return [(r.model_a, r.model_b, r.loss, r.group) for r in d.itertuples()]
    if name == "pic_threshold_sensitivity":
        return [("pfn", "pic" if r.registered else f"pic_max_log_sd_{r.max_log_sd}", "crps", "test_all")
                for r in d.itertuples()]
    raise KeyError(name)


# Tables that a duplicate is attributed to come first.
POSTHOC = ["cluster_bootstrap", "coldstart_significance", "coldstart_curve_significance", "coldstart_vs_bf",
           "ablation_significance", "pic_significance", "pic_ok_significance", "pic_threshold_sensitivity",
           "review_check_bootstrap", "benchmarks_significance", "revision_comparisons"]
SOURCE = {"benchmarks_significance": PB, "revision_comparisons": ROOT / "reports/paper_revision"}  # others: reports/phase4
INTERVAL_COLS = ["mean_model", "mean_baseline", "delta_tri", "lo_tri", "hi_tri", "delta_com", "lo_com", "hi_com"]


def check_coldstart_copies() -> int:
    """The 20 pre-specified-BF rows of coldstart_vs_bf.csv equal their rows in the significance tables."""
    vs = pd.read_csv(P4 / "coldstart_vs_bf.csv")
    vs = vs[vs.baseline == "bf"].assign(model="coldstart_" + vs.model, baseline="coldstart_bf")
    sig = pd.concat([pd.read_csv(P4 / f"{f}.csv") for f in ("coldstart_significance", "coldstart_curve_significance")])
    sig = sig[(sig.loss == "crps") & (sig.baseline == "coldstart_bf")]
    j = vs.merge(sig, on=["k", "model", "baseline"], suffixes=("", "_sig"))
    assert len(j) == len(vs) == 20, len(j)
    dev = max(float(np.max(np.abs(j[c] - j[f"{c}_sig"]))) for c in INTERVAL_COLS)
    assert dev < 1e-9, dev
    return len(j)


def main() -> None:
    pre = set(keys("significance", pd.read_csv(P4 / "significance.csv")))
    seen: dict[tuple, str] = {}
    rows = []
    for name in POSTHOC:
        d = pd.read_csv(SOURCE.get(name, P4) / f"{name}.csv")
        dup = rean = new = 0
        for k in keys(name, d):
            if k in seen:
                dup += 1
                continue
            seen[k] = name
            if k in pre:
                rean += 1
            else:
                new += 1
        prefix = f"{SOURCE[name].relative_to(ROOT / 'reports').as_posix()}/" if name in SOURCE else ""
        rows.append({"table": f"{prefix}{name}.csv", "rows": len(d), "duplicate_rows": dup,
                     "distinct_comparisons": rean + new, "reanalysis_of_preregistered": rean,
                     "new_posthoc_comparisons": new})
    t = pd.DataFrame(rows)
    tot = t.drop(columns="table").sum().to_dict()
    t = pd.concat([t, pd.DataFrame([{"table": "total", **tot}])], ignore_index=True)
    n_copies = check_coldstart_copies()
    t.to_csv(P4 / "posthoc_comparison_count.csv", index=False)
    print(t.to_string(index=False))
    print(f"cold-start copies checked: {n_copies} rows identical to the significance tables")


if __name__ == "__main__":
    main()
