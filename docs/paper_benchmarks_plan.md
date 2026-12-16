# Additional benchmark comparisons for the paper (A1–A3): registration before the test runs

Status: written and committed **before** any of the three experiments below reads a test-fold triangle. Approved by
the project lead (Jingxi) on 2026-12-16 as "A1–A3". All three are **post hoc** analyses: the test fold was opened in
Phase 4. They do not train or modify any ReservingPFN model and do not change the main model, R8 (s = 1.43), any
pre-registered result or the definition of the main analysis. They are not part of the pre-registered test family
(docs/preregistration.md R9): no Holm correction, every p-value and interval is labelled post hoc.

The protocol follows the PIC baseline (Phase 4 review item P0-3, audit report §6.6):

- every implementation choice is made on the 135 validation triangles only (44 companies);
- each method is run on the test fold once; the script saves all predictions and their SHA-256 before it reads any
  target and refuses to overwrite an existing prediction file; scoring is repeatable from the saved file
  (`--rescore`);
- debug / smoke modes select validation companies only and assert it (rule R2), with a unit test;
- leakage canary: setting the lower triangle of a record to extreme values leaves the prediction unchanged (unit
  tests; methods see only `ObservedTriangle` objects).

## 1. Data, targets and metrics

Same data, company split and targets as Phase 4: r_total = sum_i (Paid_{i,10} − Paid_{i,11−i}) / sum_i EP_i (net
earned premium), 885 triangles (135 validation, 750 test; two data periods, six lines).

Per triangle (src/eval/metrics.py, the estimators of the main table for sample-based methods): CRPS of r_total
(sample estimator, unbiased E|X − X'|), RRE = |point − y|, error, APE, PIT, coverage and width of the central 75, 90,
95 and 99.5% intervals (np.quantile of the draws), pinball loss at the eight R9 levels. Summaries: CRPS mean and
median, RRE mean and median, bias, MdAPE, coverage and mean width at the four levels, full sample and by data
period, line and R3 stratum (sparse: ≤ 27 positive cumulative-paid upper cells).

## 2. Statistics (all post hoc)

Comparisons: ReservingPFN (zero-shot, raw) and ReservingPFN + R8 against each new comparator, on the 750 test
triangles, losses CRPS and RRE (A1: CRPS only, see §3), using the per-triangle ReservingPFN metrics in
reports/phase4/company_metrics.csv.

- Wilcoxon signed-rank (two-sided) and cross-sectional Diebold–Mariano (normal approximation, two-sided), p-values
  reported as computed (src/eval/significance.py, as in the main significance table), with N.
- Company (GRCODE) cluster bootstrap, B = 10,000, 95% percentile intervals of the mean paired difference
  (model − comparator), triangle-weighted and company-weighted (the estimator of
  scripts/run_phase4_cluster_bootstrap.py). Each (experiment, pair, loss) has its own random-number stream,
  `np.random.default_rng([20261285, experiment, pair, loss])`, so adding a pair leaves the others unchanged.
- No Holm correction; not part of the R9 family; reported as post hoc.
- Descriptive tables by data period, line and R3 stratum.

## 3. A1: validation-fold calibration of every benchmark, the procedure used for R8

For each benchmark b in {Mack, ODP bootstrap, BF, Bayes CSR, Bayes CSR (R4), DeepTriangle, PIC}:

- widening about the median of the method's own predictive draws (scripts/fit_r8.py, src/eval/calibration.py):
  x_s = m + s (x − m), m = median of the draws, which is exactly Q_s(u) = m + s (Q(u) − m) for the empirical
  distribution; CRPS from the widened draws with the main-table sample estimator;
- s_b = argmin over the grid 0.50, 0.51, …, 5.00 of the mean CRPS of r_total over the 135 validation triangles; ties
  go to the smallest s;
- s_b is then applied unchanged to the 750 test triangles.

Inputs: the saved Phase 1 predictive draws (runs/phase1_20261215T031556Z/predictions, SHA-256 in its
outputs_sha256.json), used as they are; no benchmark is rerun. The widened scores at s = 1 must reproduce the
per-triangle CRPS, coverage and width of reports/phase1_company_metrics.csv (check in the script).

PIC: its predictive draws were not saved by scripts/run_phase4_pic.py (only per-triangle metrics). They are
regenerated with the same code, seed (20261264), triangle order and machine (the PIC run was on the Mac Studio CPU),
and accepted only if every per-triangle metric of reports/phase4/pic_company_metrics.csv is reproduced (CRPS, point,
coverage, width; absolute difference ≤ 1e-12). If not, PIC is left out of A1 and the reason is reported. This is a
deterministic regeneration of the saved run, not a new fit.

Bayes CSR (R4): R4-failed triangles are point masses at the chain-ladder reserve; widening leaves a point mass
unchanged. Its s_b is fitted separately on its own validation scores.

Point estimates are the methods' own (unchanged by widening about the median), so RRE, bias and MdAPE are unchanged
by construction; A1 tests CRPS only.

Caveat to state in the paper: BF (prior ELR and development pattern) and DeepTriangle were fitted on the upper
triangles of the validation companies in Phase 1, so their s_b is fitted on companies they were trained on (in-sample
calibration). Mack, ODP, Bayes CSR and PIC use only the triangle itself.

Outputs: s_b and the validation objective curve, per-triangle calibrated metrics, summary tables, PFN and PFN + R8
against each calibrated benchmark (Wilcoxon, DM, cluster intervals).

## 4. A2: correlated chain ladder (CCL) on reported (case) incurred, Meyers (2015)

Model (Meyers 2015, CAS Monograph No. 1, §4), accident year w = 1..10, lag d = 1..10, C = cumulative case incurred
(Phase 0 definition: Part 2 incurred − Part 4 bulk and IBNR):

    mu_{1,d} = alpha_1 + beta_d
    mu_{w,d} = alpha_w + beta_d + rho (log C_{w-1,d} − mu_{w-1,d}),  w = 2..10
    log C_{w,d} ~ Normal(mu_{w,d}, sigma_d),  sigma_d^2 = sum_{i=d}^{10} a_i
    alpha_w ~ Normal(log EP_w + logelr, sqrt(10)),  logelr ~ U(−1, 0.5)
    beta_d ~ U(−5, 5) (d < 10), beta_10 = 0,  a_i ~ U(0, 1),  rho ~ U(−1, 1)

These are the priors printed in the monograph (rho ~ uniform(−1, 1), "the full permissible range"; some later
presentations use Beta(2, 2) mapped to (−1, 1), not used here). The variance structure sigma_d^2 = sum a_i is the
one of our Phase 1 CSR implementation of the same monograph (src/baselines/bayesian_reserving.py).

Equivalently log C_{w,d} = alpha_w + beta_d + rho eps_{w−1,d} + eps_{w,d} with independent
eps_{w,d} ~ N(0, sigma_d^2), eps_{0,d} = 0: each column is a Gaussian MA(1) across accident years.

- Non-positive incurred cells are left out of the likelihood (as in our CSR). Because a left-out cell breaks the
  recursion, the likelihood of each column is computed as the exact Gaussian marginal of its included cells under the
  MA(1) covariance (tridiagonal, sigma_d^2 (1 + rho^2) on the diagonal, 1 for w = 1, rho sigma_d^2 off the diagonal).
  With every cell included this equals Meyers' conditional likelihood (unit test).
- Inference: the NUTS of the Phase 1 CSR (src/baselines/nuts.py), the same settings as the Phase 1 CSR run: 4 chains
  × (1,000 warm-up + 1,000 draws), dense metric, max tree depth 10, target acceptance 0.95; unconstrained space
  (logelr, beta, a, rho through scaled logits, Jacobians included), analytic gradient checked against finite differences
  (unit test). Chains start at the incurred chain-ladder point plus U(−0.5, 0.5) jitter. Seed per triangle
  `company_rng(20261282, "ccl", triangle)`.
- Diagnostics as CSR: rank-normalised split R-hat and bulk ESS of E[ultimate | theta], divergent transitions; R-hat
  > 1.05 or divergences > 1% give status "warning" (counted and reported, never excluded).
- Predictive: one draw per posterior draw (4,000), simulated down column 10 as Meyers does: eps_{1,10} from the
  observed C_{1,10} (or from N(0, sigma_10^2) if that cell is left out), then log C_{w,10} = alpha_w +
  rho eps_{w−1,10} + eps_{w,10}, w = 2..10.

The scale problem: the project's ultimate is cumulative **paid** at lag 10, CCL forecasts cumulative **reported
incurred** at lag 10. Two versions are defined now:

- (a) R_w = C^inc_{w,10} − Paid_{w,11−w} (incurred at lag 10 taken as the paid ultimate, the assumption
  I_{i,J} = P_{i,J} of the PIC model, src/baselines/pic.py);
- (b) R_w = k_line C^inc_{w,10} − Paid_{w,11−w}, with k_line = median over the validation triangles of that line (both
  data periods) of Paid_{1,10} / C^inc_{1,10}, accident year 1 at lag 10 being in the observed upper triangle; triangles
  without both cells positive are left out of the median.

Missing latest paid is taken as 0 (as PIC). R_1 = 0. The point estimate is the predictive mean of R_total (as CSR).

Failure rules: fewer than 5 positive incurred cells in the upper triangle (R4 analogue), a NUTS floating-point
failure, or fewer than 50% finite predictive draws give status "failed" and a point mass at the paid chain-ladder
reserve (the R4 point, Mack's point estimate); counted and reported, never excluded.

Choices made on validation only, in a validation-only run (R2) before the test run:

1. Prior on the accident-year levels: the monograph prior above. Meyers' sqrt(10) prior made our CSR explode on
   sparse validation triangles in Phase 1. If on the validation run any triangle gives a non-finite predictive mean or
   a predictive mean of r_total above 10 (reserve above ten times total premium), CCL switches, for all triangles, to
   the hierarchical non-centred level prior of our CSR: alpha_w = log EP_w + logelr + tau eta_w, eta_w ~ N(0, 1),
   tau ~ HalfNormal(1) (logelr keeps U(−1, 0.5)). The trigger and the outcome are reported.
2. Version (a) or (b): the one with the lower mean validation CRPS of r_total is the primary version; the other is a
   sensitivity analysis (described, no tests).

The official run then predicts all 885 triangles once (12 processes, `nohup caffeinate -dims`, progress file).
Expected 3–4 hours; if not finished after 12 hours, it is stopped and reported. Saved: the draws of
U = sum_{w=2..10} C^inc_{w,10} per triangle (float32, both versions follow from U), the latest paid, statuses,
diagnostics and timings, with SHA-256, before targets are read.

## 5. A3: generic TabPFN, zero-shot ("domain prior vs generic prior")

Package `tabpfn` 10.4.0 (Prior Labs; code licence Apache 2.0). It does not import with scikit-learn 1.10.0, the
version in uv.lock (an import error in tabpfn's scikit-learn compatibility module), so it cannot be a dependency group
of the main lock without changing the main environment. It therefore runs in a separate environment pinned in
requirements/benchmarks.in → requirements/benchmarks.txt (hashes; scikit-learn 1.9.1, every other shared package at
its uv.lock version), created with `uv venv` + `uv pip sync` outside the repository. uv.lock is not changed.
Weights: the TabPFN v2 regressor `tabpfn-v2-regressor.ckpt` (Hugging Face Prior-Labs/TabPFN-v2-reg, SHA-256
2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736), Prior Labs License 1.1 (Apache 2.0 plus an
attribution clause: "Built with PriorLabs-TabPFN"), downloaded without an account and without accepting further
terms; academic and commercial use are allowed. Newer weights (TabPFN 2.5, 2.6, 3, 3.5) carry non-commercial licences
whose download needs a browser-based licence acceptance by the user; they are not used here (a possible later
sensitivity if the project lead accepts those terms). Package version, checkpoint file name and its SHA-256 are
recorded in the prediction metadata. Inference on CPU (deterministic: refitting with the same `random_state`
reproduces the quantiles exactly), fixed `random_state` 20261283.

Draws: TabPFN returns a predictive bar distribution per query row. Each row is represented by its K = 1,000
quantiles at levels (k − 0.5)/K (the same number of draws as the Phase 1 ODP and BF baselines).

**F-A, within-triangle** (one TabPFN fit per triangle, the triangle itself is the only context):
training rows = the upper cells with finite paid (up to 55), target = incremental paid loss ratio
(Paid_{i,j} − Paid_{i,j−1}) / EP_i (lag 1: Paid_{i,1} / EP_i); query rows = the 45 lower cells.
Features, two candidate sets:
- FA-base: i, j, c = i + j, log(EP_i / mean EP);
- FA-ay: FA-base plus, for accident year i at the valuation date, the latest cumulative paid LR, the latest cumulative
  case-incurred LR and the case-reserve LR (incurred − paid) / EP_i.
Candidates: {FA-base, FA-ay} × n_estimators {4, 8}. r_total draws = sum over lower cells of EP_i × cell draw /
sum EP. Primary: cells independent (each cell's K quantiles in an independent random permutation, seed 20261284);
sensitivity: comonotone (quantiles summed level by level). Point estimate: median of the r_total draws (the R7 rule
for ReservingPFN).

**F-B, across triangles** (one TabPFN fit, context = the 135 validation triangles, one row per triangle, target =
their realised r_total): features, two candidate sets:
- FB-full: the flattened upper triangle of cumulative paid LR and of cumulative case-incurred LR (55 + 55, by
  EP_i, NaN where missing), 10 log relative premiums log(EP_i / mean EP), line and data period (categorical);
- FB-diag: the latest diagonal of cumulative paid LR and case-incurred LR (10 + 10), the same premiums, line and
  data period.
Candidates: {FB-full, FB-diag} × n_estimators {4, 8}, chosen by leave-one-company-out cross-validation on the 44
validation companies (all triangles of the held-out company leave the context together). Query = each test triangle;
r_total draws are the K quantiles of its predictive distribution; point estimate = their median. Validation-fold
scores of F-B are the cross-validated ones. Caveat to state: F-B learns from the realised reserves of other (validation)
companies for the same accident years, information that was not available at the valuation date; this favours F-B.

Selection: within each framework the candidate with the lower mean validation CRPS of r_total (F-A: independent
draws; F-B: cross-validated); ties to the smaller feature set, then fewer estimators. Failure: an exception or
non-finite output gives a point mass at the paid chain-ladder reserve, counted. If the test inference of all of A3
would take more than 6 hours, it is stopped and reported.

Tests: F-A (independent, primary) and F-B against PFN and PFN + R8 (CRPS and RRE); F-A comonotone is descriptive.

## 6. Outputs and reproduction

- reports/paper_benchmarks/: A1 scales and validation objective, per-triangle metrics of every new method (both
  folds), prediction files of A2 and A3 (draws, float32, with JSON metadata and SHA-256), validation selection tables,
  summary tables, significance and cluster-bootstrap table, summary.md.
- reports/paper_tables/table_benchmarks_*.tex (English captions).
- scripts/reproduce_paper.py: rescoring of A2 and A3 from the committed prediction files, re-derivation of every s_b
  from the committed validation objective, all A1–A3 statistics and LaTeX tables. Not in the one-command scope (listed
  there): the Phase 1 draws behind A1 (not in the repository, as for the Phase 1 tables), the PIC regeneration, the
  CCL fits and the TabPFN inference.
- Code: src/baselines/ccl.py, src/baselines/tabpfn_reserving.py, scripts/run_paper_a1_calibration.py,
  scripts/run_paper_a2_ccl.py, scripts/run_paper_a3_tabpfn.py, scripts/run_paper_benchmarks_stats.py, tests.

Any departure from this plan is listed in reports/paper_benchmarks/summary.md with its reason.

## 7. CCL diagnostic refit with the monograph prior (registered 2026-12-16, after the CCL check)

Status: written and committed **before** the refit below is run. Approved by Jingxi on 2026-12-16 ("诊断性重拟合")
after the CCL check (reports/paper_benchmarks/ccl_check.md) did not pass: on Meyers' 200 triangles the official A2
predictions (hierarchical level prior) give Meyers' K-S statistic D = 17.6 against the critical value 9.6, where
Meyers (2015) reports 7.4. This refit asks one question: does the gap come from the registered fallback level prior?
It is a descriptive diagnostic of CCL alone. It does not replace or rescore the A2 results, does not change the A2
prior or primary version, makes no comparison with ReservingPFN or any other method, and is not counted among the
post hoc comparisons. No ReservingPFN model is trained or changed.

Triangles: the 200 insurer groups of Meyers (2015), Appendix A, Table 12, in the 1988–1997 data (commercial auto,
private passenger auto, workers' compensation, other liability, 50 each; 170 in the test fold, 30 in validation).

Model and sampler: src/baselines/ccl.py unchanged, `prior="monograph"` (alpha_w ~ N(log EP_w + logelr, sqrt 10), the
priors of section 4), with the settings of the official A2 run (configs/paper_benchmarks.yaml, ccl.settings: 4 chains ×
(1,000 warm-up + 1,000 draws), dense metric, max tree depth 10, target acceptance 0.95, seed 20261282 through the
per-triangle `company_rng`), 12 processes. Failure and warning rules as in section 4.

Saving: the draws of U = sum_{w=2..10} C^inc_{w,10} / sum EP and the diagnostics go to
reports/paper_benchmarks/a2_ccl_diag_meyers200.npz (.json with SHA-256), written by `save_once` before any target is
read; no A2 file is overwritten. The 30 validation triangles are expected to reproduce the validation-only run with the
monograph prior (runs/paper_a2_ccl_validation_monograph, same code, seed and settings); the check is reported.

Analysis, on Meyers' terms only: the percentile of the realised case incurred at lag 10 (summed over AY 2–10; AY 1 is
observed and does not change the percentile) in the predictive distribution; Meyers' D = max |p_(i) − 100 i / n| with
critical value 136 / sqrt(n), the one-sample K-S p-value, coverage of the central 90% and 95% intervals, shares below the
5th and above the 95th percentile, mean percentile and p-p plots, per line and for all four lines, next to Meyers (2015,
Figure 9), Meyers (2019, CAS Monograph No. 8, Figure 8.5) and our hierarchical-prior predictions on the same
triangles. For the illustrative insurer (commercial auto 353) the predictive mean and standard deviation of
sum_{w=1..10} C_{w,10} and the outcome's percentile, next to Meyers' Table 7. Run time and the distribution of warnings.
Failed triangles are counted and left out of the percentiles; non-finite draws are counted.

Sampler check (commercial auto 353 only, same monograph prior): (i) the official settings (from the refit above);
(ii) the same settings with another seed (20261290), for Monte Carlo variability; (iii) longer and more conservative,
4 chains × (2,000 warm-up + 5,000 draws), target acceptance 0.99; (iv) non-centred levels, alpha_w = log EP_w + logelr
+ sqrt(10) eta_w with eta_w ~ N(0, 1) (the same prior), official settings, implemented as a subclass in the diagnostic
script. Reported: predictive mean and standard deviation, the outcome's percentile, R-hat, divergences, run time. No
PyMC, Stan or JAGS is installed in the project environments; none is installed for this check, so there is no
independent sampler reference.

Verdict, fixed now: **"implementation correct, the gap comes from the fallback prior"** if all of
(1) D for all four lines (n = 200) ≤ 12.0 (Meyers' two editions report 7.4 and 10.8);
(2) D per line ≤ 19.2 for commercial auto, private passenger auto and workers' compensation, and ≤ 20.8 for other
liability (Meyers' own values reach 19.1 and 20.8 there);
(3) the predictive standard deviation for insurer 353 under (i) within ±15% of Meyers' 1,901 (1,616 to 2,186).
Otherwise **"still inconsistent"**. The sampler check is descriptive: if (iii) or (iv) moves the standard deviation of
353 by more than 15% from (i), this is reported as sampler sensitivity.

Stop rule: if the refit has not finished after 2 hours, it is stopped and reported. Outputs:
scripts/run_paper_a2_ccl_diagnostic.py, reports/paper_benchmarks/ccl_diag_*.csv, ccl_diag_pp.png,
a2_ccl_diag_353.npz, and a new section of reports/paper_benchmarks/ccl_check.md.
