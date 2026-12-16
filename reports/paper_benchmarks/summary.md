# Additional benchmark comparisons for the paper (A1–A3): results

All three experiments are **post hoc**. The test fold was opened in Phase 4, so these comparisons are outside the
pre-registered test family (docs/preregistration.md R9): no Holm correction, and every p-value and interval below
is post hoc. No ReservingPFN model was trained or changed. R8 (s = 1.43), the pre-registered results and the
definitions of the main analysis are unchanged.

- Registration: docs/paper_benchmarks_plan.md, committed in 93e6c0c before any of the three experiments read a
  test-fold triangle. Every implementation choice below was made on the 135 validation triangles (44 companies)
  only. Each method's test run was done once. Its predictions and their SHA-256 were saved before any target was
  read.
- Target and metrics as in the main table: r_total = total outstanding paid reserve / total net earned premium of the
  triangle; CRPS (sample estimator), RRE = |point − y|, coverage and width of central intervals. 750 test triangles
  (241 companies), 135 validation triangles.
- Paired statistics: model minus comparator on the 750 test triangles; negative favours ReservingPFN. Intervals are
  95% company (GRCODE) cluster bootstrap intervals, B = 10,000, triangle-weighted ("tri.") and company-weighted
  ("com."). p-values are two-sided, from the Wilcoxon signed-rank test and the cross-sectional Diebold–Mariano test
  (normal approximations), reported as computed.

Files: benchmarks_summary.csv (descriptive: validation, test, by data period, line and R3 stratum),
benchmarks_significance.csv (all paired comparisons), the per-experiment files below and
reports/paper_tables/table_benchmarks_{a1,new,tests}.tex.

## Main findings

1. **A1 (calibrating every benchmark like R8).** Fitting a median-centred widening factor on the validation fold
   leaves every benchmark's test CRPS almost unchanged (absolute change ≤ 0.002; it rises slightly for ODP and both
   Bayes CSR versions). ReservingPFN and ReservingPFN + R8 keep a lower mean test CRPS than every calibrated
   benchmark. All 28 cluster intervals (7 benchmarks × 2 models × 2 weightings) exclude 0. The closest are calibrated BF (−0.0095, tri. [−0.0144, −0.0048]) and calibrated
   DeepTriangle (−0.0124, [−0.0179, −0.0067]). Both had their factor fitted on companies they were trained on.
2. **A2 (Meyers' correlated chain ladder on reported incurred).** CCL (primary version (b)) has test mean CRPS 0.0785
   against 0.0348 for ReservingPFN (difference −0.0437, tri. [−0.0552, −0.0338], com. [−0.0785, −0.0444]), RRE
   0.1499 against 0.0463, and 95% coverage 79.3%. CCL beats paid Mack on mean CRPS (0.0785 against 0.0970). It does
   worse on median CRPS (0.0244 against 0.0223).
3. **A3 (generic TabPFN, zero-shot).**
   - Within a single triangle (F-A), the generic prior is far behind: median CRPS 0.0352 against 0.0160. Its mean
     CRPS of 0.4061 is dominated by one product-liability triangle (CRPS 241.8); without that triangle the mean is
     0.0839.
   - Across triangles (F-B), TabPFN gets the 135 validation triangles and their realised reserves as labelled
     context. There it is close to ReservingPFN on mean CRPS: 0.0369 against 0.0348, difference −0.0020, tri.
     [−0.0068, 0.0027], com. +0.0002 [−0.0058, 0.0067]. Neither interval excludes 0, and the DM p-value is 0.35.
     ReservingPFN has the lower CRPS on 61% of triangles (Wilcoxon p = 4.0e-5), and the lower median CRPS (0.0160
     against 0.0183).
   - F-B does better than ReservingPFN on product liability, workers' compensation and the 15 sparse test
     triangles (see A3). F-B uses information that ReservingPFN does not have: realised reserves of other companies
     for the same accident years, which were not known at the valuation date.

## A1: validation-fold calibration of every benchmark

Procedure: the one used for R8 (scripts/fit_r8.py). Draws are widened about their median, x_s = m + s (x − m). s_b
minimises the mean validation CRPS of r_total on the grid 0.50, 0.51, …, 5.00 (ties to the smallest s). s_b is then
applied unchanged to the test fold. Inputs are the saved Phase 1 predictive draws (SHA-256 checked against the run's
outputs_sha256.json); no benchmark was rerun.

Checks, all passed (a1_checks.json):

- At s = 1 the widened scores reproduce the committed per-triangle CRPS, point, coverage and width exactly (maximum
  absolute difference 0.0) for Mack, ODP, BF, Bayes CSR, DeepTriangle and PIC.
- PIC's draws had not been saved. They were regenerated with the registered code, seed, triangle order and machine,
  and reproduce every metric of reports/phase4/pic_company_metrics.csv exactly, including its 56 failures (49 test,
  7 validation). PIC is therefore included.
- The statistics script re-derives every s_b from the committed validation objective (a1_objective.csv).

Runtime: 30 s.

| Benchmark | s_b | Val. CRPS raw → cal. | Val. cov95 raw → cal. | Test CRPS raw → cal. | Test median CRPS cal. | Test cov95 raw → cal. | Test W95 raw → cal. |
|---|---|---|---|---|---|---|---|
| Mack | 1.04 | 0.0522 → 0.0521 | 77.8 → 78.5 | 0.0970 → 0.0967 | 0.0225 | 70.3 → 72.1 | 0.483 → 0.503 |
| ODP bootstrap | 0.75 | 0.0525 → 0.0516 | 85.2 → 74.8 | 0.0956 → 0.0956 | 0.0230 | 78.9 → 68.7 | 1.325 → 0.994 |
| BF (in-sample s_b) | 0.87 | 0.0454 → 0.0452 | 86.7 → 83.0 | 0.0448 → 0.0444 | 0.0259 | 89.3 → 85.5 | 0.448 → 0.390 |
| Bayes CSR | 0.68 | 0.0483 → 0.0471 | 85.2 → 73.3 | 0.0953 → 0.0956 | 0.0239 | 86.8 → 70.0 | 2.044 → 1.390 |
| Bayes CSR (R4) | 0.68 | 0.0483 → 0.0471 | 85.2 → 73.3 | 0.0886 → 0.0906 | 0.0239 | 86.9 → 70.1 | 1.057 → 0.719 |
| DeepTriangle (in-sample s_b) | 0.86 | 0.0490 → 0.0488 | 90.4 → 87.4 | 0.0475 → 0.0472 | 0.0304 | 95.2 → 92.4 | 0.335 → 0.288 |
| PIC | 1.35 | 0.1165 → 0.1155 | 72.6 → 84.4 | 0.1290 → 0.1283 | 0.0180 | 67.5 → 77.2 | 0.865 → 1.168 |
| ReservingPFN (raw) | 1 | 0.0306 | 81.5 | 0.0348 | 0.0160 | 83.1 | 0.178 |
| ReservingPFN + R8 | 1.43 | 0.0299 | 92.6 | 0.0337 | 0.0163 | 94.0 | 0.255 |

Reading: for ODP, BF, Bayes CSR and DeepTriangle the CRPS-optimal factor is below 1. The validation CRPS asks these
methods to narrow, and their test 95% coverage falls (ODP 78.9 → 68.7%, Bayes CSR 86.8 → 70.0%). A factor below 1
together with coverage below nominal suggests that their predictive distributions are too wide on many triangles,
while the misses come from location errors that no widening about the median repairs. One factor cannot fix both, so
median widening does not make these benchmarks calibrated. Mack (1.04) and PIC (1.35) are widened, and PIC's
coverage improves from 67.5 to 77.2%.

Paired test comparisons (CRPS only: widening about the median leaves the point estimates, and so RRE, unchanged):

| Comparator (calibrated) | PFN − comp., tri. [95% CI] | com. [95% CI] | PFN + R8 − comp., tri. [95% CI] | com. [95% CI] | p Wilcoxon (PFN / R8) | p DM (PFN / R8) |
|---|---|---|---|---|---|---|
| Mack | −0.0619 [−0.1205, −0.0257] | −0.0876 [−0.1814, −0.0285] | −0.0630 [−0.1226, −0.0269] | −0.0892 [−0.1828, −0.0298] | 2.0e-17 / 5.3e-18 | 0.016 / 0.014 |
| ODP bootstrap | −0.0608 [−0.1200, −0.0263] | −0.0844 [−0.1741, −0.0301] | −0.0619 [−0.1197, −0.0275] | −0.0859 [−0.1745, −0.0325] | 2.1e-20 / 6.1e-21 | 0.016 / 0.014 |
| BF | −0.0095 [−0.0144, −0.0048] | −0.0091 [−0.0164, −0.0017] | −0.0106 [−0.0155, −0.0063] | −0.0107 [−0.0177, −0.0037] | 3.4e-21 / 7.4e-24 | 9.2e-5 / 5.3e-6 |
| Bayes CSR | −0.0608 [−0.0990, −0.0350] | −0.0782 [−0.1378, −0.0380] | −0.0619 [−0.1001, −0.0359] | −0.0798 [−0.1400, −0.0391] | 6.1e-29 / 5.0e-29 | 1.2e-4 / 9.9e-5 |
| Bayes CSR (R4) | −0.0558 [−0.0926, −0.0327] | −0.0731 [−0.1315, −0.0347] | −0.0569 [−0.0940, −0.0332] | −0.0746 [−0.1337, −0.0356] | 1.2e-28 / 9.8e-29 | 2.1e-4 / 1.7e-4 |
| DeepTriangle | −0.0124 [−0.0179, −0.0067] | −0.0110 [−0.0190, −0.0028] | −0.0135 [−0.0191, −0.0080] | −0.0125 [−0.0204, −0.0049] | 3.3e-32 / 2.5e-36 | 6.7e-6 / 4.1e-7 |
| PIC | −0.0934 [−0.1700, −0.0346] | −0.1314 [−0.2452, −0.0444] | −0.0945 [−0.1720, −0.0361] | −0.1330 [−0.2485, −0.0452] | 1.5e-9 / 5.4e-9 | 0.0076 / 0.0069 |

Caveat for the paper: BF (prior ELR and development pattern) and DeepTriangle were fitted in Phase 1 on the upper
triangles of the validation companies, so their s_b is an in-sample calibration. Mack, ODP, Bayes CSR and PIC use only
the triangle itself. ReservingPFN never saw a real triangle in training; its s = 1.43 was fitted on the same
validation fold.

## A2: correlated chain ladder (Meyers 2015) on reported incurred

Model, priors, likelihood and inference as registered (plan §4): Meyers' CCL on case incurred (Part 2 incurred − Part
4 bulk and IBNR), the exact Gaussian marginal when cells are left out, and the Phase 1 NUTS with the Phase 1 CSR
settings (4 chains × (1,000 + 1,000), dense metric, maximum tree depth 10, target acceptance 0.95). The analytic
gradient was checked against finite differences on all 135 validation triangles for both priors. With every cell
included, the likelihood equals Meyers' conditional recursion (unit test, and on 112 complete validation triangles).

Choices on the validation fold (a2_validation_selection.csv):

1. **Prior.** With the monograph prior (α_w ~ N(log EP_w + logelr, √10)), 6 of the 135 validation triangles had a
   predictive mean r_total above 10: product liability 18791 (145.7), other liability 3085 (25.9), private passenger
   auto 19780 (16.6), other liability 26824 (14.6), commercial auto 19780 (13.8), other liability 22020 (11.9). The
   registered fallback rule therefore applied: for all triangles, the hierarchical non-centred level prior of our CSR
   (α_w = log EP_w + logelr + τ η_w, τ ~ HalfNormal(1)). Validation mean CRPS fell from 0.152 to 0.061, and the
   largest predictive mean became 1.15. Runtimes: 18.2 min (monograph) and 28.7 min (hierarchical), 12 processes.
2. **Version.** Validation mean CRPS was 0.061226 for version (a) and 0.060845 for version (b), so (b) is primary
   and (a) is a sensitivity analysis.
   - k_line, the validation median of Paid_{1,10} / C^inc_{1,10}: 1.0 for commercial auto, medical malpractice,
     other liability, private passenger auto and product liability; 0.9845 for workers' compensation.
   - The factor is 1 because in most validation triangles (52–75% outside workers' compensation) paid and case
     incurred coincide for the oldest accident year at lag 10. So (a) and (b) differ only for workers'
     compensation.

Official run: all 885 triangles once, 12 processes, 116.6 minutes (median 73 s per triangle, maximum 11 min).
Predictions SHA-256 1d41169506d15d371ca44a6ad392f71db8694012329c8255892dd07433504cb9.

- Failures: 1. Workers' compensation 3000 (1988–1997, test) has no positive incurred cell, so it gets a point mass
  at the paid chain-ladder reserve.
- Convergence warnings: 400 of 750 test triangles and 68 of 135 validation triangles, counted and never excluded.
  - Almost all come from the divergence rule (more than 1% divergent transitions, i.e. more than 40 of 4,000). The
    median count is 44 divergent transitions per test triangle.
  - Split R-hat exceeds 1.05 on 16 test triangles (9 above 1.1) and on 10 validation triangles.
  - Triangles with a warning have lower mean test CRPS (0.049) than the 349 without a warning or failure (0.112).
- Validation-fold metrics of the official run equal those of the selection run, which is deterministic.

Test results (750 triangles):

| Method | CRPS mean | CRPS median | RRE mean | RRE median | Bias | Cov75 | Cov90 | Cov95 | Cov99.5 | W95 | Failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ReservingPFN | 0.0348 | 0.0160 | 0.0463 | 0.0226 | 0.0059 | 54.9 | 73.9 | 83.1 | 96.4 | 0.178 | 0 |
| ReservingPFN + R8 | 0.0337 | 0.0163 | 0.0463 | 0.0226 | 0.0059 | 72.1 | 88.4 | 94.0 | 99.3 | 0.255 | 0 |
| CCL (b), primary | 0.0785 | 0.0244 | 0.1499 | 0.0377 | 0.1217 | 54.4 | 72.1 | 79.3 | 92.0 | 0.640 | 1 |
| CCL (a), sensitivity | 0.0790 | 0.0249 | 0.1505 | 0.0382 | 0.1229 | 54.0 | 71.2 | 78.9 | 91.9 | 0.640 | 1 |

CCL over-reserves on average: bias +0.12, and the point estimate is the predictive mean. Its five largest CRPS values
are four other-liability triangles and one product-liability triangle with a predictive mean r_total between 2.2 and
3.2 against realised reserves below 0.09. By R3 stratum, its mean CRPS is 0.070 on the 735 non-sparse triangles and 0.507 on
the 15 sparse ones (ReservingPFN: 0.032 and 0.197).

Paired comparisons (primary version (b)):

| Model | Loss | Mean diff., tri. [95% CI] | com. [95% CI] | p Wilcoxon | p DM |
|---|---|---|---|---|---|
| ReservingPFN | CRPS | −0.0437 [−0.0552, −0.0338] | −0.0602 [−0.0785, −0.0444] | 2.0e-34 | 1.4e-17 |
| ReservingPFN | RRE | −0.1037 [−0.1330, −0.0790] | −0.1455 [−0.1917, −0.1059] | 6.6e-37 | 7.2e-18 |
| ReservingPFN + R8 | CRPS | −0.0448 [−0.0565, −0.0347] | −0.0618 [−0.0798, −0.0457] | 5.2e-35 | 3.5e-18 |
| ReservingPFN + R8 | RRE | −0.1037 [−0.1332, −0.0780] | −0.1455 [−0.1897, −0.1058] | 6.6e-37 | 7.2e-18 |

## A3: generic TabPFN, zero-shot

Software:

- Package tabpfn 10.4.0 (code licence Apache 2.0) with the TabPFN v2 regressor weights tabpfn-v2-regressor.ckpt
  (SHA-256 2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736). The weights are under the Prior Labs
  License 1.1: Apache 2.0 with an attribution clause, so the paper must state "Built with PriorLabs-TabPFN". They
  were downloaded without an account and without accepting further terms.
- Newer weights (TabPFN 2.5 and later) need a browser licence acceptance and have non-commercial licences, so they
  were not used.
- Inference ran on CPU and is deterministic, in the separate pinned environment of requirements/benchmarks.txt
  (scikit-learn 1.9.1, because tabpfn 10.4.0 does not import with the scikit-learn 1.10.0 of uv.lock). uv.lock is
  unchanged.

Validation selection (a3_validation_selection.csv; F-B scores are leave-one-company-out over the 44 validation
companies):

| Framework | Features | n_estimators | Val. CRPS (independent cells) | Val. CRPS (comonotone) | Minutes |
|---|---|---|---|---|---|
| F-A | base | 4 | 0.1130 | 0.0849 | 0.5 |
| F-A | base | 8 | 0.1018 | 0.0800 | 0.6 |
| F-A | ay | 4 | 0.0772 | 0.0652 | 0.5 |
| **F-A** | **ay** | **8** | **0.0753** | 0.0652 | 0.6 |
| **F-B** | **full** | **4** | **0.0357** | – | 2.1 |
| F-B | full | 8 | 0.0361 | – | 3.9 |
| F-B | diag | 4 | 0.0383 | – | 0.6 |
| F-B | diag | 8 | 0.0381 | – | 1.2 |

The registered primary F-A aggregation is independent cells. The comonotone version has a lower validation CRPS but
stays a sensitivity analysis, as registered.

Official run: all 885 triangles once, 4 processes. F-A took 4.3 min and F-B 2.7 min. There were no failures.
Predictions SHA-256 b603da8072bdf84fb28dde76a6d244035764df4c45c7955c26b4b582d36de10c.

Test results (750 triangles):

| Method | CRPS mean | CRPS median | RRE mean | RRE median | Bias | Cov75 | Cov90 | Cov95 | Cov99.5 | W95 | Failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TabPFN within-triangle (F-A) | 0.4061 | 0.0352 | 0.5240 | 0.0487 | 0.4801 | 52.8 | 70.3 | 78.0 | 90.0 | 5.773 | 0 |
| F-A, comonotone (sensitivity) | 0.3527 | 0.0385 | 0.1061 | 0.0302 | 0.0278 | 95.5 | 98.9 | 99.5 | 99.7 | 23.04 | 0 |
| TabPFN across-triangle (F-B) | 0.0369 | 0.0183 | 0.0498 | 0.0263 | −0.0120 | 69.6 | 86.4 | 92.1 | 99.1 | 0.269 | 0 |

F-A:

- The mean is dominated by product liability 9571 (1998–2007, sparse, 17 positive paid cells): predictive median
  r_total 311.9 against a realised 0.43, CRPS 241.8. Without this triangle the F-A mean CRPS is 0.0839.
- The comonotone sensitivity version has very wide intervals (mean 95% width 23.0).

F-B by subgroup (test mean CRPS; benchmarks_summary.csv):

| Subgroup | ReservingPFN | ReservingPFN + R8 | F-B |
|---|---|---|---|
| 1988–1997 | 0.0318 | 0.0310 | 0.0368 |
| 1998–2007 | 0.0379 | 0.0365 | 0.0370 |
| Commercial auto | 0.0239 | 0.0237 | 0.0274 |
| Medical malpractice | 0.0477 | 0.0462 | 0.0689 |
| Other liability | 0.0458 | 0.0440 | 0.0500 |
| Private passenger auto | 0.0117 | 0.0117 | 0.0139 |
| Product liability | 0.1023 | 0.0980 | 0.0877 |
| Workers' compensation | 0.0282 | 0.0274 | 0.0248 |
| Non-sparse (735) | 0.0315 | 0.0308 | 0.0358 |
| Sparse (15) | 0.1973 | 0.1797 | 0.0879 |

Paired comparisons:

| Model | Comparator | Loss | Mean diff., tri. [95% CI] | com. [95% CI] | p Wilcoxon | p DM |
|---|---|---|---|---|---|---|
| ReservingPFN | F-A | CRPS | −0.3713 [−1.0822, −0.0420] | −0.5483 [−1.5546, −0.0407] | 2.6e-53 | 0.25 |
| ReservingPFN | F-A | RRE | −0.4777 [−1.3877, −0.0527] | −0.7036 [−1.9996, −0.0500] | 4.7e-45 | 0.25 |
| ReservingPFN + R8 | F-A | CRPS | −0.3724 [−1.0775, −0.0428] | −0.5499 [−1.5569, −0.0424] | 3.4e-57 | 0.25 |
| ReservingPFN + R8 | F-A | RRE | −0.4777 [−1.3783, −0.0528] | −0.7036 [−1.9984, −0.0502] | 4.7e-45 | 0.25 |
| ReservingPFN | F-B | CRPS | −0.0020 [−0.0068, 0.0027] | +0.0002 [−0.0058, 0.0067] | 4.0e-5 | 0.35 |
| ReservingPFN | F-B | RRE | −0.0036 [−0.0096, 0.0026] | −0.0007 [−0.0084, 0.0077] | 9.5e-5 | 0.22 |
| ReservingPFN + R8 | F-B | CRPS | −0.0032 [−0.0076, 0.0012] | −0.0014 [−0.0072, 0.0045] | 3.4e-5 | 0.13 |
| ReservingPFN + R8 | F-B | RRE | −0.0036 [−0.0097, 0.0028] | −0.0007 [−0.0084, 0.0081] | 9.5e-5 | 0.22 |

How to read the two frameworks:

- F-A sees what ReservingPFN sees: one triangle. On that information set the generic prior is clearly worse: median
  CRPS 0.0352 against 0.0160, ReservingPFN better on 76% of triangles.
- F-B is a supervised meta-learner on real data. Its context is the realised reserves of the validation companies
  for the same accident years and data periods. That information did not exist at the valuation date, and its
  hyperparameters were chosen by cross-validation on those labels. ReservingPFN uses no real labels except the
  single factor s = 1.43.
- Given that advantage, F-B matches ReservingPFN on mean CRPS: no interval excludes 0. It is better on product
  liability, workers' compensation and the sparse stratum. ReservingPFN is better on the majority of triangles and
  on the median.
- The paper should not claim that ReservingPFN beats a generic tabular foundation model that has labelled real
  context. It can claim that it beats one that has only the triangle.

## Departures from the plan and notes

- No analysis departs from the registered plan. The two registered data-dependent rules applied as written: the CCL
  prior fallback (monograph → hierarchical) and the choice of version (b).
- Failure counts of the calibrated A1 benchmarks in benchmarks_summary.csv are those of their raw predictions. A
  point mass stays a point mass under widening, so failures are inherited and not counted again.
- Multiplicity: these experiments add 26 distinct post hoc comparisons (A1: 7 calibrated benchmarks × 2 models,
  CRPS; A2: 2 models × CRPS and RRE; A3: 2 comparators × 2 models × CRPS and RRE). They are counted in
  reports/phase4/posthoc_comparison_count.csv (scripts/run_phase4_comparison_count.py): 401 distinct post hoc
  comparisons, 329 of them new, after 375 and 303 before A1–A3. The paper wording is in docs/paper_writing_notes.md §7.
- CCL check (added after these results, reports/paper_benchmarks/ccl_check.md, in Chinese): on Meyers' 200 triangles
  the official CCL predictions fail Meyers' own validation (K-S D 17.6 against 9.6). A registered diagnostic refit of
  those triangles with the monograph prior (docs/paper_benchmarks_plan.md §7) reproduces his results (D 7.9 against
  7.4; insurer 353 predictive SD 1,909 against 1,901), so the implementation is correct and the gap comes from the
  registered hierarchical level prior. Both are descriptive diagnostics of CCL alone and are not counted as
  comparisons; the A2 results above are unchanged.
- The work was done on the branch claude/project-thread-tfogd0 (branch name set by the session environment), started
  from master at 71bbcea. Master at 5b75f76 was merged into it before the final checks. Relative to master the branch
  adds files only, apart from scripts/reproduce_paper.py.

## Reproduction

scripts/reproduce_paper.py covers these parts from committed files:

- rescoring of A2 and A3 from the committed prediction files (SHA-256 checked);
- re-derivation of every A1 factor from the committed validation objective;
- all A1–A3 statistics, cluster intervals and LaTeX tables.

Its comparison step includes reports/paper_benchmarks/*.csv.

Not in the one-command scope (each is a separate run):

- A1 calibration, which needs the Phase 1 predictive draws (runs/phase1_20261215T031556Z, not in the repository, as
  for the Phase 1 tables) and regenerates PIC's draws: `uv run python scripts/run_paper_a1_calibration.py`
  (about 30 s).
- CCL fits: `uv run python scripts/run_paper_a2_ccl.py --validation --prior monograph`, then `--validation --prior
  hierarchical`, `--select` and `--official --workers 12` (about 2 h on 12 cores; `--official` refuses to overwrite
  the committed predictions).
- TabPFN inference, in the separate environment: `uv venv <env> --python 3.12`, `uv pip sync --python <env>
  --require-hashes requirements/benchmarks.txt`, then `<env>/bin/python scripts/run_paper_a3_tabpfn.py --validation`
  and `--official`. `--rescore` runs in the main environment.

Checks, run on this branch after master (5b75f76) was merged in:

- `uv run pytest`: 134 passed, 2 skipped (onnx is not installed; tabpfn is not in the main environment).
  tests/test_paper_benchmarks.py in the TabPFN environment: 19 passed, including the TabPFN end-to-end canary.
- `uv run python scripts/reproduce_paper.py` (CPU): exit code 0. 65 tables compared with git HEAD: 31 bitwise
  identical, 34 numerically equivalent, 0 failed.
  - The rescored A2 and A3 per-triangle metrics are bitwise identical.
  - benchmarks_summary.csv and benchmarks_significance.csv are numerically equivalent (maximum absolute difference
    1.4e-05). They are computed from ReservingPFN's per-triangle metrics, which the run recomputes by fresh inference.
