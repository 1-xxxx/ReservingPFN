# ReservingPFN

**Amortized Bayesian inference for non-life loss reserving.** ReservingPFN is a prior-data fitted network (PFN) trained
only on synthetic run-off triangles drawn from an explicit actuarial prior. Given a real 10 × 10 paid and case-incurred
triangle, it returns a full predictive distribution of the outstanding reserve in one forward pass, with no fitting to
the company.

> [!NOTE]
> **Informal research release · December 2026**
> This repository shares code, trained models and preliminary results. The manuscript is still being revised.
> The work has not been peer reviewed or independently reproduced. It is intended for research and education.

[Findings](#findings) · [Method](#method) · [Theory and proofs](#theory-and-proofs) · [Evaluation protocol](#evaluation-protocol) ·
[Quick start](#quick-start) · [Reproduce the results](#reproduce-the-results) · [Data](#data) · [Use of AI](#use-of-ai) · [Citation and license](#citation-and-license)

## Findings

The test set contains 750 triangles from 241 companies in the CAS Schedule P database, covering six lines and
two accident-year periods (1988–1997 and 1998–2007). We predict remaining payments through development year 10
divided by earned premium. The continuous ranked probability score (CRPS) evaluates the whole distribution.
Lower scores are better.

1. **Accuracy on held-out companies.** Mean CRPS was **0.0348** for the zero-shot model, **0.0448** for
   Bornhuetter–Ferguson (BF) and **0.0475** for DeepTriangle. These are reductions of 22% and 27% in mean CRPS.
   The gains over both methods remained significant in the [company-cluster analysis](#evaluation-protocol).
2. **Intervals were too narrow.** The nominal 95% interval covered **83.1%** of outcomes. Scaling the spread by
   1.43 using 135 real validation triangles raised coverage to **94.0%** and increased mean width from 0.178 to
   0.255 of premium. This calibration uses realized reserves. Its availability depends on the valuation date.
3. **Case-incurred data helped.** At the same training budget of two million triangles, removing this input
   raised mean CRPS from 0.0347 to 0.0419. At five million triangles, a similarly sized MLP trained on the
   same prior scored 0.0367 versus 0.0348 for the transformer. One MLP run showed no significant difference
   (paired test, p = 0.22). Architectural equivalence remains unproven.
4. **Simpler priors produced narrower intervals.** Two reduced priors scored 0.0373 and 0.0379. After fitting a
   separate spread factor for each model, the difference from the full prior was no longer significant.
5. **Longer training reduced coverage.** Across three runs at each budget, 95% coverage on real triangles fell
   from 95.1–96.4% at 500,000 synthetic triangles to 81.5–83.1% at five million. Mean CRPS showed no clear
   improvement. The [exact-posterior check](#empirical-check-against-an-exact-posterior) suggests that a gap
   between the synthetic prior and real claims experience may help explain this pattern.

### Main results

| Method | Mean CRPS | Median CRPS | Mean abs. error | 95% coverage | Mean 95% width |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ReservingPFN, zero-shot** | 0.0348 | 0.0160 | 0.0463 | 83.1% | 0.178 |
| **ReservingPFN, calibrated** (s = 1.43) | 0.0337 | 0.0163 | 0.0463 | 94.0% | 0.255 |
| Bornhuetter–Ferguson | 0.0448 | 0.0271 | 0.0563 | 89.3% | 0.448 |
| DeepTriangle | 0.0475 | 0.0319 | 0.0642 | 95.2% | 0.335 |
| Bayesian CSR, with failure rule | 0.0886 | 0.0236 | 0.2098 | 86.9% | 1.057 |
| Bayesian CSR | 0.0953 | 0.0237 | 0.3618 | 86.8% | 2.044 |
| ODP bootstrap | 0.0956 | 0.0229 | 0.1486 | 78.9% | 1.325 |
| Mack chain ladder | 0.0970 | 0.0223 | 0.1486 | 70.3% | 0.483 |
| *Added after the test run (post hoc):* | | | | | |
| TabPFN v2, across triangles † | 0.0369 | 0.0183 | 0.0498 | 92.1% | 0.268 |
| Correlated chain ladder (hierarchical prior) | 0.0785 | 0.0244 | 0.1499 | 79.3% | 0.640 |
| Paid–incurred chain | 0.1290 | 0.0180 | 0.2227 | 67.5% | 0.865 |
| TabPFN v2, within one triangle | 0.4061 | 0.0352 | 0.5240 | 78.0% | 5.773 |

† Uses 135 real triangles with their realized reserves as context, which would not be available at a real valuation date.

CRPS, error and width are shares of premium. The large means of the chain-ladder methods come from a minority of
irregular triangles; their medians are much closer.

![Empirical coverage against median interval width for the main comparison methods](docs/figures/coverage_width.png)

*Coverage against median interval width on the test triangles; the dotted line is the nominal level. "ReservingPFN + R8"
is the calibrated model.*

### Where it does not work

- **Sparse triangles.** On the 15 test triangles with at most 27 of 55 positive paid cells, mean CRPS is 0.197, more
  than twice that of BF (0.095) and DeepTriangle (0.077).
- **Products liability.** DeepTriangle is slightly better (0.096 against 0.102).
- **The later period.** For accident years 1998–2007 alone, an advantage over BF and DeepTriangle cannot be claimed: the
  company-weighted intervals of the difference include zero.
- **Paid data only.** Without case-incurred data, the advantage over BF is small and not shown to differ from zero.
- **Generic tabular models.** TabPFN v2 does poorly on a single triangle, but given 135 real triangles with known
  outcomes it reaches a similar CRPS (difference −0.0020, 95% interval −0.0068 to 0.0027). We do not claim to
  outperform tabular foundation models in general.
- **A pre-specified sanity check failed.** Adding a large settled claim to the latest diagonal should have raised that
  accident year's reserve in at least 27 of 30 triangles. It did so in 9.
- **Scope.** There is no tail beyond development year 10, no one-year claims development result, no joint distribution
  across accident years, and no claim about Solvency II or any other capital standard.

### Short histories and sensitivity to simulated case reserves

**Short histories.** We tested a separate model by keeping only the latest accident years of mature portfolios.
With four years, its mean CRPS was 0.0656 against 0.0840 for BF. With five years, the scores were 0.0583 and
0.0723. The extension trained on 3–10 years. With two years it still scored better on average, but with one year
it scored 0.3644 against 0.3530 and tended to understate the reserve. Both are extrapolations. These exploratory
tests may be optimistic for genuinely new portfolios.
[Full results](reports/phase4/coldstart_curve.md) · [Curve](reports/paper_figures/fig_coldstart_curve.pdf)

**Case reserves.** The original simulator uses realized future attritional payments to construct simulated case
reserves. We tested a version based on expected payments at current cost levels. Across three matched pairs
of training runs, mean CRPS changed by −0.0003 (expected minus realized, triangle-weighted 95% company-cluster
interval [−0.0022, 0.0019]). There was no clear loss of accuracy. Uncalibrated 95% coverage rose from
81.5–83.1% to 87.9–88.4%, still below nominal. The experiment was exploratory. The average across pairs was
added after seeing the individual results.
[Plan](docs/paper_revision_plan.md) · [Individual runs](reports/phase4/ablation_significance.csv) ·
[Paired comparisons](reports/paper_revision/revision_comparisons.csv) · [Coverage](reports/paper_revision/revision_descriptive.csv)

## Method

![Training on simulated triangles, inference on real ones](docs/figures/overview.png)

**Prior.** A simulator draws complete 10 × 10 squares of paid and case-incurred loss ratios. It combines:

- development patterns (exponential, Weibull, log-logistic), settlement-speed changes and three noise structures;
- calendar-year inflation with regime shifts;
- reporting delay, case-reserve adequacy cycles and recoveries, which allow negative increments;
- large losses, catastrophe years and calendar-year shocks;
- data artifacts.

Its ranges came from the literature and from the upper triangles of validation companies only, and it was frozen before
the network was trained. See [`configs/phase2_prior.yaml`](configs/phase2_prior.yaml) and
[`src/prior_engine/generator.py`](src/prior_engine/generator.py).

**Network.** A transformer encoder (8 layers, width 256, 6.4 million parameters) reads the 55 observed cells as tokens
and answers 10 queries: the reserves of accident years 2 to 10 and the total. Each answer is a distribution over 200
bins. The main model saw 5 million synthetic triangles, each once, which took about 47 minutes on an Apple M4 Max.
Exported to ONNX, it needs about 2 ms per triangle on a CPU. See
[`src/model/reserving_pfn.py`](src/model/reserving_pfn.py).

**Calibration.** The calibrated version stretches the predictive distribution around its median by one factor,
$`Q_s(u) = m + s\,(Q(u) - m)`$. The main factor is shared by all lines and periods.
In an [exploratory cross-period check](reports/phase4/review_oot_r8.csv), fitting the scale on the 67 earlier
validation triangles alone gave a factor of 1.57 and 96.5% coverage on the 373 later test triangles. The prior
design used both periods, so this checks transfer of the scale factor only.

## Theory and proofs

These draft results describe the population training objective, the effect of using 200 bins and the limits of training
under a fixed prior. They do not guarantee convergence of a finite network. Proposition 1 is standard.

**Notation.** $`x`$ is the observed upper triangle with premiums, $`y`$ a reserve target, $`\Pi`$ the prior and
$`p(x,y)`$ the joint distribution it implies. The population objective for a predictor # ReservingPFN

**Amortized Bayesian inference for non-life loss reserving.** ReservingPFN is a prior-data fitted network (PFN) trained
only on synthetic run-off triangles drawn from an explicit actuarial prior. Given a real 10 × 10 paid and case-incurred
triangle, it returns a full predictive distribution of the outstanding reserve in one forward pass, with no fitting to
the company.

> [!NOTE]
> **Informal research release · December 2026**
> This repository shares code, trained models and preliminary results. The manuscript is still being revised.
> The work has not been peer reviewed or independently reproduced. It is intended for research and education.

[Findings](#findings) · [Method](#method) · [Theory and proofs](#theory-and-proofs) · [Evaluation protocol](#evaluation-protocol) ·
[Quick start](#quick-start) · [Reproduce the results](#reproduce-the-results) · [Data](#data) · [Use of AI](#use-of-ai) · [Citation and license](#citation-and-license)

## Findings

The test set contains 750 triangles from 241 companies in the CAS Schedule P database, covering six lines and
two accident-year periods (1988–1997 and 1998–2007). We predict remaining payments through development year 10
divided by earned premium. The continuous ranked probability score (CRPS) evaluates the whole distribution.
Lower scores are better.

1. **Accuracy on held-out companies.** Mean CRPS was **0.0348** for the zero-shot model, **0.0448** for
   Bornhuetter–Ferguson (BF) and **0.0475** for DeepTriangle. These are reductions of 22% and 27% in mean CRPS.
   The gains over both methods remained significant in the [company-cluster analysis](#evaluation-protocol).
2. **Intervals were too narrow.** The nominal 95% interval covered **83.1%** of outcomes. Scaling the spread by
   1.43 using 135 real validation triangles raised coverage to **94.0%** and increased mean width from 0.178 to
   0.255 of premium. This calibration uses realized reserves. Its availability depends on the valuation date.
3. **Case-incurred data helped.** At the same training budget of two million triangles, removing this input
   raised mean CRPS from 0.0347 to 0.0419. At five million triangles, a similarly sized MLP trained on the
   same prior scored 0.0367 versus 0.0348 for the transformer. One MLP run showed no significant difference
   (paired test, p = 0.22). Architectural equivalence remains unproven.
4. **Simpler priors produced narrower intervals.** Two reduced priors scored 0.0373 and 0.0379. After fitting a
   separate spread factor for each model, the difference from the full prior was no longer significant.
5. **Longer training reduced coverage.** Across three runs at each budget, 95% coverage on real triangles fell
   from 95.1–96.4% at 500,000 synthetic triangles to 81.5–83.1% at five million. Mean CRPS showed no clear
   improvement. The [exact-posterior check](#empirical-check-against-an-exact-posterior) suggests that a gap
   between the synthetic prior and real claims experience may help explain this pattern.

### Main results

| Method | Mean CRPS | Median CRPS | Mean abs. error | 95% coverage | Mean 95% width |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ReservingPFN, zero-shot** | 0.0348 | 0.0160 | 0.0463 | 83.1% | 0.178 |
| **ReservingPFN, calibrated** (s = 1.43) | 0.0337 | 0.0163 | 0.0463 | 94.0% | 0.255 |
| Bornhuetter–Ferguson | 0.0448 | 0.0271 | 0.0563 | 89.3% | 0.448 |
| DeepTriangle | 0.0475 | 0.0319 | 0.0642 | 95.2% | 0.335 |
| Bayesian CSR, with failure rule | 0.0886 | 0.0236 | 0.2098 | 86.9% | 1.057 |
| Bayesian CSR | 0.0953 | 0.0237 | 0.3618 | 86.8% | 2.044 |
| ODP bootstrap | 0.0956 | 0.0229 | 0.1486 | 78.9% | 1.325 |
| Mack chain ladder | 0.0970 | 0.0223 | 0.1486 | 70.3% | 0.483 |
| *Added after the test run (post hoc):* | | | | | |
| TabPFN v2, across triangles † | 0.0369 | 0.0183 | 0.0498 | 92.1% | 0.268 |
| Correlated chain ladder (hierarchical prior) | 0.0785 | 0.0244 | 0.1499 | 79.3% | 0.640 |
| Paid–incurred chain | 0.1290 | 0.0180 | 0.2227 | 67.5% | 0.865 |
| TabPFN v2, within one triangle | 0.4061 | 0.0352 | 0.5240 | 78.0% | 5.773 |

† Uses 135 real triangles with their realized reserves as context, which would not be available at a real valuation date.

CRPS, error and width are shares of premium. The large means of the chain-ladder methods come from a minority of
irregular triangles; their medians are much closer.

![Empirical coverage against median interval width for the main comparison methods](docs/figures/coverage_width.png)

*Coverage against median interval width on the test triangles; the dotted line is the nominal level. "ReservingPFN + R8"
is the calibrated model.*

### Where it does not work

- **Sparse triangles.** On the 15 test triangles with at most 27 of 55 positive paid cells, mean CRPS is 0.197, more
  than twice that of BF (0.095) and DeepTriangle (0.077).
- **Products liability.** DeepTriangle is slightly better (0.096 against 0.102).
- **The later period.** For accident years 1998–2007 alone, an advantage over BF and DeepTriangle cannot be claimed: the
  company-weighted intervals of the difference include zero.
- **Paid data only.** Without case-incurred data, the advantage over BF is small and not shown to differ from zero.
- **Generic tabular models.** TabPFN v2 does poorly on a single triangle, but given 135 real triangles with known
  outcomes it reaches a similar CRPS (difference −0.0020, 95% interval −0.0068 to 0.0027). We do not claim to
  outperform tabular foundation models in general.
- **A pre-specified sanity check failed.** Adding a large settled claim to the latest diagonal should have raised that
  accident year's reserve in at least 27 of 30 triangles. It did so in 9.
- **Scope.** There is no tail beyond development year 10, no one-year claims development result, no joint distribution
  across accident years, and no claim about Solvency II or any other capital standard.

### Short histories and sensitivity to simulated case reserves

**Short histories.** We tested a separate model by keeping only the latest accident years of mature portfolios.
With four years, its mean CRPS was 0.0656 against 0.0840 for BF. With five years, the scores were 0.0583 and
0.0723. The extension trained on 3–10 years. With two years it still scored better on average, but with one year
it scored 0.3644 against 0.3530 and tended to understate the reserve. Both are extrapolations. These exploratory
tests may be optimistic for genuinely new portfolios.
[Full results](reports/phase4/coldstart_curve.md) · [Curve](reports/paper_figures/fig_coldstart_curve.pdf)

**Case reserves.** The original simulator uses realized future attritional payments to construct simulated case
reserves. We tested a version based on expected payments at current cost levels. Across three matched pairs
of training runs, mean CRPS changed by −0.0003 (expected minus realized, triangle-weighted 95% company-cluster
interval [−0.0022, 0.0019]). There was no clear loss of accuracy. Uncalibrated 95% coverage rose from
81.5–83.1% to 87.9–88.4%, still below nominal. The experiment was exploratory. The average across pairs was
added after seeing the individual results.
[Plan](docs/paper_revision_plan.md) · [Individual runs](reports/phase4/ablation_significance.csv) ·
[Paired comparisons](reports/paper_revision/revision_comparisons.csv) · [Coverage](reports/paper_revision/revision_descriptive.csv)

## Method

![Training on simulated triangles, inference on real ones](docs/figures/overview.png)

**Prior.** A simulator draws complete 10 × 10 squares of paid and case-incurred loss ratios. It combines:

- development patterns (exponential, Weibull, log-logistic), settlement-speed changes and three noise structures;
- calendar-year inflation with regime shifts;
- reporting delay, case-reserve adequacy cycles and recoveries, which allow negative increments;
- large losses, catastrophe years and calendar-year shocks;
- data artifacts.

Its ranges came from the literature and from the upper triangles of validation companies only, and it was frozen before
the network was trained. See [`configs/phase2_prior.yaml`](configs/phase2_prior.yaml) and
[`src/prior_engine/generator.py`](src/prior_engine/generator.py).

**Network.** A transformer encoder (8 layers, width 256, 6.4 million parameters) reads the 55 observed cells as tokens
and answers 10 queries: the reserves of accident years 2 to 10 and the total. Each answer is a distribution over 200
bins. The main model saw 5 million synthetic triangles, each once, which took about 47 minutes on an Apple M4 Max.
Exported to ONNX, it needs about 2 ms per triangle on a CPU. See
[`src/model/reserving_pfn.py`](src/model/reserving_pfn.py).

**Calibration.** The calibrated version stretches the predictive distribution around its median by one factor,
$`Q_s(u) = m + s\,(Q(u) - m)`$. The main factor is shared by all lines and periods.
In an [exploratory cross-period check](reports/phase4/review_oot_r8.csv), fitting the scale on the 67 earlier
validation triangles alone gave a factor of 1.57 and 96.5% coverage on the 373 later test triangles. The prior
design used both periods, so this checks transfer of the scale factor only.

## Theory and proofs

The statements below say what the network learns, how much the 200 bins cost, and what training cannot fix. They are
draft results. Proposition 1 is standard and included for context only.

**Notation.** $`x`$ is the observed upper triangle with premiums, $`y`$ a reserve target, $`\Pi`$ the prior and
$`p(x,y)`$ the joint distribution it implies. q`$ is
$`\mathcal{L}(q) = \mathbb{E}_{(x,y)\sim p}[-\log q(y \mid x)]`$. For distribution functions with finite mean, let
$`D(F,G) = \bigl(\int (F-G)^2\,dz\bigr)^{1/2}`$, the Cramér distance.

### Proposition 1: the training target is the Bayesian posterior predictive

Assume the conditional law has a density with respect to the same reference measure as the forecasts.
If $`\mathcal{L}`$ is finite at $`p(\cdot \mid \cdot)`$, then for every conditional density $`q`$

```math
\mathcal{L}(q) - \mathcal{L}\bigl(p(\cdot\mid\cdot)\bigr)
  = \mathbb{E}_{x\sim p}\Bigl[\mathrm{KL}\bigl(p(\cdot\mid x)\,\|\,q(\cdot\mid x)\bigr)\Bigr] \;\ge\; 0,
```

with equality if and only if $`q(\cdot \mid x) = p(\cdot \mid x)`$ for almost every $`x`$.

<details>
<summary>Proof</summary>

Write $`p(x,y) = p(x)\,p(y\mid x)`$. The difference of the two losses is
$`\mathbb{E}_{x}\bigl[\int p(y\mid x)\log\frac{p(y\mid x)}{q(y\mid x)}\,dy\bigr]`$, which is the expected
Kullback–Leibler divergence. By Gibbs' inequality it is non-negative and vanishes only if the two densities agree
almost everywhere. By Bayes' theorem, $`p(y\mid x) = \int p(y\mid x,\theta)\,\Pi(d\theta\mid x)`$. ∎

</details>

### Proposition 2: optimal bin probabilities, including for outcomes with point masses

Reserves can be exactly zero, so they need not have a density. The network outputs
$`q(y\mid x) = \sum_{k=1}^{K} w_k(x)\,u_k(y)`$ with fixed bins $`B_k`$ and fixed shapes $`u_k`$: uniform on the interior
bins, half-normal on the two outer ones. If $`\mathbb{E}_p[Y^2] \lt \infty`$, the minimizer of $`\mathcal{L}`$ in this
class is

```math
w_k^\ast(x) = \Pr\nolimits_p(Y \in B_k \mid x), \qquad k = 1,\dots,K .
```

<details>
<summary>Proof</summary>

The bins are disjoint, so for $`y \in B_k`$ we have $`-\log q(y\mid x) = -\log w_k(x) - \log u_k(y)`$. This holds for
every real $`y`$, so no density of $`Y`$ is needed. Hence $`\mathcal{L}(q)`$ is the sum of two terms:

1. $`\mathbb{E}_{x}\bigl[-\sum_{k} \Pr\nolimits_p(Y\in B_k\mid x)\,\log w_k(x)\bigr]`$
2. $`\mathbb{E}_{(x,y)}\bigl[-\log u_{k(y)}(y)\bigr]`$, where $`k(y)`$ is the bin containing $`y`$

The second term does not depend on the weights $`w_k`$. It is finite because $`-\log u_k`$ is constant on interior bins and
grows quadratically on the outer ones, and $`\mathbb{E}_p[Y^2] \lt \infty`$. For each $`x`$ the first term is a
cross-entropy between two probability vectors, which by Gibbs' inequality is minimized only when they are equal. ∎

</details>

### Proposition 3: a bound on the cost of binning

Fix $`x`$. Let $`F`$ be the distribution function of $`Y`$ given $`x`$, with finite mean, let $`\hat F`$ be the binned
distribution with the exact bin probabilities $`w_k`$, and let $`b_1 \lt \dots \lt b_{K-1}`$ be the bin edges.

(i) The excess expected CRPS of $`\hat F`$ over $`F`$ is

```math
\int \bigl(\hat F(z)-F(z)\bigr)^2 dz \;\le\; \sum_{k=2}^{K-1}(b_k-b_{k-1})\,w_k^2 + \tau_1 + \tau_K ,
```

```math
\tau_1 = w_1\Bigl(\mathbb{E}_F\bigl[(b_1-Y)_+\bigr] + w_1\sigma_1\sqrt{2/\pi}\Bigr), \qquad
\tau_K = w_K\Bigl(\mathbb{E}_F\bigl[(Y-b_{K-1})_+\bigr] + w_K\sigma_K\sqrt{2/\pi}\Bigr),
```

where $`\sigma_1, \sigma_K`$ are the scales of the half-normal tails.

(ii) For an interior bin and a probability level $`F(b_{k-1}-) \lt u \le F(b_k-)`$, the two lower quantiles at $`u`$
lie in the closure of the bin and differ by at most its width.

As a diagnostic, we substituted the network's bin probabilities for the unknown exact ones. The median ratio of
the interior term to the model's expected CRPS under its own forecast was 0.3% across the test set. This calculation
excludes the two tail terms and cannot bound the full prediction error.

<details>
<summary>Proof</summary>

(i) For $`Y\sim F`$ and any $`G`$ with finite mean,
$`\mathbb{E}\bigl[(G(z)-\mathbf{1}\{Y\le z\})^2\bigr] = G(z)^2 - 2G(z)F(z) + F(z)`$. Subtracting the same expression
with $`G = F`$ and integrating over $`z`$ gives an excess CRPS of $`\int (G-F)^2\,dz`$.

Write $`F(b-)`$ for left limits. $`\hat F`$ is continuous and $`w_k = F(b_k-) - F(b_{k-1}-)`$, so
$`\hat F(b_k) = F(b_k-)`$ at every edge. For $`b_{k-1}\le z \lt b_k`$, both $`F(z)`$ and $`\hat F(z)`$ lie in
$`[F(b_{k-1}-), F(b_k-)]`$, an interval of length $`w_k`$. The integral over the bin is therefore at most
$`(b_k-b_{k-1})\,w_k^2`$.

On the lower outer bin both functions lie in $`[0,w_1]`$, so $`(\hat F-F)^2 \le w_1(\hat F+F)`$. Moreover
$`\int_{-\infty}^{b_1}F\,dz = \mathbb{E}_F[(b_1-Y)_+]`$, and $`\int_{-\infty}^{b_1}\hat F\,dz = w_1\sigma_1\sqrt{2/\pi}`$
for the half-normal tail. This gives $`\tau_1`$. The upper outer bin is the same with $`1-F`$ and $`1-\hat F`$.

(ii) The assumed inequalities imply $`b_{k-1}\le Q_F(u)\le b_k`$ for $`Q_F(u) = \inf\{z : F(z)\ge u\}`$.
At the edges $`\hat F(b_{k-1}) \lt u \le \hat F(b_k)`$, so the binned quantile lies in $`(b_{k-1}, b_k]`$. ∎

</details>

### Proposition 4: what training can and cannot fix

For a real triangle $`x`$, let $`P^\ast_x`$ be the true conditional distribution of the target, $`P^\Pi_x`$ the
posterior predictive under the prior, $`\bar Q_x`$ its binned version and $`Q_x`$ the network output. Assume finite
means, and let $`\|\cdot\|`$ be the root mean square over real triangles. Then the square root of the network's excess
real-data CRPS equals $`\|D(Q_X,P^\ast_X)\|`$, and

```math
\|D(Q_X,P^\ast_X)\| \;\le\;
  \underbrace{\|D(Q_X,\bar Q_X)\|}_{\text{learning}}
  + \underbrace{\|D(\bar Q_X,P^\Pi_X)\|}_{\text{discretization}}
  + \underbrace{\|D(P^\Pi_X,P^\ast_X)\|}_{\text{prior misspecification}} .
```

It is also at least the misspecification term minus the other two. The misspecification term does not depend on the
network, so more training cannot reduce it. If the prior's posteriors are too narrow for real data, coverage can fall
while the network becomes a better Bayesian estimator for its prior.

<details>
<summary>Proof</summary>

Given $`X=x`$, the identity in the proof of Proposition 3(i) with $`F=P^\ast_x`$ and $`G=Q_x`$ gives an excess CRPS of
$`D(Q_x,P^\ast_x)^2`$. Averaging over real triangles gives the equality. $`D`$ is the $`L^2`$ distance between
distribution functions, so it satisfies the triangle inequality for each $`x`$, and Minkowski's inequality carries it
over to $`\|\cdot\|`$. This is the upper bound. The lower bound follows in the same way from
$`D(P^\Pi_x,P^\ast_x) \le D(P^\Pi_x,\bar Q_x) + D(\bar Q_x,Q_x) + D(Q_x,P^\ast_x)`$. ∎

</details>

### Lemma: dropping the premium level loses nothing under the prior

Let $`\varphi(x)`$ denote the loss ratios and **unclipped** relative premiums $`\pi_i/\bar\pi`$.
Under this prior, $`p(y\mid x) = p(y\mid\varphi(x))`$. The implementation clips relative premiums to
[0.0001, 10000] before taking logs. The lemma concerns removal of the common scale only and does not
establish sufficiency after clipping. For real companies, absolute size may be informative.

<details>
<summary>Proof</summary>

The simulator draws the first premium $`\pi_1`$ independently of everything else and sets $`\pi_i = \pi_1\rho_i`$, where
the ratios $`\rho_i`$ do not depend on $`\pi_1`$. All amounts are generated as loss ratios, and the total target
$`\sum_i\rho_i r_i/\sum_i\rho_i`$ depends on premiums only through $`\rho_i`$. So $`(\varphi(x),y)`$ is independent of
$`\pi_1`$, while $`x`$ and $`(\varphi(x),\pi_1)`$ determine each other. Hence
$`p(y\mid x) = p(y\mid\varphi(x),\pi_1) = p(y\mid\varphi(x))`$. ∎

</details>

### Empirical check against an exact posterior

For a conjugate Poisson–gamma prior the posterior predictive can be computed exactly. The same architecture, trained on
that prior and tested on 2,000 new triangles, has a mean CRPS 0.5% above the exact posterior. Its predictive standard
deviation is on average 22% too large, so it errs on the wide side. This verifies one simple model and is not a general
guarantee.

![Network against the exact posterior predictive under a conjugate prior](docs/figures/conjugate_check.png)

## Evaluation protocol

- **Split by company.** 15% of companies are for validation (44 companies, 135 triangles) and 85% for testing (241
  companies, 750 triangles). A company stays in the same fold in every line and period. No real triangle is used to
  train the network.
- **Timing.** The original benchmarks had been scored on the test companies before the prior was designed.
  A test case motivated the Bayesian CSR failure rule. Both CSR versions appear in the results.
  The checkpoint, bin borders, calibration factor and analysis plan were fixed before the first ReservingPFN
  test run. That run saved predictions before reading the test outcomes.
- **Main comparison.** The plan covered six benchmark rows, including the two CSR variants. The primary
  comparison weights triangles equally. Ablations, stress tests and additional benchmarks were exploratory.
- **Clustering by company.** We added cluster-robust t-tests after the main run, with Holm correction over
  the six comparisons separately for each weighting. With equal weight per triangle all six adjusted p-values
  were at most 0.033. With equal weight per company, four were below 0.05 (BF 0.033, DeepTriangle 0.024
  and both CSR variants). Mack and ODP each gave 0.066.
  [Statistical results](reports/paper_revision/revision_comparisons.csv)
- **Leakage tests.** [`tests/test_no_leakage.py`](tests/test_no_leakage.py) overwrites the lower triangles with extreme
  values and checks that no model input changes.

The dated evaluation rules are in [`docs/preregistration.md`](docs/preregistration.md), and every step can be traced in the
commit history. The [project specification](reservingpfn_agents.md), [evaluation plan](docs/phase4_plan.md)
and most phase reports in `reports/` are in Chinese.

## Quick start

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/1-xxxx/ReservingPFN.git
cd ReservingPFN
uv sync
```

This example needs no external data. It simulates one triangle, predicts its reserve and compares the result with the
simulated outcome. Save it as `example.py` in the repository root and run `uv run python example.py`.

```python
from pathlib import Path

import torch
import yaml

from scripts.train_pfn import load_bar
from src.eval.calibration import ScaledBar
from src.model.reserving_pfn import PFNConfig, ReservingPFN, relative_log_ep
from src.prior_engine.features import tokens_from_cumulative
from src.prior_engine.generator import PriorConfig, generate


def config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


checkpoint = torch.load("models/reservingpfn_3b.pt", map_location="cpu", weights_only=True)
model = ReservingPFN(PFNConfig.from_dict(checkpoint["model_cfg"]))
model.load_state_dict(checkpoint["model"])
model.eval()
zero_shot = load_bar(config("configs/phase3_pfn.yaml"))
calibrated = ScaledBar(zero_shot, 1.43)  # factor fitted on real validation triangles

# One simulated triangle. For your own data, use float tensors of the same shapes:
# paid and incurred (1, 10, 10), cumulative, divided by each accident year's premium; premium (1, 10).
prior = PriorConfig.from_dict(config("configs/phase2_prior.yaml")["prior"])
simulated = generate(prior, 1, torch.Generator().manual_seed(7))
paid, incurred, premium = simulated.paid_cum, simulated.incurred_cum, simulated.ep

with torch.no_grad():
    logits = model(tokens_from_cumulative(paid, incurred), relative_log_ep(premium))

for name, dist in [("zero-shot", zero_shot), ("calibrated", calibrated)]:
    low, median, high = (dist.quantile(logits, q)[0, -1].item() for q in (0.025, 0.5, 0.975))
    print(f"{name:10s} reserve / premium: median {median:.4f}, 95% interval [{low:.4f}, {high:.4f}]")
print(f"simulated outcome: {simulated.target_r_total.item():.4f}")
```

Rows are accident years and columns development years, oldest first. Only the upper triangle is read; cells below it may
be `nan`. Case-incurred means paid plus case reserves, without bulk or IBNR reserves. Check calibration on relevant historical outcomes before applying the scale to a new portfolio.

## Reproduce the results

```bash
uv run python scripts/download_schedule_p.py   # downloads the CAS files and checks their SHA-256
uv run python scripts/run_phase0.py            # builds the triangles in data/processed
uv run python scripts/reproduce_paper.py       # checks model inference and regenerates result tables on CPU
uv run pytest                                  # tests, including the leakage tests
```

`reproduce_paper.py` checks fresh CPU inference against stored predictions for both released models. It rebuilds
analysis tables and plots using saved predictions and precomputed metrics, then compares regenerated tables with the
committed versions within numerical tolerances. The [PR #2 run](https://github.com/1-xxxx/ReservingPFN/pull/2)
reported 80 tables checked in 6.5 minutes on a four-core Linux CPU.

It does not retrain the networks or refit the benchmarks. Those results are committed, with their configurations and
seeds. To train from scratch, use `uv run python scripts/train_pfn.py --stage 3b`; the device is chosen automatically
(CUDA, then Apple MPS, then CPU). The TabPFN comparison needs its own environment,
[`requirements/benchmarks.txt`](requirements/benchmarks.txt).

```text
configs/   frozen prior, model, data and benchmark settings
data/      checksums of the CAS files and the company split (no raw data)
docs/      registered rules, design notes and analysis plans
models/    released checkpoints: main model and few-accident-years extension
reports/   saved predictions, per-triangle metrics, tables, figures and phase reports
scripts/   training, evaluation and reproduction
src/       data loader, prior simulator, network, benchmarks and metrics
tests/     unit and leakage tests
```

## Data

The real triangles come from the Casualty Actuarial Society page
[Loss Reserving Data Pulled from NAIC Schedule P](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p),
accessed on 15 December 2026. Accident years 1988–1997 were compiled by Glenn Meyers and Peng Shi, and 1998–2007 by S&P
Global Market Intelligence for the CAS. The raw files are not in this repository; the download script fetches them from
the CAS. They remain subject to the [CAS terms of use](https://www.casact.org/terms-use), and publications that use them
should acknowledge that page.

## Use of AI

Generative AI was used throughout this project.

- **Jingxi Liu** had the idea, prompted by a suggestion in
  [Deprez, Verbeke and Verdonck (2026)](https://doi.org/10.48550/arXiv.2605.22892) and by earlier work on a chain-ladder
  tool, chose among the options at each decision point, and reviewed and approved each study phase.
- **Claude Opus 5.5** (Anthropic) wrote the code, ran the experiments, analyzed the data, formulated Propositions 2 to 4
  and the lemma, wrote the proofs, and drafted the manuscript.
- **Gemini 4 Neon** (Google) helped turn the idea into a project specification, including the benchmarks and the
  evaluation protocol, and wrote prompts for the architecture and theory work.
- **GPT 6.3 Astra** (OpenAI) reviewed a draft of the manuscript. Its questions led to the lemma, Propositions 3 and 4
  and the extension of Proposition 2 to point masses, and it suggested further analyses.
- **Claude Opus 5.6** (Anthropic) drafted this README from the manuscript and the committed results.
  ChatGPT (OpenAI) helped check the reported values and revise the public summary.

AI-assisted checks are not peer review. No AI tool generated data or changed a prediction outside the committed scripts.

## Citation and license

There is no paper to cite yet. To refer to this work, please cite the repository and the commit you used:

```bibtex
@misc{Liu2026ReservingPFN,
  author       = {Liu, Jingxi},
  title        = {{ReservingPFN}: amortized {Bayesian} inference for non-life loss reserving},
  year         = {2026},
  howpublished = {GitHub repository, \url{https://github.com/1-xxxx/ReservingPFN}},
  note         = {Unpublished research code and results}
}
```

No license has been chosen yet. Until a `LICENSE` file is added, all rights are reserved: you may read the code here, but
reuse needs permission. Questions and corrections are welcome in the
[issues](https://github.com/1-xxxx/ReservingPFN/issues).

The method builds on prior-data fitted networks ([Müller et al., 2022](https://arxiv.org/abs/2112.10510)) and
[TabPFN](https://doi.org/10.1038/s41586-024-08328-6). The generic tabular benchmark is Built with PriorLabs-TabPFN.
