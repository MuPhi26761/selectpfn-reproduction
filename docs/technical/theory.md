# Numerical checks of the mathematical arguments

These calculations accompany Sections 3 and 4 and Appendix B. They are separate examples chosen to make individual claims verifiable by enumeration or one-dimensional integration. The paper's six figures and twenty tables never use these examples. An example can detect a mistake in an implementation or illustrate why an assumption matters. It cannot establish a theorem in general.

Recreate the [numerical evidence](../../output/verification/theory.json) with `python scripts/theory_checks.py`. Per-checkpoint diagnostics are in [output/verification/paper](../../output/verification/paper).

## 1. Conditional prediction and binary log loss

The finite model has three independent fair signs as covariates, two observations and one query. Each variable is active independently with probability 0.3. The signal is the product of active coordinates multiplied by a latent sign that is positive with probability 0.7. The empty product is one. Independent additive noise takes values −1, 0 and 1 with probabilities 0.2, 0.6 and 0.2. This discrete analogue permits summation over the full data distribution.

There are 16 latent states and 1,536 positive-probability datasets. Conditioning on the full design and the mask, then integrating the latent sign, gives a distribution over query responses. Repeating the calculation with every excluded column removed agrees to within 5.6 × 10⁻¹⁷ over 69,632 conditional predictions. Mixing these predictions with the posterior mask weights agrees with direct joint marginalization to within 1.7 × 10⁻¹⁶.

The distinction between two mixtures matters here. Posterior mask weights preserve dependence among inclusion indicators. SelectPFN's Algorithm 2 obtains masks by drawing independent Bernoulli variables at the estimated marginal inclusion probabilities. Matching every marginal alone would still leave those mixtures different whenever the indicators are dependent.

For the binary log loss, let π be the exact marginal posterior. To create an imperfect forecast, use the logistic transform of 2.5(π − 0.4) plus offsets (0.30, −0.25, 0.40) for the three coordinates. Direct averaging over latent states gives loss 0.635653. The mean entropy of π is 0.535961 and the expected Bernoulli KL divergence is 0.099692. The residual of the identity is 2.5 × 10⁻¹⁵.

This identity concerns the **selection term** for a fixed task law. A reduction in the *sum* of selection and prediction losses alone does not establish a smaller selection gap. Training logs retain both losses. Comparisons across curriculum phases also need a fixed test distribution. The 48-case progress panel uses the same identities at each update.

## 2. How posterior errors affect the selected model

Under per-variable Hamming loss the conditional risks of including and excluding a variable are 1 − π and π. The median probability rule includes exactly when π exceeds 0.5. Thus a mistake relative to this rule costs |2π − 1|. With the forecast above, direct enumeration gives the following values.

| Quantity | Value |
|---|---:|
| Bayes risk | 0.270624 |
| Risk at the imperfect forecast | 0.402875 |
| Excess risk | 0.132251 |
| Twice the error restricted to the margin event | 0.175440 |
| Twice the mean absolute error | 0.366967 |
| Square root of twice the expected KL divergence | 0.446525 |

The regret calculated by summing disagreement costs agrees with the direct risk difference to within 2.8 × 10⁻¹⁷. The margin event includes every disagreement. The gap between the first and last bounds illustrates why disagreement alone does not determine the cost of the mistakes.

The empirical counterpart for the Gaussian-process experiment is in `selectpfn/statistics.py`. Table 7 averages each task's mean absolute error across tasks. Proposition 2's additional pooled diagnostics give each variable the same weight. Unequal task widths make these two summaries different.

## 3. Permutation, masking and knockoff signs

The proof in Appendix B.4 requires a pointwise identity even when a score depends arbitrarily on the order of its inputs. To test it, the script deliberately uses an order-dependent score that includes a cumulative sum and neighboring column values. With three pairs, every one of the 720 orderings and eight swap sets can be enumerated. Composing the input order with the same swaps gives the identical input tensor and exactly the required signs in **5,760 of 5,760** cases.

A second example fixes ten nonzero null magnitudes, two zero nulls and twelve nonnull statistics. It averages over all 1,024 fair sign vectors, including ties. The resulting conditional FDR is 0.06253 at level 0.10 and 0.15926 at level 0.20. The example assumes fair null signs. The evidence for the manuscript's Gaussian and estimated knockoffs comes separately from Table 10.

The script `scripts/held_invariance.py` examines saved model parameters. It changes excluded inputs, appends excluded columns, changes padding values, permutes rows and columns, and differentiates a nonconstant functional of the predictive logits. At update 1,889 of the paper-scale main model, all 7,020 excluded cells had zero gradients at both FP32 and bfloat16 in the local CPU test. Changing excluded values or appending masked columns preserved the predictive logits bit for bit. Permuting included columns changed selection probabilities by at most 2.98 × 10⁻⁷ in FP32 and 0.00279 in bfloat16. Floating-point equivariance is therefore weaker than the compensating permutation identity.

## 4. A detection threshold that can be solved directly

Take a fair sign X and a unit-variance Gaussian response with mean X. The prior has two functions, zero and cX, with mass ω on cX. Let L = log(1/ω). For 0 < c < 2 the reduction in squared error over the null is λ = 1 − (1 − c)². With n observations the log likelihood ratio is exactly Gaussian with mean nλ/2 and variance nc². A posterior probability greater than one half requires the log likelihood ratio to exceed log((1 − ω)/ω).

The continuous 50% point is therefore 2 log((1 − ω)/ω) / λ. The first integer sample size is its ceiling. The script checks the detection probability at both neighboring integers for six log masses at each of c = 1, 0.5 and 1.75. The limiting slope is 2/λ. This finite prior illustrates the constant in the detection result. For the actual 304-structure example see [the independent reconstruction of Figure 6](../../output/report/figures/figure-6.svg) and the [published-figure refit](../../reference/figure6_refit.json). Its finite grid does not establish an asymptotic limit.

## 5. Average loss and a fixed truth

Use the same fair sign X and let the conditional mean be θX. A spike-and-slab prior puts half its mass at zero and half on a standard normal coefficient. The statistic T = mean(XY) has distribution N(θ, 1/n). After integrating over θ, the marginal variance of T is 1/n under the spike and 1 + 1/n under the slab. The posterior log odds of inclusion are

$$
\frac12\left(\frac{n^2 T^2}{1+n}-\log(1+n)\right).
$$

For a fixed truth θ = 1, change the exact inclusion probability to 0.1 only when |T − 1| ≤ √(log(n)/n). This constructed error affects a shrinking fraction of the prior distribution and almost every dataset from the fixed truth. The script integrates the Bernoulli KL divergence on this interval by numerical quadrature.

| n | Prior disagreement probability | Disagreement at θ = 1 | Average KL divergence |
|---:|---:|---:|---:|
| 25 | 0.087040 | 0.927206 | 0.197921 |
| 102,400 | 0.002568 | 0.999318 | 0.005914 |

The construction is intentionally adverse. It illustrates the gap between a prior-averaged guarantee and a guarantee at a single truth. It says nothing about whether a particular fitted network has this behavior.

## Small supports and the threshold in Table 10

For any positive candidate threshold $t$, write $R(t)$ for the number of statistics at least $t$ and $N(t)$ for the number at most $-t$. At level $0.1$, knockoff+ requires

$$
   \frac{1+N(t)}{\max(1,R(t))}\le 0.1
   \quad\Longrightarrow\quad R(t)\ge 10(1+N(t)).
$$

With at most eight active variables, a nonempty selected set must contain at least two false discoveries. The realized false discovery proportion on that event is at least $1-8/10=0.2$. This gives the empirical bounds

$$
   \overline{\mathrm{power}}\le \widehat{\Pr}(R>0)\le 5\,\overline{\mathrm{FDP}}.
$$

These inequalities hold sample by sample after averaging over a small-support group. They do not use exchangeability. The caption of Table 10 is too strong if interpreted literally. The threshold is attainable when enough inactive predictors receive positive scores.

In the reconstructed record `knockoff/A/300/100/0.5/1/161/exact` the Lasso coefficient difference gives $t=0.044881813274129025$, $N(t)=0$ and $R(t)=10$. There are five active variables. Three are selected, along with seven inactive variables. The ratio used to choose the threshold is $1/10$, realized power is $3/5$, and the realized FDP is $7/10$. The FDR guarantee constrains the expectation across datasets. An individual high FDP is consistent with that guarantee.

`scripts/knockoff_audit.py` reconstructs the decisions at both levels by removing tied absolute scores in order, compares them with the saved false discovery proportions and power, and records the [case examples](../../output/verification/knockoff_examples.json) and [frequency breakdown](../../output/verification/knockoff_counts.csv). The examples use the first lexicographic case among the smallest nonempty discovery sets in each block. This rule affects presentation only.

## Design C and the meaning of marginal association

Sections 5.1 and 5.4 discuss the two variables in the sine interaction. The statement about zero covariance in Appendix B.5 needs the independent design or an equivalent separation from the sixth variable. Lack of covariance is weaker than statistical independence. This distinction affects the interpretation of feature screening.

Let `Z₁,…,Z₆` denote the six active coordinates in the order used in the response. Their column indices in the observed matrix are `i₁,…,i₆`. Write

$$ Y = Z_1 Z_2 + \sin(Z_3 Z_4) + {\bf1}\{Z_5>0\}Z_6 + \epsilon. $$

The centered Gaussian input vector has global sign symmetry. The products `Zⱼ Z₁ Z₂` and `Zⱼ sin(Z₃ Z₄)` therefore have zero expectation. The product `Zⱼ Z₆` is even, and its expectations restricted to the two signs of `Z₅` are equal. The error has mean zero conditional on the design even when its scale is determined from the entire task. For either `j=3` or `j=4` in an AR(1) design,

$$ \operatorname{Cov}(Z_j,Y)=\tfrac12\rho^{|i_j-i_6|}. $$

For two distinct uniformly random positions, the probability of distance `d` is `2(p−d)/(p(p−1))`. The average covariance is the sum of `(p−d)ρᵈ/(p(p−1))` over positive distances. For `p=20` and `ρ=0.8` this is about 0.159. The covariance comes from proximity to the sixth active predictor. It is zero at `ρ=0`.

Even at `ρ=0`, conditional on `Z₃=z` the sine term has variance `(1−exp(−2z²))/2`. With an independent fixed noise variance, the conditional variance of Y is that expression plus `1.5+σ²`. In particular, if `f` is the noiseless signal, the Gaussian integral gives

$$ E[(Z_3^2-1)f^2]=\tfrac12(1/\sqrt5-1/(5\sqrt5))=2/(5\sqrt5). $$

The fourth predictor gives the same answer. The centered threshold indicator has moment `E[({\bf1}\{Z₅>0\}−1/2) f²]=1/4`. In the reconstruction, `σ²` is the training-sample variance of `f` with divisor `n`, divided by SNR. When replacing `f²` with `Y²`, both moments acquire the factor `1+(n−1)/(n² SNR)`. To see this, expand the sample variance into a raw second moment minus the squared sample mean. Only the squared contribution from the current row survives multiplication by the centered instrument and expectation. All other terms have a zero-mean independent factor.

`scripts/design_c_marginals.py` checks these expressions on the union of the low-dimensional, main, support and controlled sweep grids. It counts every distinct simulation key once. The sample covariance centers Y within the training sample and uses divisor `n−1`. For second moments it subtracts a known constant from the squared signal or response to reduce variance, and averages the two sine coordinates within each dataset. Standard errors are computed across datasets. The observed selection frequencies for immediate neighbours of the sixth coordinate and all other placements are reported only for complete grids. They average settings with both groups represented, keeping sample size, dimension, correlation and SNR fixed within each comparison. This is a descriptive check. No score or label is adjusted for proximity.
