# Noisy transformation SuSiE: EM vs collapsed

Branch `noisy-transformation`, module `src/gibss/noisy_transformation.py`.

## The model and the two fits

We observe yhat_i = y_i + N(0, se_i^2) with se_i known. The latent y_i sits on a fixed grid of atoms, and given eta_i = x_i b it follows a step-basis transformation model, P(y_i <= u_j) = F(theta_j - eta_i). Under the logistic law, the latent level is proportional odds. Each row's likelihood is a mixture over the atoms within 7 se_i of yhat_i:

    p(yhat_i | eta_i) = sum_j w_ij pi_j(eta_i),   w_ij = N(yhat_i; u_j, se_i^2).

The two fits differ in how they treat the latent atom z_i.

- **`method="em"`** keeps a mean-field q(z_i) = r_i. Given r, each row is a weighted sum of interval rows. The existing kernels already take that sum as one row: `SoftplusSumRows` for logistic, `HazardSumRows` for Gumbel, `CensoredNormalSumRows` for normal. The h-step is the weighted tridiagonal step-basis h-step. This fit runs under all four error laws and all three offset laws.
- **`method="collapsed"`** sums z out, and works for the logistic law only. With u = e^eta, p(yhat_i | eta) is rational in u, and the poles sit at the cuts. The w_ij are log-concave in j, so the partial-fraction coefficients change sign once. That puts one real root between each pair of adjacent same-sign poles. The row is therefore

      log C + z eta + sum_r A(eta - x_r) - sum_q A(eta - theta_q),

  a signed softplus sum on the CF kernel, exact under every offset law.
  - The roots come from bisection. Their derivative in theta is implicit: a weighted average of the poles' moves.
  - The h-step is L-BFGS-B on the exact expected log-likelihood.

The tests check the following (13, about 80 s):
- The root form matches log sum_j w_ij pi_j to 1e-11, and so does its theta gradient.
- The EM rows match their weighted interval rows under all four laws.
- On two atoms, the collapsed row is the two-group marginal row.
- With known eta, the EM bound is tight; under the mixture law, EM's ELBO sits below the collapsed one.
- With se -> 0 both methods reproduce the exact ordinal fit.

## Why EM should behave like global JJ

With r fixed, the EM ELBO is the collapsed ELBO minus sum_i E_q KL(r_i || p(z_i | yhat_i, eta_i)). r is a per-row variational parameter shared by every candidate feature, which is the structure of the global JJ tilt.

EM tunes r to the current fit, effect l included. So the KL term is near zero at the alternative and positive at the null, and EM's log BF exceeds the collapsed one by the null's gap. Re-tuning r without effect l (the globaljj null fix) flips this: the BF is then short by the alternative's gap.

Given r, the row's curvature is the complete-data information, so q(b) is too narrow. EM's convergence rate is the missing-information fraction.

## Setup

- n = 1000, p = 30, L = 5, mixture offset law, 3 seeds per setting.
- Latent model: y = x b + logistic noise, with b_0 = 0.3, b_5 = -0.2, b_9 = 0.15. Feature 1 is a decoy of feature 0, with correlation 0.95. The logistic error has sd 1.8 on the h scale.
- Noise settings:
  - homoskedastic se in {0.25, 0.5, 1, 2, 3};
  - heteroskedastic se_i = s * lognormal(0, 0.8), with s in {0.5, 1.5};
  - a null scenario (b = 0) at se in {1, 2}.
- Default grid: atoms one median se apart.
- Each fit runs to 150 sweeps or until the ELBO changes by less than 1e-4.
- Comparison fits:
  - **naive**: `fit_transformation_susie` on yhat treated as exact, which uses the ranks of yhat;
  - **oracle**: the same fit on the true y.

"Matched state" below means one effect's update recomputed at EM's final state (the same h, other effects and prior variance), under the collapsed rows. This isolates the bound from where each fit happened to converge.

## Results

### Evidence and variance at EM's own state

| setting | top log BF: EM - collapsed | retuned r - collapsed | posterior sd, EM / collapsed | SER log BF, EM vs collapsed | winner - decoy log BF, EM vs collapsed |
|---|---|---|---|---|---|
| se 0.25 | +0.2 | -0.3 | 0.99 | 7.4 vs 7.2 | 1.31 vs 1.29 |
| se 0.5 | +1.0 | -1.1 | 0.96 | 9.0 vs 8.0 | 1.20 vs 1.13 |
| se 1 | +3.6 | -3.0 | 0.86 | 10.0 vs 6.5 | 1.32 vs 1.08 |
| se 2 (1 set with a hit) | +16.1 | -7.6 | 0.66 | 23.7 vs 7.7 | 3.65 vs 2.15 |
| hetero 0.5 | +1.9 | -1.9 | 0.93 | 9.8 vs 7.9 | 1.62 vs 1.45 |
| hetero 1.5 | +5.6 | -3.7 | 0.75 | 8.8 vs 3.4 | 1.75 vs 1.31 |
| strong effects, se 1 (1 set) | +6.7 | -5.3 | 0.86 | | 6.26 vs 5.39 |

All three globaljj problems show up, and each grows with se relative to the error scale.

- **The winner's evidence is inflated.** It is +3.6 nats at se = 1 and +16 at se = 2, against a collapsed BF of about 8-11.
- **The globaljj null fix does not help.** It overshoots by about as much in the other direction, so neither EM variant reaches the collapsed BF.
- **The posterior sd shrinks**, down to 0.66 of the collapsed value at se = 2.
- **The winner pulls away from its decoy** by 0.2-1.5 nats more than the collapsed rows would give.
- **The posterior means agree** within 1-2%. The bias is in the evidence and the spread, not in the location.

The total ELBO gap at EM's state stays small: 0.1-0.4 nats over the whole data set. The BF error is a difference between the gap at two states, and the gap at the null state is large even when it is small at the fitted one. So a small ELBO gap says nothing about whether EM's BFs are right.

### What each fit finds

The table shows the PIP of b_0 plus its decoy b_1, the PIP of b_5, and the posterior mean of b_0 + b_1 divided by the truth. The oracle gives 1.07 / 0.60 / 1.01 throughout. A PIP near 0.15 means every effect is switched off: that is 1 - (1 - 1/30)^5.

| setting | naive | collapsed | EM |
|---|---|---|---|
| se 0.25 | 1.07 / 0.49 / 1.00 | 1.07 / 0.48 / 0.98 | 1.08 / 0.48 / 0.99 |
| se 0.5 | 1.08 / 0.37 / 0.97 | 1.08 / 0.36 / 1.00 | 1.09 / 0.34 / 1.00 |
| se 1 | 1.08 / 0.23 / 0.88 | 1.06 / 0.26 / 1.01 | 1.11 / 0.12 / 1.02 |
| se 2 | 0.99 / 0.12 / 0.60 | 0.94 / 0.14 / 0.94 | 0.58 / 0.15 / 0.50 |
| se 3 | 0.82 / 0.13 / 0.36 | 0.82 / 0.15 / 0.90 | 0.31 / 0.16 / 0.00 |
| hetero 0.5 | 0.94 / 0.43 / 0.73 | 0.98 / 0.51 / 0.82 | 1.04 / 0.52 / 0.87 |
| hetero 1.5 | 0.64 / 0.32 / 0.34 | 0.76 / 0.46 / 0.62 | 0.83 / 0.42 / 0.65 |

**EM loses the signal at high noise.** At se = 2, EM switched every effect off (prior variance exactly 0) in 2 of 3 data sets. At se = 3 it did so in 3 of 3. The collapsed fit kept b_0 or b_1 in 2 of 3 at each level, with SER log BFs of 1-8.

The mechanism matches the twogroup EM-vs-marginal result in memory:
- At the start, r sits at the null posterior.
- The imputed labels carry less information than the marginal, so each candidate's BF is deflated, and the profiled prior variance goes to 0.
- With every effect off, r never tilts. "No effects" is a fixed point.

**EM is bimodal.** I restarted EM from the collapsed fit on four data sets:
- It kept every effect the collapsed fit had found with SER log BF above 1, and inflated it: 2.9 -> 11.1, 3.1 -> 23.9, 1.4 -> 18.8, 7.1 -> 11.0.
- It dropped the weaker ones: b_5 at se = 1, with collapsed log BF 0.16.
- On the decoy pair at se = 3, the PIPs went from 0.81 / 0.27 (collapsed) to 0.97 / 0.13 (EM).

So EM's answer depends on where it starts. An effect that gets in locks in with overstated evidence, and one that doesn't get in early stays out.

**Weak effects:** at se = 1, EM's PIP for b_5 (0.12) is half the collapsed one (0.26). Its posterior mean for b_5 is 0.

**The null scenario shows no false positives from either method.** Max null PIP was 0.38 / 0.39 for collapsed and 0.43 / 0.16 for EM at se 1 / 2, against 0.49 for the oracle. In one set at se = 1, EM's winner had its log BF inflated by 1.5 nats. Inflation needs an effect to be in already, and under the null, effects rarely get in.

**The naive fit** ranks yhat as if it were exact.
- With homoskedastic noise its PIPs track the collapsed fit's: ranking yhat loses little when every row has the same noise.
- It attenuates the effect sizes: 0.60 of the truth at se = 2 and 0.36 at se = 3, against 0.94 and 0.90 for collapsed.
- With heteroskedastic noise it also loses power: PIP 0.64 vs 0.76 for b_0 + b_1 at s = 1.5. High-se genes reach the extreme ranks, as expected.

### Convergence and time

| setting | collapsed: sweeps / s | EM: sweeps / s / converged |
|---|---|---|
| se 0.25 | 7 / 53 | 150 / 178 / 0 of 3 |
| se 0.5 | 6 / 65 | 150 / 215 / 0 of 3 |
| se 1 | 5 / 65 | 150 / 342 / 0 of 3 |
| se 2 | 9 / 58 | 97 / 207 / 3 of 3 (2 with every effect off) |
| se 3 | 5 / 55 | 51 / 106 / 2 of 3 |
| hetero 0.5 | 11 / 386 | 12 / 93 / 3 of 3 |
| hetero 1.5 | 6 / 185 | 17 / 154 / 3 of 3 |

- **EM never converged at se <= 1.** After 150 sweeps its ELBO still rose by 0.008-0.026 nats per 50 sweeps: the missing-information contraction.
- **EM "converges" at high se** only because nothing moves once every effect is off.
- **The collapsed fit converged in 5-11 sweeps throughout.**

Collapsed is slower per sweep: its h-step is L-BFGS-B over 2M signed components per row. It loses on time only when the windows are wide. With heteroskedastic se, a few large-se rows set M = 32-38 for every row, because rows are padded to one window size, so every row pays for the widest window.

## Verdict

The collapsed form wins clearly whenever se is not small next to the error scale. In these runs that means se >= 0.5 on a logistic error of sd 1.8, and that's where a noise model matters.

- Its evidence is exact, while EM's is off by 1-16 nats.
- Its posterior sd is right, while EM's is 0.66-0.96 of it.
- Its answer doesn't depend on the start. EM drops weak effects, locks strong ones in, and at se >= 2 usually finds nothing.
- It converges in under 10 sweeps where EM takes over 150.

At se = 0.25 the two fits agree. The atom posteriors are nearly one-hot, so EM's bias vanishes, but EM is still slow to converge.

EM's remaining job is the Gumbel and normal laws, where no collapsed row exists. There I'd trust it only for se well below the error scale, and I'd check its effects by re-scoring them under a collapsed row computed by quadrature.

The globaljj null fix (re-tuning r per effect) should not be added. It trades inflation for deflation of the same size.

## Caveats

- These are 3 seeds per setting at n = 1000, p = 30. The PIP tables are noisy. The matched-state comparisons are the clean evidence, because they don't depend on where each fit converged.
- The collapsed fit sometimes stops early. At se <= 0.5, in 3 of 6 data sets, the collapsed ELBO evaluated at EM's 150-sweep state was 0.16-0.42 nats above the collapsed fit's own stopping point. That is SuSiE's slow effect drift under the 1e-4-per-sweep stop, or profiled effects stuck at a prior variance of 0. It affects the collapsed PIPs at low noise slightly, but not the matched-state numbers.
- The collapsed h-step's cost grows with the window size M. Heteroskedastic se needs per-row windows rather than one padded M, or a cap on the widest rows.
- The default grid places atoms one median se apart. With heteroskedastic se, the small-se rows are then resolved more coarsely than their noise allows.

## Follow-ups

1. Make collapsed the default for the logistic law.
2. Use ragged windows (bucketed by size) so a few large-se rows don't pad every row's components.
3. A quadrature collapsed SER for the Gumbel and normal laws, at least as a check on EM.
4. Try a softer stop for the collapsed fit, or a warm restart of switched-off effects, to address the early stops at low noise.
