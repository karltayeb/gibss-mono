# Transformation-model SuSiE for benchmarking

Branch `noisy-windowed` (commits 25633eb, de69d0b, b8da3d6 on top of the noisy-transformation and cf-row-spectrum work). This note says which call to make, what each default does, what it costs at a benchmark size, and what to watch for.

## The call

One function covers noisy and exact responses:

    from gibss.noisy_transformation import fit_noisy_transformation_susie

    st = fit_noisy_transformation_susie(X, yhat, se, error="logistic", L=5)
    pip = 1 - np.prod(1 - np.stack([e.alpha for e in st.single_effects]), axis=0)

- `yhat` is the observed response. `se` is its known noise sd, a scalar or one value per row.
- `se=None`, or every se 0, fits the exact response. The call then goes to `transformation.fit_transformation_susie` with a monotone spline h.
- `error` sets the latent law F in P(y <= u | x) = F(h(u) - x b):
  - `"logistic"`: proportional odds;
  - `"normal"`: probit;
  - `"gumbel_min"`: proportional hazards;
  - `"gumbel_max"`: reverse-time proportional hazards.

  A positive effect moves y up under every law.
- The defaults are the exact model under the exact mixture offset law (CAVI in Q2). The ELBO is the exact evidence bound, and the fit stops when it moves less than 1e-4 nats.

## What runs under each law

With noise, y lives on a grid of atoms one median se apart. h is a step function on that grid, and each row keeps the atoms within 7 se of its yhat. The row's likelihood is log sum_m w_m pi_m(eta), and the default sums the atom out exactly:

| error | default method | the row on the CF kernel |
|---|---|---|
| logistic | `collapsed` | signed softplus sum from the roots of the mixture's numerator |
| normal, gumbel_max, gumbel_min | `windowed` | the row's windowed curvature (`windowed_rows`) |

`method="em"` is mean-field over the atom. It runs under every law, but its Bayes factors are inflated once se is comparable to the error scale; the logistic case is in `notes/noisy transformation em vs collapsed.md`. It also needs many more sweeps (20-50, against 4-5 for the collapsed fits), so at n = 2000 it is slower as well. Use it only as a comparison.

Without noise, the exact model runs on its own routes:
- the Gumbel laws on the Poisson kernels, which are very fast;
- logistic on the softplus shift route;
- normal on its windowed rows.

## The h-step

The noisy row is not concave in h, and under the windowed route its expectation goes through a rebuilt spectrum. That made the h-step the cost: 80 s per step at n = 300 on Gumbel.

The fix uses the fact that q(b) is fixed during the h-step, so the offset law is fixed too. `gibss.offset_rule` puts each row's law on a 7-node Gauss rule, once per h-step:
- the top 16 features of each effect are explicit components;
- the diffuse rest of each effect enters through its exact moments, by Golub-Welsch;
- Stieltjes compression combines them, exact to degree 13.

L-BFGS-B then maximizes sum_ik w_ik log p(yhat_i | eta_ik), at 7 row evaluations per row. The exact objective checks each step. If a step lowers the objective by more than the windowed rows' tolerance, the old exact L-BFGS-B polishes it. That polish has not triggered in any run so far.

## Accuracy controls (windowed rows)

- **Tmax.** The window's Tmax doubles until the measured truncation error of sum_i E g_i is below `window_tol = 1e-4` nats. The check measures on 512 evenly spaced rows and scales up to n.
- **Why measure.** A Gumbel row's handovers between cells are sharp, and its spectrum reaches t of about 50. The rigorous bound is about 400x the actual error, so it would push Tmax far higher than needed.
- **The taper.** The noisy rows taper their spectrum smoothly to 0 over the top quarter of [0, Tmax]. Cut off hard, the CF kernel's frequency grid converges only as dtau^2, and its aliasing check fails.
- **Settled values.** Typical Tmax is 16 for probit and 32 for Gumbel. Logistic on the collapsed route has no window.

## Cost at a benchmark size

The setup is n = 2000, p = 200 Bernoulli features, L = 5, three causal features with effects 0.6, -0.5 and 0.4, and se ~ U(0.3, 1). The script is `notes/noisy transformation experiment/scale.py`. "Cold" is the first fit of a shape, compile included; "warm" is a second dataset of the same shape.

| error | noisy, default method (cold / warm) | sweeps | noisy, EM | exact y (cold / warm) |
|---|---|---|---|---|
| logistic | 21 s / 23 s (collapsed) | 3-4 | 31-69 s, 9-21 sweeps | 5.5 s / 5.4 s |
| gumbel_max | 37 s / 44 s (windowed) | 4-5 | 164-183 s, 40-50 sweeps | 1.1 s / 0.6 s |
| gumbel_min | 22 s / 43 s (windowed) | 4-5 | 167-233 s, 20-50 sweeps | 0.8 s / 0.7 s |
| normal | 52 s / 46 s (windowed) | 4 | not run (175 s at n = 300) | 15 s / 9 s |

The EM column comes from the run before the last two commits. EM did not converge within 50 sweeps on one Gumbel-max and one Gumbel-min dataset.

Recovery is the same across methods. On the noisy logistic data the second causal feature (effect -0.5) gets PIP 0.016 under every method, EM included, so that's the data at this se, not the fit. Everywhere else every causal feature reaches PIP 0.96-1.

The "warm" column is a second dataset, so it can still recompile when its window size M or Tmax differs. That's why some warm times are longer than the cold ones.

The cold runs pay for XLA compiles. A benchmark loop over datasets of one shape pays that once. Changing n, the window size M, or a Tmax step recompiles.

## Things to know

- **A near-null effect can show a moderate PIP.** In one exact Gumbel-min fit, effect 4 had SER log BF 0.08 but put alpha 0.24 on a null feature, whose log BF of 3.9 is typical for the top of 197 nulls. That is SuSiE's posterior, not an error. Report credible sets filtered on the effect's log BF, as susieR does, or rank by PIP.
- **The outer cuts drift.** Cuts above or below all the data go towards +-inf (the MLE), and L-BFGS-B creeps along those flat directions. The likelihood and the effects are unaffected. h there is arbitrary, so don't compare h beyond the data's range.
- **A sparse X works.** Pass a BCOO design. At n = 300, p = 30 the sparse and dense noisy fits agree: ELBOs to 2e-6, log BFs to 1e-9 (Gumbel-max), 8e-6 (logistic) and 4e-5 (probit), all within the 1e-4 ELBO stopping tolerance. No sparse benchmark-sized run yet.
- **No atom dropping yet.** Every atom within 7 se stays in the row. That's up to 64 per row (`max_window`), which bounds the cost per row.
