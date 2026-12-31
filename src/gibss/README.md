# gibss

> **NOTE (stale):** parts of this README predate the response-model rework and
> are being updated. The current entry points are:
> - `gibss.methods.fit_glm_susie(X, y, method=...)` -- one front door for logistic
>   / Poisson / linear GLM SuSiE and the named variants (localjj, globaljj, irls,
>   score, ...); see `gibss.methods.PRESETS`. Binomial(n_i, p_i) responses: pass the
>   success counts as `y` and the trial counts as `trials=` (every method applies).
>   Negative binomial counts: `family="negative_binomial"` with a plug-in dispersion
>   (estimated once under the null model, or `dispersion=` a number / per-row array);
>   it is the logistic cumulant at `eta - log r`, so every logistic method applies.
>   Two more routes to the same model by data augmentation, each with the latent factor
>   tuned per row and per candidate feature (local, like localjj): `method="poisson_gamma"`
>   (Poisson base problem with a Gamma exposure; `response.PoissonGamma` on the `vi` kernel)
>   and `method="polya_gamma"` (Gaussian base problem; the Polya-Gamma factor's parameter is
>   the JJ tilt, so this is localjj on the NB base). `elbo.compute_elbo_poisson_gamma` and
>   `elbo.compute_elbo_jj` are their collapsed bounds; `compute_elbo` is the exact ELBO.
>   Stochastic CAVI in Q2: `method="sampled_cavi"` (`offset_integration="sampled"`,
>   `offset_samples=S`, `seed=`) draws the other effects' configurations from their
>   posteriors and fits each feature's Gaussian q by the Salimans-Knowles regression on
>   Gauss-Hermite nodes, with the plug-in point as control variate (`gibss.sampled_offset`).
>   One kernel for every family: exactly linear SuSiE on `family="gaussian"`, an unbiased
>   stochastic version of the exact Q2 CAVI update on a GLM, about (1 + S) times the
>   plug-in kernel's cost. It redraws every sweep, so `max_iter` is its budget.
>   `method="sampled_cavi_rb"` is the Rao-Blackwellized variant: only the configuration
>   is drawn, the Gaussian part is integrated through the family's Gaussian-offset
>   smoother, and the control variate is gIBSS-GO instead of gIBSS, so the draws go to
>   the offset law's non-Gaussian part alone (one GO pass per draw).
>   Fixed covariates: `covariates=Z` (dense (n, k)) adjusts for Z with one Gaussian
>   nuisance factor over (intercept, gamma) -- shared-intercept mode, plug-in and
>   exact Q2 CAVI, dense and sparse X; also on `cox_poisson.fit_cox_susie`.
> - `gibss.glm` -- the generic response-model engine (`GLMFamilyState(response=...,
>   kernel=..., intercept=...)`) any `gibss.response.ResponseModel` runs through.
> - `gibss.twogroup.fit(X, bhat, se, f0=, f1=, ...)` -- two-group enrichment SuSiE
>   (marginalized, no wrapper/EM-label; the old `twogroup.default_schedule(base)` +
>   inner-state wrapper API shown in the Two-group section below is REMOVED).
> - `gibss.legacy.localjj / globaljj / irls / logistic_localtaylor` -- the old
>   logistic-specific families, retained only as reference / parity oracles. Prefer
>   the generic stack above for new code.

`gibss` is a generic iterative engine for multi-effect sparse regression. Each family module provides a data-preparation function, a state initializer, and a default schedule. Shared engine logic lives in `gibss.engine.fit_ibss`.

## Core pattern

Most `gibss` families use same three-step flow:

```python
from gibss import linear
from gibss.engine import fit_ibss

data = linear.prep_data(X, y)
state = linear.initialize_state(data, L=2)
state = fit_ibss(
    data,
    init_state=state,
    schedule=linear.default_schedule(),
    max_iter=20,
)
```

Meaning:
- `prep_data(...)` normalizes inputs and may precompute cached quantities.
- `initialize_state(...)` creates an empty `L`-effect state for that family.
- `fit_ibss(...)` runs generic engine with chosen schedule.

## Minimal examples

### Linear

Use [`linear.py`](./linear.py) for Gaussian outcomes.

```python
import numpy as np

from gibss import linear
from gibss.engine import fit_ibss

X = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
])
y = np.array([1.5, -0.2, 0.7])

data = linear.prep_data(X, y)
state = linear.initialize_state(
    data,
    L=2,
    family_state_kwargs={
        "estimate_prior_variance": False,
        "estimate_residual_variance": False,
    },
)
state = fit_ibss(
    data,
    init_state=state,
    schedule=linear.default_schedule(),
    max_iter=10,
)
```

`y` should be a one-dimensional response vector of length `n`.

### Logistic

Use [`localjj.py`](./legacy/localjj.py) as simplest logistic starting point.

```python
import numpy as np

from gibss.legacy import localjj
from gibss.engine import fit_ibss

X = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [-1.0, 0.5],
])
y = np.array([1.0, 0.0, 1.0, 0.0])

data = localjj.prep_data(X, y)
state = localjj.initialize_state(
    data,
    L=2,
    family_state_kwargs={
        "estimate_prior_variance": False,
    },
)
state = fit_ibss(
    data,
    init_state=state,
    schedule=localjj.default_schedule(),
    max_iter=10,
)
```

`y` should be a one-dimensional binary response vector of length `n`.

Other logistic families use same engine pattern:
- [`globaljj.py`](./legacy/globaljj.py) uses a global JJ bound.
- [`logistic_localtaylor.py`](./legacy/logistic_localtaylor.py) uses quadrature-based updates.

### Cox

Use [`cox.py`](./cox.py) for survival outcomes.

```python
import numpy as np

from gibss import cox
from gibss.engine import fit_ibss

X = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [-1.0, 0.5],
])
event_time = np.array([1.0, 2.0, 3.0, 4.0])
event_type = np.array([1.0, 0.0, 1.0, 1.0])

data = cox.prep_data(X, event_time=event_time, event_type=event_type)
state = cox.initialize_state(
    data,
    L=2,
    family_state_kwargs={
        "estimate_prior_variance": True,
        "skl_tolerance": 1e-5,
    },
)
state = fit_ibss(
    data,
    init_state=state,
    schedule=cox.default_schedule(),
    max_iter=10,
)
```

Main Cox response inputs are:
- `event_time`: one-dimensional array of observed times
- `event_type`: one-dimensional array of event indicators

`cox.prep_data(X, y=...)` also accepts a two-column response with columns `[event_time, event_type]`.

### Two-group

Use [`twogroup.py`](./twogroup.py) for two-group enrichment on summary statistics
`(bhat, se)`. It is a first-class family (the discrete membership `z` is
marginalized analytically), not a wrapper around a base model -- `twogroup.fit`
is the one-call entry point.

```python
import numpy as np

from gibss import twogroup
from gibss.distributions import Normal, PointMass

X = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
])
bhat = np.array([2.1, 0.1, 1.3])
se = np.array([1.0, 1.0, 1.0])

state = twogroup.fit(
    X, bhat, se,
    f0=PointMass(),                        # null component (fixed)
    f1=Normal(scale=1.0, estimate_scale=True),  # alternative (empirical Bayes)
    L=2,
    nullweight=1.0,                        # >1 = ashr-style conservative pi0
    max_iter=50,
)
# state.single_effects[l].alpha -> PIPs; twogroup.compute_Ez(state) -> P(enriched)
```

Main two-group response inputs are:
- `bhat`: one-dimensional array of summary effect estimates
- `se`: one-dimensional array of standard errors

`twogroup.prep_data(X, y=...)` also accepts a two-column response with columns `[bhat, se]` if you need the lower-level `prep_data` / `initialize_state` / `fit_ibss` flow.

### Proportional odds

Use [`proportional_odds.py`](./proportional_odds.py) for an ordinal response, or a
ranking cut into bins: `logit P(T_i <= bin k) = theta_{k+1} + eta_i` with free ordered
thresholds (cumulative-logit regression, as in `ordinal::clm`). It is the transformation
model below with the logistic law on the step basis: the thresholds are h at the cuts, a
plug-in re-maximized once per sweep, and they absorb the intercept. At `n_bins=2` it is
the logistic fit on `1(bin 0)`.

```python
from gibss import proportional_odds as PO

state = PO.fit_proportional_odds_susie(X, scores, n_bins=50, L=5)
# state.single_effects[l].alpha -> PIPs; a positive effect moves rows toward LOW scores
# state.family_state.thresholds -> theta (K-1,)
```

`y` with `n_bins=None` treats every distinct value as its own bin (ordinal labels). Tied
values always share a bin, and the threshold step costs O(n + K) per Newton step, so
every distinct value can be its own bin. `offset_law=` picks "gaussian" (default), "point"
or "mixture", as for the other spectral fits.

### Transformation models

Use [`transformation.py`](./transformation.py) for a continuous, survival or ordinal
response with any mix of exact and censored rows: `P(Y <= y | x) = F(h(y) - x b)`, with
`h` a monotone spline and `F` logistic (proportional odds), Gumbel-min (proportional
hazards), Gumbel-max (reverse-time proportional hazards) or normal (censored normal:
Tobit, interval regression, cumulative probit). Each row is `Y_i in (lower_i,
upper_i]`: `lower == upper` is exact, `-inf` / `+inf` mark left / right censoring. `h` is
a plug-in, re-maximized once per sweep, and absorbs the intercept.

```python
from gibss import transformation as TM

# survival times t with event indicator d: right-censored where d == 0
state = TM.fit_transformation_susie(X, t, np.where(d == 1, t, np.inf),
                                    error="proportional_hazards", L=5)
# a positive effect moves Y up under every law; for PH the log hazard ratio is -b
h = TM.predict_h(state, t_grid)
```

`h(y) = s(g(y))`: the rank map g into [0, 1] (the fit depends on y through its ranks
only), then a monotone B-spline of `degree=` (6) with `n_interior=` quantile knots (0
is Bernstein) and an optional `penalty=`. `basis="step"` instead leaves h free at every
distinct finite endpoint (censored rows only), the saturated h of grouped data; on
ordinal levels it is cumulative-link regression, proportional odds under the logistic
law:

```python
from gibss.monotone_spline import CensoredResponse

r = CensoredResponse.from_ordinal(levels)  # level k -> (k, k + 1]
state = TM.fit_transformation_susie(X, r.lower, r.upper, error="logistic", basis="step")
```

The Gumbel laws run on the Poisson kernels when no row needs the cloglog cumulant (exact
plus right-censored rows for PH), else on the Mellin kernel, whose Fourier sums then run
over the rows that need it only. The normal law runs on the Gaussian-VI kernel, the
other effects as one Gaussian (GH over it). `offset_law=` is "mixture" (default),
"gaussian" (the normal law's default; it has no mixture law) or "point". A mixture fit
stops on its exact ELBO; gaussian and point fits stop when the effects and h stop moving,
and never build the mixture law (5-18x faster per sweep on binary X at n = 20000).
`covariates=Z` adds fixed covariates (no constant column) as a Gaussian factor under a
diffuse prior; `covariate_blocks=` takes `CovariateBlock`s with their own priors.

### Noisy transformation models

Use [`noisy_transformation.py`](./noisy_transformation.py) when the response is measured
with known noise, `yhat_i = y_i + N(0, se_i^2)`, and the latent `y` follows a
transformation model. `y` sits on a fixed grid of atoms (one median `se` apart by
default) with `h` a step function on it, so the latent level is ordinal regression and
the likelihood of `yhat_i` is a mixture over the atoms near it.

```python
from gibss import noisy_transformation as NT

state = NT.fit_noisy_transformation_susie(X, yhat, se, error="logistic")  # collapsed
```

`method="em"` keeps a mean-field q over each row's atom: it runs under every `error` and
offset law, on the same kernels as `fit_transformation_susie`. `method="collapsed"` (the
logistic law's default) sums the atom out: the mixture's numerator has real roots, so each
row is a signed sum of softplus terms on the CF kernel, exact under the mixture law. EM
inflates the evidence of the effects it keeps, narrows their posteriors and drops weak
ones once se is not small next to the error scale; see `notes/noisy transformation em vs
collapsed.md`.

Any weights can stand in for the Gaussian noise. `fit_latent_ordinal_susie(X, logw)` takes
`logw` (n, M), the log density of each row's data under each of M ordered groups, and sums
the group out (the rows are in [`latent_rows.py`](./latent_rows.py)):

```python
from gibss import fit_latent_ordinal_susie
from gibss.covariate_blocks import CovariateBlock

logw = np.stack([log_f0, log_f1, log_f2], axis=1)  # any densities, null in the middle say
state = fit_latent_ordinal_susie(X, logw)          # cuts estimated
state = fit_latent_ordinal_susie(                  # the two-group model at fixed f0, f1
    X, logw[:, :2], theta=[0.0], estimate_h=False,
    covariate_blocks=[CovariateBlock(np.ones((n, 1)), "intercept", prior_variance=9.0)])
```

The logistic root form needs each row's weights unimodal across the groups (always true for
two groups); other rows go to `method="windowed"`. To re-estimate the densities during the
fit, add a step to `default_schedule()` that returns `with_logw(data, state, new_logw)`.

## Family-state customization

Use `family_state_kwargs` to override family-specific initialization defaults such as:
- intercept flags
- prior-variance estimation flags
- residual-variance estimation flags
- convergence tolerances

Examples:

```python
linear.initialize_state(
    data,
    L=2,
    family_state_kwargs={"estimate_residual_variance": False},
)
```

```python
cox.initialize_state(
    data,
    L=2,
    family_state_kwargs={"skl_tolerance": 1e-6},
)
```

Some fields are initializer-owned and should not be treated as user-controlled:
- `legacy.globaljj.initialize_state(...)` derives `xi` and `X_sq`
- `legacy.logistic_localtaylor.initialize_state(...)` derives `quadrature_order` and `sparse_context`

## Concepts and mental model

- `prep_data`: normalize family-specific inputs and precompute cached quantities.
- `initialize_state`: create an empty multi-effect state with `L` single effects.
- `fit_ibss`: run the generic engine with a schedule.
- `single_effects`: current single-effect regression approximations.
- `total_message`: aggregate contribution of all current effects.
- `family_state`: shared family-specific mutable state such as intercepts, variational parameters, or convergence history.
- `Schedule`: ordered hook lists that control update order and bookkeeping.

Compact mental model:
- engine is generic
- family module defines model-specific math
- schedule defines update order and bookkeeping
- state holds current fit

## Schedules

Schedules control:
- which update steps run
- the order they run in
- whether they run before fit, before a sweep, during effect updates, or after a sweep

The schedule slots in [`engine.py`](./engine.py) are:
- `before_fit`
- `before_sweep`
- `before_effect_update`
- `effect_update`
- `after_effect_update`
- `after_sweep`
- `after_fit`

Sweep-level hooks take `(data, state)`. Effect-level hooks take `(data, l, state)`.

### Use a default schedule

Start from family defaults unless you have a specific reason not to.

```python
from gibss import linear

schedule = linear.default_schedule()
```

### Modify an existing schedule

Schedules are plain dataclasses. You can extend them with helpers like `add_step(...)`.

```python
from gibss.legacy import localjj
from gibss.engine import add_step, identity_step

schedule = add_step(
    localjj.default_schedule(),
    before_sweep=(identity_step, 0),
)
```

Convergence is not a `before/after_sweep` step -- it needs the previous sweep's state,
which the engine holds as a loop local (never stored on the returned state) and passes to
the `Schedule.check_convergence` callable `(data, prev_state, state) -> state`. Set it to
one of `check_alpha_skl_convergence_step` / `check_skl_convergence_step`, or `None` to run
to `max_iter`.

You can also remove a step if you understand the consequence:

```python
from gibss import linear
from gibss.engine import delete_step

schedule = delete_step(linear.default_schedule(), effect_update=2)
```

In this example, `effect_update=2` removes `update_prior_variance_index_step` from the linear default schedule.

### Write a schedule from scratch

At minimum, most multi-effect schedules need to:
- subtract the current effect contribution
- update that effect
- add the updated effect contribution back

```python
from gibss.engine import Schedule, add_message_index_step, subtract_message_index_step
from gibss.linear import update_effect_index_step

schedule = Schedule(
    effect_update=(
        subtract_message_index_step,
        update_effect_index_step,
        add_message_index_step,
    )
)
```

Families often need more than this minimal cycle:
- intercept updates
- prior-variance or residual-variance updates
- convergence checks
- post-fit conversion to NumPy-backed state

The default schedules in each family module show those extra pieces.

### Safety notes

- Order matters.
- Removing subtract/add steps changes message semantics.
- Some families assume a specific message type from the initializer.
- Family default schedules encode important invariants and should be the starting point for most work.

## Practical guidance

- Use `methods.fit_glm_susie(X, y, method=...)` as the front door for logistic /
  Poisson / linear GLM SuSiE and the named variants.
- Use `linear` for Gaussian outcomes (or `method="linear"`).
- Use `cox` for survival outcomes; `cox_poisson` for the offset-integrable
  Poisson-Breslow reduction.
- Use `twogroup.fit` for two-group enrichment on `(bhat, se)`.
- Use `proportional_odds.fit_proportional_odds_susie` for ordinal responses or binned
  rankings.
- Use `transformation.fit_transformation_susie` for exact or censored responses under a
  proportional odds, proportional hazards, reverse proportional hazards or censored
  normal model.
- Use `noisy_transformation.fit_noisy_transformation_susie` when the response carries
  known measurement noise (`yhat`, `se`).
- Reach for `gibss.legacy.{localjj,globaljj,irls,logistic_localtaylor}` only for
  reference / parity against the generic engine, not for new work.

## Common pitfalls

- Passing the wrong response shape to `prep_data(...)`.
- Modifying a schedule without understanding the update order.
- Trying to override initializer-owned family-state fields.
