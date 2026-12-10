"""Proportional-odds (cumulative-logit) SuSiE on the spectral CF kernel.

Model: an ordinal response T_i in bins 0 < 1 < ... < K-1 (ordinal labels, or a ranking cut
into quantile bins), with

    logit P(T_i <= bin k) = theta_{k+1} + eta_i,    eta = X (sum_l b_l gamma_l),

theta_1 < ... < theta_{K-1} free (the semiparametric model of R's `ordinal::clm` and
`rms::orm`), and theta_0 = -inf, theta_K = +inf. A positive effect moves a row toward the
LOW bins. Each threshold alone is a logistic regression, `logit P(T <= bin k) = theta_{k+1}
+ eta`, so the model is that logistic regression at every cut with one shared log odds
ratio; at K = 2 it is the logistic model with intercept theta_1.

The row is two shifted logistic cumulants (`response.ProportionalOdds`):

    log P(bin k) = has_hi (eta + hi) + has_hi has_lo log(1 - e^{lo - hi})
                   - has_hi A(eta + hi) - has_lo A(eta + lo),

hi = theta_{k+1}, lo = theta_k, so the spectral kernel (`cf_spectral`) integrates it row
for row, as it does the two-group marginal, and every row is concave in eta. The family
coupling, the thresholds, rides in engine-refreshed per-row state (`rows`, the kernel's
observation leaf), the pattern of `twogroup`'s llr.

Approximations, named:

  1. b per feature: Gaussian VI by the spectral kernel (`CharFnSpectral`), q(b) = N(m, s^2)
     per feature; the evidence is a lower bound.
  2. Across effects: the smoother's `offset_law` (default "gaussian", gIBSS-GO; "point" is
     gIBSS, "mixture" CAVI in Q2), in the effects and the threshold step alike.
  3. Thresholds: a plug-in (no q(theta)), the coordinate maximum of the expected
     log-likelihood under the fit's offset law, once per sweep after the effects
     (`update_thresholds_step`), by L-BFGS on (theta_1, log gaps), which keeps them ordered.
     The analogue of the profiled Breslow baseline in `cox`.
  4. No intercept: the thresholds absorb it (the shared intercept is fixed at 0).
  5. Convergence: the exact ELBO (`compute_elbo`, every effect under its exact mixture law)
     moving less than `elbo_tolerance` nats over a sweep.
  6. Init: the thresholds at the no-covariate MLE, theta_k = logit(fraction of rows below
     bin k).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import glm
from . import twogroup as TG
from .cf_spectral import CharFnSpectral
from .engine import (
    GIBSSState,
    Message,
    Schedule,
    add_message_index_step,
    apply_warm_start,
    fit_ibss,
    fit_ibss_greedy,
    replace_effect_in_gibss_state,
    subtract_message_index_step,
    to_numpy_state_step,
)
from .linear import LinearData, _empty_effect, update_prior_variance_index_step
from .response import ProportionalOdds, Smoothed

__all__ = [
    "ProportionalOddsData",
    "ProportionalOddsFamilyState",
    "compute_elbo",
    "default_response",
    "default_schedule",
    "expected_loglik",
    "fit_proportional_odds_susie",
    "initialize_state",
    "ordinal_bins",
    "prep_data",
    "row_aux",
    "thresholds_from_params",
    "update_covariate_blocks_step",
    "update_effect_index_step",
    "update_thresholds_step",
]


@dataclass(frozen=True)
class ProportionalOddsData(LinearData):
    # X, obs_variance, column_center and `op` come from LinearData; `y` is a placeholder
    # the family never reads back (the kernel's observation leaf is `family_state.rows`).
    bins: Any = None  # (n,) int in 0..K-1
    n_bins: int = 0  # K


def ordinal_bins(y, n_bins=None):
    """`(bins, K)`: the ordinal codes 0..K-1 of `y`, ascending. With `n_bins=None` every
    distinct value of `y` is its own bin (ordinal labels). With `n_bins`, `y` is cut into at
    most `n_bins` bins of about equal size by rank; tied values always share a bin (each
    row is binned at its tie group's lowest rank), so a bin can be larger than n / n_bins
    and fewer than `n_bins` bins can come out."""
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D; got shape {y.shape}.")
    _, codes = np.unique(y, return_inverse=True)
    if n_bins is not None:
        n_bins = int(n_bins)
        if n_bins < 2:
            raise ValueError(f"n_bins must be at least 2; got {n_bins}.")
        counts = np.bincount(codes)
        min_rank = np.concatenate([[0], np.cumsum(counts)[:-1]])[codes]  # 0-based
        cut = (min_rank * n_bins) // y.shape[0]
        _, codes = np.unique(cut, return_inverse=True)
    K = int(codes.max()) + 1
    if K < 2:
        raise ValueError("the proportional-odds model needs at least 2 distinct bins.")
    return codes.astype(np.int32), K


def prep_data(X, y, *, n_bins=None, center=None) -> ProportionalOddsData:
    """Package (X, ordinal y) for the engine: `y` coded into bins by `ordinal_bins`, the
    design handled exactly as in `glm.prep_data`."""
    bins, K = ordinal_bins(y, n_bins)
    ld = glm.prep_data(X, jnp.zeros(bins.shape[0]), center=center)
    return ProportionalOddsData(
        X=ld.X, y=ld.y, obs_variance=ld.obs_variance, column_center=ld.column_center,
        bins=jnp.asarray(bins), n_bins=K,
    )


def thresholds_from_params(u):
    """`theta` (K-1,) from the unconstrained `u`: theta_1 = u_0, each next threshold the
    last plus `exp(u_j)`, so any `u` gives an increasing theta."""
    u = jnp.asarray(u)
    return u[0] + jnp.concatenate([jnp.zeros(1), jnp.cumsum(jnp.exp(u[1:]))])


def _params_from_thresholds(theta):
    theta = np.asarray(theta, dtype=float)
    return np.concatenate([theta[:1], np.log(np.diff(theta))])


def row_aux(theta, bins):
    """The per-row kernel aux `(hi, lo, has_hi, has_lo)` (`response.ProportionalOdds`): a
    row in bin k has hi = theta_{k+1} unless k = K-1 and lo = theta_k unless k = 0."""
    theta = jnp.asarray(theta)
    bins = jnp.asarray(bins)
    km1 = theta.shape[0]  # K - 1
    has_hi = (bins < km1).astype(theta.dtype)
    has_lo = (bins > 0).astype(theta.dtype)
    hi = jnp.where(has_hi > 0, theta[jnp.clip(bins, 0, km1 - 1)], 0.0)
    lo = jnp.where(has_lo > 0, theta[jnp.clip(bins - 1, 0, km1 - 1)], 0.0)
    return hi, lo, has_hi, has_lo


def expected_loglik(law, z, rows):
    """`E log P(T_i | eta_i)` per row (n,) at `eta_i = z_i + o_i`, the zero-mean offset `o`
    under `law` (`twogroup.OffsetLaw`): the linear and eta-free terms exactly, each cumulant
    by `twogroup.expect_softplus`."""
    hi, lo, has_hi, has_lo = rows
    z = jnp.asarray(z)
    return (has_hi * z + ProportionalOdds.row_constant(rows)
            - has_hi * TG.expect_softplus(law, z + hi)
            - has_lo * TG.expect_softplus(law, z + lo))


@jax.jit
def _threshold_value_and_grad(u, z, law, bins):
    return jax.value_and_grad(
        lambda u: jnp.sum(expected_loglik(law, z, row_aux(thresholds_from_params(u), bins)))
    )(u)


def initial_thresholds(bins, K):
    """The no-covariate MLE: theta_k = logit(fraction of rows in bins below k), k = 1..K-1."""
    counts = np.bincount(np.asarray(bins), minlength=K).astype(float)
    frac = np.cumsum(counts)[:-1] / counts.sum()
    return jnp.asarray(np.log(frac) - np.log1p(-frac))


@dataclass(frozen=True, slots=True)
class ProportionalOddsFamilyState(glm.GLMFamilyState):
    """glm family state + the thresholds. `rows` is the engine-refreshed kernel aux
    (`row_aux(thresholds, bins)`), rebuilt whenever the thresholds move."""

    thresholds: Any = None  # (K-1,) increasing
    rows: Any = None
    estimate_thresholds: bool = True
    elbo_tolerance: float = 1e-4
    elbo_history: list = field(default_factory=list)

    def __post_init__(self):
        # explicit base call: dataclass(slots=True) recreates the class (see twogroup)
        glm.GLMFamilyState.__post_init__(self)
        base = self.response.base if isinstance(self.response, Smoothed) else self.response
        sm = getattr(self.response, "smoother", None)
        if not isinstance(base, ProportionalOdds) or not isinstance(sm, CharFnSpectral):
            raise TypeError(
                "ProportionalOddsFamilyState needs Smoothed(ProportionalOdds(), "
                f"CharFnSpectral(...)) (the spectral kernel); got {self.response!r}."
            )
        if self.intercept != "shared" or self.estimate_intercept or self.intercept_value != 0.0:
            raise ValueError(
                "the proportional-odds thresholds absorb the intercept: it stays fixed at 0 "
                "(intercept='shared', estimate_intercept=False, intercept_value=0)."
            )


def default_response(offset_law="gaussian"):
    """The spectral CF kernel over b with the given offset law. A fresh instance per fit:
    the smoother carries per-fit caches."""
    return Smoothed(ProportionalOdds(), CharFnSpectral(offset_law=offset_law))


def _z(state):
    """The posterior-mean predictor without the thresholds, (n,)."""
    return state.family_state.intercept_value + TG.psi_rest(state)


def update_thresholds_step(data, state):
    """The thresholds at the coordinate maximum of `sum_i E log P(T_i | eta_i)` under the
    fit's offset law (`twogroup.offset_rule`), the effects fixed: L-BFGS on (theta_1, log
    gaps) with the exact gradient. Concave in theta (each row's log P is log-concave in its
    two thresholds), so the maximum is unique."""
    fs = state.family_state
    if not fs.estimate_thresholds:
        return state
    law = TG.offset_rule(state, include_intercept_var=True, data=data)
    z = _z(state)
    bins = jnp.asarray(data.bins)
    u0 = _params_from_thresholds(fs.thresholds)
    u = TG.maximize_lbfgs(lambda u: _threshold_value_and_grad(u, z, law, bins), u0,
                          max_iter=2000)
    theta = thresholds_from_params(jnp.asarray(u))
    return replace(state, family_state=replace(fs, thresholds=theta,
                                               rows=row_aux(theta, bins)))


def update_effect_index_step(data, l, state):
    """The effect's CAVI update by the spectral kernel on the proportional-odds rows, with
    its prior variance (profiled in the same solve under `prior_variance_method="profile"`
    on a collapsed design, else the E[b^2] step after it)."""
    effect = state.single_effects[l]
    fs = state.family_state
    offset = glm._effect_offset(fs, state)
    profile = glm.profile_spec(fs)
    out = glm._fit_effect_spectral(data, state, l, offset, effect.prior_variance,
                                   y=fs.rows, profile=profile)
    new_effect, profiled = out if profile is not None else (out, False)
    state = replace_effect_in_gibss_state(state, l, new_effect)
    if profiled:
        return state
    return update_prior_variance_index_step(data, l, state)


def update_covariate_blocks_step(data, state):
    """Each covariate block's Gaussian factor by VI on the ELBO (`glm._spectral_factor` with
    the proportional-odds rows as the observation leaf), then the blocks' prior EM."""
    fs = state.family_state
    if not fs.covariate_blocks:
        return state
    return glm.estimate_covariate_blocks_step(data, state, y=fs.rows)


def compute_elbo(data, state):
    """The ELBO of a fitted state at its thresholds,

        F = sum_i E_q log P(T_i | theta, eta_i) - sum_l KL(q_l || g_l) - sum_b KL_b,

    every effect integrated under its exact Gaussian-mixture law (`CharFnSpectral.
    sigmoid_law`) and each covariate block under its Gaussian factor, whatever law the fit
    used. Includes the eta-free terms, so it is a lower bound on the full log-likelihood of
    the bins at theta."""
    fs = state.family_state
    effects = [(jnp.asarray(e.alpha), jnp.asarray(e.mu), jnp.asarray(e.var))
               for e in state.single_effects]
    colmean = getattr(data, "column_center", None)
    sm = CharFnSpectral()
    law = TG.OffsetLaw(**sm.sigmoid_law(data.X, effects, sm.design(data.X, colmean),
                                        offset_var=TG._blocks_var(fs), colmean=colmean))
    ll = float(jnp.sum(expected_loglik(law, _z(state), fs.rows)))
    kl = float(sum(float(e.kl) for e in state.single_effects))
    kl += float(sum(float(b.kl) for b in fs.covariate_blocks))
    return ll - kl


def check_elbo_convergence_step(data, prev_state, state):
    """Stop when a sweep moves the ELBO (`compute_elbo`) by less than `elbo_tolerance`."""
    del prev_state
    fs = state.family_state
    hist = list(fs.elbo_history) + [compute_elbo(data, state)]
    state = replace(state, family_state=replace(fs, elbo_history=hist))
    if len(hist) >= 2 and abs(hist[-1] - hist[-2]) < fs.elbo_tolerance:
        return replace(state, converged=True)
    return state


def initialize_state(data, L=1, response=None, family_state_kwargs=None, prior_variance=1.0):
    """Engine state with the thresholds at the no-covariate MLE (`initial_thresholds`)."""
    response = default_response() if response is None else response
    p = data.X.shape[1]
    n = data.bins.shape[0]
    theta = initial_thresholds(data.bins, data.n_bins)
    kw = {
        "response": response,
        "thresholds": theta,
        "rows": row_aux(theta, data.bins),
        "intercept": "shared",
        "estimate_intercept": False,
        "intercept_value": 0.0,
        "intercept_var": 0.0,
        **({} if family_state_kwargs is None else dict(family_state_kwargs)),
    }
    return GIBSSState(
        single_effects=[_empty_effect(p, prior_variance) for _ in range(L)],
        total_message=Message(jnp.zeros(n), jnp.zeros(n)),
        family_state=glm._init_covariate_blocks(ProportionalOddsFamilyState(**kw), n),
    )


def fit_proportional_odds_susie(
    X,
    y,
    n_bins=None,
    L=5,  # int, or "auto" for greedy forward selection (grows to max_L)
    max_iter=50,
    response=None,
    offset_law="gaussian",
    family_state_kwargs=None,
    prior_variance=1.0,
    center=True,
    max_L=None,
    tol_L=1.0,
    stride=1,
    covariate_blocks=(),
    initial_state=None,
):
    """One-call proportional-odds SuSiE. `y` is the ordinal response: labels (every distinct
    value its own bin) or, with `n_bins`, a continuous score or ranking cut into about
    `n_bins` equal-size bins by rank (20 to 100 is typical; ties share a bin). A positive
    effect moves rows toward LOW values of `y`. Returns the fitted GIBSSState: PIPs in
    `state.single_effects[l].alpha`, the thresholds in `state.family_state.thresholds`.

    `offset_law` picks how the other effects enter each update ("gaussian" gIBSS-GO, the
    default; "point" gIBSS; "mixture" CAVI in Q2); `response` overrides it.
    `covariate_blocks` adds row-level covariates to eta, each with its own Gaussian factor
    and prior (`gibss.covariate_blocks`); do not include a constant column."""
    greedy = L == "auto"
    L_alloc = (min(20, X.shape[1]) if max_L is None else int(max_L)) if greedy else int(L)
    data = prep_data(X, y, n_bins=n_bins, center=center)
    if covariate_blocks:
        family_state_kwargs = {**(family_state_kwargs or {}),
                               "covariate_blocks": tuple(covariate_blocks)}
    response = default_response(offset_law) if response is None else response
    state = initialize_state(data, L=L_alloc, response=response,
                             family_state_kwargs=family_state_kwargs,
                             prior_variance=prior_variance)
    fixed = (family_state_kwargs or {}).get("estimate_prior_variance", True) is False
    state = apply_warm_start(state, initial_state, data, greedy=greedy,
                             fixed_prior_variance=prior_variance if fixed else None)
    if greedy:
        return fit_ibss_greedy(data, state, default_schedule(), tol_L=tol_L, stride=stride,
                               max_L=L_alloc, max_iter=max_iter)
    return fit_ibss(data, state, default_schedule(), max_iter=max_iter)


def default_schedule() -> Schedule:
    return Schedule(
        effect_update=(
            subtract_message_index_step,
            update_effect_index_step,
            add_message_index_step,
        ),
        after_sweep=(
            update_covariate_blocks_step,
            update_thresholds_step,
        ),
        check_convergence=check_elbo_convergence_step,
        after_fit=(to_numpy_state_step,),
    )
