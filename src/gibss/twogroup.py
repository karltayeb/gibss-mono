"""Two-group enrichment SuSiE: the marginalized family, first-class on glm machinery.

Per observation: a summary statistic `bhat_i (se_i)`, a latent membership
`z_i ~ Bernoulli(sigmoid(eta_i))` with `eta = b0 + X (sum_l b_l gamma_l)`, and a
normal-means observation model `bhat | z ~ (f_z * N(0, se^2))`. `z` is integrated
out ANALYTICALLY (`response.TwoGroupMarginal`): the per-observation marginal is

    loglik_i(eta) = softplus(eta + llr_i) - softplus(eta)   (+ log f0, eta-free),
    llr_i = log f1(bhat_i; se_i) - log f0(bhat_i; se_i),

so there is no E-step over z in any effect fit -- each per-feature fit is an SER
on the exact z-marginal. The marginal is a difference of two logistic cumulants,
`A(eta + llr) - A(eta)`, so the logistic characteristic-function machinery applies
row for row (`response.TwoGroupMarginal.softplus_terms`, `cf_spectral`). The family-specific coupling
(f0/f1 and the llr they induce) is quarantined into engine-refreshed per-row state,
the same pattern as cox_poisson's Breslow offset: `llr` lives on the family state
in the slot glm fills with `data.y`, refreshed by `update_mixture_step` whenever
f0/f1 move. No inner/outer state nesting, no response injection, no schedule
wrapping (this module replaces the old wrapper + twogroup_marginal +
twogrouplocaljj trio).

Every approximation, named (details in `notes/twogroup rework.md`):

  1. z-marginalization: EXACT (closed form).
  2. b per feature, default (`default_response()`): Gaussian VI, q(b) = N(m, s^2)
     per feature, by the spectral CF kernel (`CharFnSpectral`): Newton in (m, s) on
     the Fourier surrogate of E[A(eta + llr + o + x b) - A(eta + o + x b)], with a
     backtracking line search (the marginal in b is not log-concave: its curvature
     `w(eta) - w(eta+llr)` is indefinite, so the optimum is local). The ELBO sets
     the width s: a feature with no information gets s -> prior sd and log BF -> 0.
     The evidence is a lower bound.
     Alternative (`response=TwoGroupMarginal()` or `Smoothed(..., GH(k))`): GH
     quadrature on the exact marginal (`glm_ser`) around the MM stationary point,
     with the majorizer width `1/sqrt(sum x^2 w(eta))`. The majorizer drops the
     missing information `Ez(1 - Ez)`, so the proposal is NARROWER than the
     posterior; when the llr is weak, GH misses mass and the log BF is biased down
     (by up to ~0.8 nats at order 15 on large sets).
  3. Across effects: the default integrates the other effects' offset under its
     moment-matched Gaussian N(mean, var) (gIBSS-GO). `CharFnSpectral(offset_law=
     "point")` uses the mean only (gIBSS); `offset_law="mixture"` the exact product of
     the effects' Gaussian mixtures (CAVI in Q2), in the effects and in the E-step
     below alike. Under the GH alternative,
     `Smoothed(TwoGroupMarginal(), GH(k))` is GO by quadrature (the only valid
     quadrature smoother here: Taylor needs an exact cumulant curvature, JJ needs
     Bernoulli).
  4. f0/f1: generalized EM -- ONE M-step per sweep with Ez = E[sigmoid(eta + o +
     llr)], averaged over the same offset law the effects use (`offset_rule`: the
     plug-in under the point law, GH over the message variance under GO, the CF
     identity E sigma(z + o) = sigma(z) + (1/pi) INT Im[e^{itz}(phi - 1)]/t ghat dt
     under the mixture law). The intercept's M-step averages its fitted rate the same
     way.
  5. Intercept: one EM coordinate update per sweep, AFTER the effects. The
     marginal saturates (-> llr as eta -> +inf), so the b0-alone objective is
     maximized on the boundary b0 -> +inf ("everything enriched") and the
     interior optimum is only local: the scheme is a deliberate local ascent
     (E-step frozen at the current b0, concave logistic M-step, once per sweep,
     effects first). `intercept="profiled"`/`"null"` are refused -- both hit the
     same boundary mode.
  6. Init: covariate-free two-group EB EM (f0/f1 M-steps alternating with the
     exact no-covariate intercept M-step b0 = logit(mean Ez)), so the sweeps
     start from the classic two-group fit and add covariate moderation.

Conservative null proportion (`nullweight`, ashr's): the null proportion here is
the base enrichment rate set by the intercept (pi0 = mean(1 - sigmoid(eta))), so
ashr's Dirichlet(nullweight, 1, ...) prior -- the (nullweight-1) log(pi0) penalty
-- specializes to `nullweight - 1` pseudo-null observations on the base-rate M-step,
biasing pi0 UP (b0 down). nullweight=1 is no penalty (the default); larger values
are conservative for discovery (fewer confident enrichment calls, better null
calibration). See `TwoGroupFamilyState.nullweight`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import glm
from .distributions import PointMass, ash_scale_mixture
from .engine import (
    GIBSSState,
    Message,
    Schedule,
    add_message_index_step,
    check_alpha_skl_convergence_step,
    fit_ibss,
    fit_ibss_greedy,
    replace_effect_in_gibss_state,
    subtract_message_index_step,
    to_numpy_state_step,
)
from .cf_spectral import CharFnSpectral
from .linear import LinearData, _empty_effect, update_prior_variance_index_step
from .response import Smoothed, TwoGroupMarginal

__all__ = [
    "TwoGroupData",
    "TwoGroupFamilyState",
    "prep_data",
    "initialize_state",
    "fit_twogroup_susie",
    "fit",
    "compute_Ez",
    "OffsetLaw",
    "expect_sigmoid",
    "expect_marginal",
    "compute_elbo",
    "TwoGroupELBO",
    "default_response",
    "offset_rule",
    "log_likelihood",
    "update_effect_index_step",
    "update_intercept_step",
    "update_mixture_step",
    "default_schedule",
]


@dataclass(frozen=True)
class TwoGroupData(LinearData):
    # X, y, obs_variance, column_center (and the `op` property: dense pre-centering /
    # sparse implicit centering) come from LinearData. `y` is a placeholder the
    # family never reads back -- the response slot is `family_state.llr`.
    bhat: Any = None
    se: Any = None


def prep_data(X, y=None, *, bhat=None, se=None, center=None) -> TwoGroupData:
    """Package (X, summary statistics) for the engine. The response is
    `y = (n, 2) [bhat, se]` or separate `bhat=`/`se=` arrays; the design is handled
    exactly like `glm.prep_data` (dense pre-centering etc.)."""
    if y is not None:
        if bhat is not None or se is not None:
            raise ValueError("Pass either y or bhat and se, not both.")
        y = jnp.asarray(y)
        if jnp.ndim(y) != 2 or y.shape[1] != 2:
            raise ValueError("y must have shape (n, 2) with columns [bhat, se].")
        bhat, se = y[:, 0], y[:, 1]
    if bhat is None or se is None:
        raise ValueError("bhat and se must both be provided when y is omitted.")
    bhat = jnp.asarray(bhat)
    se = jnp.asarray(se)
    if bhat.ndim != 1 or bhat.shape != se.shape:
        raise ValueError("bhat and se must be 1D arrays of the same shape.")
    ld = glm.prep_data(X, jnp.zeros_like(bhat), center=center)
    return TwoGroupData(
        X=ld.X, y=ld.y, obs_variance=ld.obs_variance, column_center=ld.column_center,
        bhat=bhat, se=se,
    )


@dataclass(frozen=True, slots=True)
class TwoGroupFamilyState(glm.GLMFamilyState):
    """glm family state + the two-group mixture. `llr` is the engine-refreshed
    per-row response (the slot glm fills with `data.y`); f0/f1 own their update
    flags (`estimate_*` on the distribution objects), so `update_mixture_step`
    needs no switches here."""

    f0: Any = None
    f1: Any = None
    llr: Any = None
    init_em_iters: int = 20
    # nullweight: ashr-style conservative null-proportion penalty. In this model
    # the null proportion is the base enrichment rate set by the intercept
    # (pi0 = mean(1 - sigmoid(eta))), so the penalty lives on the intercept /
    # base-rate estimation: `nullweight - 1` pseudo-null observations are added at
    # the base rate, biasing pi0 UP (b0 down). nullweight=1.0 is no penalty (the
    # default, the plain EM base rate); ashr's default is 10. Exactly ashr's
    # Dirichlet(nullweight, 1, ...) prior -- the (nullweight-1) log(pi0) term --
    # specialized to the two-group's single null component. Conservative for
    # discovery: fewer confident enrichment calls.
    nullweight: float = 1.0

    def __post_init__(self):
        # explicit base call: dataclass(slots=True) recreates the class, so the
        # zero-arg super() would bind the stale pre-slots class cell
        glm.GLMFamilyState.__post_init__(self)
        base = self.response.base if isinstance(self.response, Smoothed) else self.response
        if not isinstance(base, TwoGroupMarginal):
            raise ValueError(
                f"TwoGroupFamilyState needs a TwoGroupMarginal response (or a "
                f"Smoothed elaboration of one); got {self.response!r}."
            )
        if self.intercept != "shared":
            raise ValueError(
                f"intercept={self.intercept!r} is degenerate for the two-group "
                f"marginal: the b0-alone objective is maximized at b0 -> +inf "
                f"(loglik -> llr), so both the per-feature profile and the b = 0 "
                f"null fit run to the boundary. Only 'shared' (the after-effects "
                f"EM update) is supported."
            )
        if self.kernel == "vi" and not isinstance(self.response, Smoothed):
            raise ValueError(
                "kernel='vi' needs a Smoothed response (the scheme is the "
                "variational expectation operator): use "
                "Smoothed(TwoGroupMarginal(), GH(k))."
            )


def default_response():
    """The two-group default: the spectral CF kernel over b (Gaussian VI per feature, the
    width set by the ELBO) with the Gaussian offset law for the other effects (gIBSS-GO).
    A fresh instance per fit: the smoother carries per-fit caches."""
    return Smoothed(TwoGroupMarginal(), CharFnSpectral(offset_law="gaussian"))


def _spectral(fs):
    """The fit's `CharFnSpectral` smoother, or None."""
    sm = getattr(fs.response, "smoother", None)
    return sm if isinstance(sm, CharFnSpectral) else None


def _llr(f0, f1, data):
    return jnp.asarray(
        f1.log_likelihood_nm(data.bhat, data.se)
        - f0.log_likelihood_nm(data.bhat, data.se)
    )


def _aux(data, state, include_intercept_var=True):
    """Kernel aux: the llr (the family's response); a Smoothed response adds the
    random-offset variance, exactly as glm._aux does for data.y."""
    fs = state.family_state
    llr = jnp.asarray(fs.llr)
    if not isinstance(fs.response, Smoothed):
        return llr
    return llr, glm._offset_var(state, include_intercept_var)


def compute_Ez(state, include_intercept_var=True, data=None):
    """Posterior non-null probability E[z_i | data] = E_q[sigmoid(eta_i + o_i + llr_i)],
    eta the posterior-mean predictor and o the zero-mean offset under the fit's offset
    law (`offset_rule`): the plug-in for a plain response or the point law, GH over the
    message variance under the Gaussian law, the exact CF under the mixture law. The
    E-step and the effect fits see one model. `data` is needed under the mixture law
    (the offset's CF is built from the design)."""
    fs = state.family_state
    eta = fs.intercept_value + fs.glm_offset + jnp.asarray(state.total_message.mean)
    law = offset_rule(state, include_intercept_var, data)
    return expect_sigmoid(law, eta + jnp.asarray(fs.llr))


class OffsetLaw(NamedTuple):
    """How the nuisance E-steps average over the zero-mean offset o: `E sigma(z + o)`
    (`expect_sigmoid`). GH form, `sum_k wts_k sigma(z + sd nodes_k)` (`sd` (n,) or a
    scalar; one node at sd = 0 is the plug-in); or, with `phi` set, the CF form of the
    exact law (`CharFnSpectral.sigmoid_law`): `sigma(z)` plus the Fourier residual on the
    grid `tau` with weights `w1`, for `|z| <= zmax` (beyond, the residual is below
    roundoff). A pytree, so it passes through jitted objectives."""

    sd: Any = None
    nodes: Any = None
    wts: Any = None
    phi: Any = None
    tau: Any = None
    w1: Any = None
    zmax: Any = None
    cv: Any = None
    edge: Any = None


def expect_sigmoid(law, z):
    """`E sigma(z_i + o_i)` per row under `law` (`OffsetLaw`); `z` (n,)."""
    z = jnp.asarray(z)
    if law.phi is None:
        return jnp.sum(law.wts * jax.nn.sigmoid(z + law.sd * law.nodes), axis=0)
    zc = jnp.clip(z, -law.zmax, law.zmax)  # keeps the phases bounded off the window
    phase = jnp.exp(1j * law.tau[None, :] * zc[:, None])
    resid = (jnp.imag(phase * (law.phi - 1.0)) @ law.w1) / jnp.pi
    return jax.nn.sigmoid(z) + jnp.where(jnp.abs(z) <= law.zmax, resid, 0.0)


def expect_marginal(law, z, llr):
    """`E[A(z_i + o_i + llr_i) - A(z_i + o_i)]` per row under `law`: the two-group
    marginal log-likelihood (log f0 dropped) averaged over the offset, the term of the
    collapsed ELBO the nuisance parameters (b0, f1) enter. Its llr-derivative is
    `expect_sigmoid(law, z + llr)`, so maximizing it over f1 is the EM step with weights
    E[sigmoid(psi + llr)] (not sigmoid(E psi + llr), the mean-field step). CF form: the
    cumulant's residual `E A(c + o) - A(c)` at `c = z + llr` and at `c = z`, each zero
    beyond the window."""
    z = jnp.asarray(z)
    llr = jnp.asarray(llr)
    if law.phi is None:
        zz = z + law.sd * law.nodes
        return jnp.sum(law.wts * (jax.nn.softplus(zz + llr) - jax.nn.softplus(zz)), axis=0)

    def resid(c):
        cc = jnp.clip(c, -law.zmax, law.zmax)
        phase = jnp.exp(1j * law.tau[None, :] * cc[:, None])
        r = ((jnp.real(phase * (1.0 - law.phi)) @ law.cv) + law.edge) / jnp.pi
        return jnp.where(jnp.abs(c) <= law.zmax, r, 0.0)

    return (jax.nn.softplus(z + llr) - jax.nn.softplus(z)) + resid(z + llr) - resid(z)


def offset_rule(state, include_intercept_var=True, data=None):
    """The `OffsetLaw` the nuisance E-steps average the offset with, matching the effects'
    offset law: the plug-in (one node at sd = 0) for a plain response or the spectral
    point law; GH of `quadrature_order` over the message variance (plus the intercept's
    unless excluded) under the Gaussian law (the spectral default, or a GH smoother); the
    exact CF of all L effects' mixtures (+ the intercept's N(0, v0) unless excluded) under
    the spectral mixture law, which needs `data`."""
    fs = state.family_state
    sm = _spectral(fs)
    if not isinstance(fs.response, Smoothed) or (sm is not None and sm.offset_law == "point"):
        return OffsetLaw(jnp.zeros(()), jnp.zeros((1, 1)), jnp.ones((1, 1)))
    if sm is not None and sm.offset_law == "mixture":
        if data is None:
            raise ValueError(
                "the mixture offset law builds the offset's CF from the design: pass data= "
                "(compute_Ez(state, data=data))."
            )
        colmean = getattr(data, "column_center", None)
        effects = [(e.alpha, e.mu, e.var) for e in state.single_effects]
        ov = glm._nuisance_var(fs) if include_intercept_var else 0.0
        phi, tau, w1, zmax, cv, edge = sm.sigmoid_law(
            data.X, effects, sm.design(data.X, colmean), offset_var=ov, colmean=colmean)
        return OffsetLaw(phi=phi, tau=tau, w1=w1, zmax=zmax, cv=cv, edge=edge)
    ov = glm._offset_var(state, include_intercept_var)
    order = fs.quadrature_order if sm is not None else getattr(
        fs.response.smoother, "order", fs.quadrature_order)
    nodes_np, wts_np = np.polynomial.hermite.hermgauss(order)
    sd = jnp.sqrt(2.0 * jnp.maximum(jnp.asarray(ov), 0.0))
    return OffsetLaw(sd, jnp.asarray(nodes_np)[:, None],
                     jnp.asarray(wts_np / np.sqrt(np.pi))[:, None])


def update_mixture_step(data, state):
    """f0/f1 M-steps + llr refresh: one generalized-EM iteration per sweep.

    `update_nm` maximizes the Ez-weighted expected complete-data loglik (exact
    M-step); the approximation is the plug-in E-step (see compute_Ez) and the
    single step per sweep. Distributions that estimate nothing return themselves,
    so a fixed f0 (e.g. PointMass) is simply never touched."""
    fs = state.family_state
    ez = compute_Ez(state, data=data)
    f0 = fs.f0.update_nm(data.bhat, data.se, 1.0 - ez)
    f1 = fs.f1.update_nm(data.bhat, data.se, ez)
    if f0 is fs.f0 and f1 is fs.f1:
        return state
    return replace(
        state, family_state=replace(fs, f0=f0, f1=f1, llr=_llr(f0, f1, data))
    )


def estimate_intercept(data, state):
    """One EM coordinate update for the enrichment intercept (E-step frozen at the
    current b0, CONCAVE logistic M-step run to convergence). Always finite: the
    M-step is a logistic MLE on the soft label Ez in (0,1). Deliberately not
    iterated -- each full EM step monotonically increases the marginal, whose
    global max in b0 alone is the boundary mode b0 -> +inf; the single update per
    sweep (after the effects have structured eta) stays at the interior fixed
    point. Returns (b0, v0) with v0 = 1/sum w from the M-step curvature --
    complete-data information, an UNDERestimate of the intercept's variance,
    entering only as an O(1/n) term in the Smoothed ov.

    The ashr `nullweight` penalty enters here as `penalty = nullweight - 1`
    pseudo-null observations sitting at the intercept-only base rate sigmoid(b0):
    they add `-penalty * sigmoid(b0)` to the score, pulling b0 down (pi0 up). With
    no effects this reproduces the classic penalized base rate
    pi1 = sum(ez) / (n + penalty) exactly (ashr's Dirichlet null pseudo-count)."""
    fs = state.family_state
    total_mean = jnp.asarray(state.total_message.mean) + fs.glm_offset
    # mean-field self-exclusion: the intercept's own variance stays out of its
    # E-step (matches glm.estimate_intercept's ov handling)
    law = offset_rule(state, include_intercept_var=False, data=data)
    ez = expect_sigmoid(law, fs.intercept_value + total_mean + jnp.asarray(fs.llr))
    penalty = fs.nullweight - 1.0

    def mstep(s):
        c, it = s
        # the fitted rate under the same offset law (the expected complete-data score);
        # the curvature below stays the plug-in's, a valid Newton direction
        mu = expect_sigmoid(law, c + total_mean)
        s0 = jax.nn.sigmoid(c)  # base rate of a pseudo-null observation (no effects)
        g = jnp.sum(ez - mu) - penalty * s0
        h = jnp.maximum(
            jnp.sum(mu * (1.0 - mu)) + penalty * s0 * (1.0 - s0), 1e-8
        )
        return c + jnp.clip(g / h, -2.0, 2.0), it + 1

    b0, _ = jax.lax.while_loop(
        lambda s: s[1] < 30, mstep, (jnp.asarray(fs.intercept_value), 0)
    )
    mu = jax.nn.sigmoid(b0 + total_mean)
    s0 = jax.nn.sigmoid(b0)
    v0 = 1.0 / jnp.maximum(
        jnp.sum(mu * (1.0 - mu)) + penalty * s0 * (1.0 - s0), 1e-8
    )
    return float(b0), float(v0)


def update_intercept_step(data, state):
    # Runs in after_sweep, NOT before the effects: at weakly structured eta the
    # intercept objective is degenerate (see estimate_intercept / module docstring).
    fs = state.family_state
    if not fs.estimate_intercept:
        return state
    b0, v0 = estimate_intercept(data, state)
    return replace(
        state, family_state=replace(fs, intercept_value=b0, intercept_var=v0)
    )


def update_effect_index_step(data, l, state):
    effect = state.single_effects[l]
    fs = state.family_state
    offset = glm._effect_offset(fs, state)  # LOO mean + intercept (+ glm_offset)
    if _spectral(fs) is not None:
        new_effect = glm._fit_effect_spectral(
            data, state, l, offset, effect.prior_variance, y=jnp.asarray(fs.llr)
        )
        return replace_effect_in_gibss_state(state, l, new_effect)
    new_effect = glm._fit_effect(
        data, fs, _aux(data, state), offset, effect.prior_variance,
        fs.quadrature_order,
    )
    return replace_effect_in_gibss_state(state, l, new_effect)


class TwoGroupELBO(NamedTuple):
    """The additive pieces of the two-group collapsed ELBO (nats): `elbo =
    expected_loglik - kl + log_prior_b0`; `expected_loglik` includes `sum_i log f0(y_i)`
    (`base_measure`)."""

    elbo: float
    expected_loglik: float
    kl: float
    log_prior_b0: float
    base_measure: float


def compute_elbo(data, state, *, return_breakdown=False):
    """The collapsed ELBO of a fitted two-group state, z summed out exactly:

        F = sum_i E_q[A(psi_i + llr_i) - A(psi_i) + log f0(y_i)] - sum_l KL(q_l || g_l)
            + (nullweight - 1) log sigmoid(-b0),

    `psi_i = b0 + glm_offset_i + sum_l x_i b_l`. Every effect is integrated under its exact
    Gaussian-mixture law (`CharFnSpectral.sigmoid_law`, the CF identity for the cumulant,
    `expect_marginal`), whatever law the fit used, so fits under the point, Gaussian and
    mixture laws are scored by the same functional. b0 is a point: like f0 and f1 it is a
    parameter the fit maximizes (`estimate_intercept`), and the ashr `nullweight` penalty
    is its log prior. `intercept_var` (the M-step curvature) does not enter.

    Exact up to the CF quadrature (1e-10 against enumeration). Returns the ELBO as a float,
    or a `TwoGroupELBO` with `return_breakdown=True`."""
    fs = state.family_state
    if not hasattr(fs.f0, "log_likelihood_nm"):
        raise TypeError(
            "compute_elbo needs a per-row null density f0.log_likelihood_nm (the two-group "
            f"and Beta two-group families); got f0={type(fs.f0).__name__}."
        )
    effects = [
        (jnp.asarray(e.alpha), jnp.asarray(e.mu), jnp.asarray(e.var))
        for e in state.single_effects
    ]
    colmean = getattr(data, "column_center", None)
    sm = CharFnSpectral()
    phi, tau, w1, zmax, cv, edge = sm.sigmoid_law(
        data.X, effects, sm.design(data.X, colmean), colmean=colmean
    )
    law = OffsetLaw(phi=phi, tau=tau, w1=w1, zmax=zmax, cv=cv, edge=edge)
    eta = fs.intercept_value + fs.glm_offset + jnp.asarray(state.total_message.mean)
    eta = jnp.broadcast_to(jnp.asarray(eta, dtype=float), (data.bhat.shape[0],))
    marginal = float(jnp.sum(expect_marginal(law, eta, jnp.asarray(fs.llr))))
    base_measure = float(jnp.sum(fs.f0.log_likelihood_nm(data.bhat, data.se)))
    kl = float(sum(float(e.kl) for e in state.single_effects))
    log_prior = float((fs.nullweight - 1.0) * jax.nn.log_sigmoid(-fs.intercept_value))
    expected = marginal + base_measure
    elbo = expected - kl + log_prior
    if return_breakdown:
        return TwoGroupELBO(elbo, expected, kl, log_prior, base_measure)
    return elbo


def log_likelihood(data, state):
    """Plug-in marginal log-likelihood at the posterior-mean predictor (an
    evaluation diagnostic, NOT the evidence: b and the message are not
    integrated). Includes the eta-free log f0 base measure, so values are
    comparable across f0/f1 updates."""
    fs = state.family_state
    eta = fs.intercept_value + fs.glm_offset + jnp.asarray(state.total_message.mean)
    ll = TwoGroupMarginal().terms(eta, jnp.asarray(fs.llr))[0]
    return float(jnp.sum(ll + fs.f0.log_likelihood_nm(data.bhat, data.se)))


def _init_em(data, state):
    """Covariate-free two-group EB warm start: alternate f0/f1 M-steps with the
    no-covariate intercept M-step (prior enrichment = mixing weight). The sweeps
    then start from the classic two-group fit. Shares the usual two-group EB
    caveat: with f0 AND f1 both fully free the likelihood also has an
    everything-enriched mode; anchoring f0 (PointMass / fixed null) is standard
    and the default.

    The base-rate M-step is the ashr-penalized logit b0 = log(sum ez) -
    log(sum(1-ez) + penalty), penalty = nullweight - 1 (penalty=0 -> the plain
    logit(mean ez)); the `penalty` null pseudo-counts are exactly ashr's
    conservative pi0 prior in the no-covariate case."""
    fs = state.family_state
    f0, f1, llr = fs.f0, fs.f1, jnp.asarray(fs.llr)
    b0 = fs.intercept_value
    penalty = fs.nullweight - 1.0
    for _ in range(fs.init_em_iters):
        ez = jax.nn.sigmoid(b0 + llr)  # no effects yet: eta = b0
        f0 = f0.update_nm(data.bhat, data.se, 1.0 - ez)
        f1 = f1.update_nm(data.bhat, data.se, ez)
        llr = _llr(f0, f1, data)
        if fs.estimate_intercept:
            ez = jax.nn.sigmoid(b0 + llr)
            s1, s0 = jnp.sum(ez), jnp.sum(1.0 - ez)
            b0 = float(jnp.log(jnp.maximum(s1, 1e-8)) - jnp.log(s0 + penalty))
    mu = jax.nn.sigmoid(b0)
    n = llr.shape[0]
    v0 = 1.0 / max(float((n + penalty) * mu * (1.0 - mu)), 1e-8)
    return replace(
        state,
        family_state=replace(
            fs, f0=f0, f1=f1, llr=llr, intercept_value=b0, intercept_var=v0
        ),
    )


def initialize_state(
    data,
    L=1,
    f0=None,
    f1=None,
    response=None,
    family_state_kwargs=None,
    prior_variance=1.0,
    nullweight=1.0,
):
    """Engine state for the two-group family, warm-started by the covariate-free
    two-group EM. `response` defaults to `default_response()` (spectral CF kernel,
    Gaussian offset law); `TwoGroupMarginal()` (plug-in, GH quad over b) and
    `Smoothed(TwoGroupMarginal(), GH(k))` (Gaussian offset by quadrature) also work. Any
    design runs under the default: 0/1 or few-valued columns collapse exactly, continuous
    ones (dense or BCOO) by the Chebyshev-in-x collapse.
    Defaults: f0 = PointMass(0) (fixed null), f1 = ash_scale_mixture(bhat, se) --
    a zero-mean scale mixture on ash's data-driven `autoselect_scales` grid, with
    EM-estimated weights (the ash-style non-null effect-size shape). `nullweight`
    (ashr's) makes the null-proportion (base enrichment rate) estimate
    conservative; 1.0 = no penalty."""
    f0 = PointMass() if f0 is None else f0
    f1 = ash_scale_mixture(data.bhat, data.se) if f1 is None else f1
    response = default_response() if response is None else response
    p = data.X.shape[1]
    n = data.bhat.shape[0]
    kw = {
        "response": response,
        "f0": f0,
        "f1": f1,
        "llr": _llr(f0, f1, data),
        "nullweight": nullweight,
        **({} if family_state_kwargs is None else dict(family_state_kwargs)),
    }
    state = GIBSSState(
        single_effects=[_empty_effect(p, prior_variance) for _ in range(L)],
        total_message=Message(jnp.zeros(n), jnp.zeros(n)),
        family_state=TwoGroupFamilyState(**kw),
    )
    return _init_em(data, state)


def fit_twogroup_susie(
    X,
    bhat,
    se,
    f0=None,
    f1=None,
    L=5,  # int, or "auto" for greedy forward-selection (grows to max_L)
    max_iter=50,
    response=None,
    family_state_kwargs=None,
    prior_variance=1.0,
    nullweight=1.0,
    center=True,
    max_L=None,  # L="auto": cap on the greedy search (default min(20, n_features))
    tol_L=1.0,  # L="auto": stop when an added effect's ser_log_bf < tol_L (nats)
    stride=1,  # L="auto": effects added per round (>1 brackets coarsely, still exact)
):
    """One-call two-group enrichment SuSiE. Returns the fitted GIBSSState:
    `state.single_effects[l].alpha` are the PIPs, `state.family_state.f0/f1` the
    fitted components, `compute_Ez(state)` the posterior enrichment
    probabilities. `nullweight` > 1 makes the null-proportion estimate
    conservative (ashr-style); 1.0 = no penalty.

    center=True pre-centers the columns (decoupling the shared intercept from the
    features); dense X is centered eagerly, BCOO X implicitly via the chebyshev row
    background. It is the two-group's only intercept-decoupling route, since the
    profiled intercept is degenerate here."""
    greedy = L == "auto"
    L_alloc = (min(20, X.shape[1]) if max_L is None else int(max_L)) if greedy else int(L)
    data = prep_data(X, bhat=bhat, se=se, center=center)
    state = initialize_state(
        data, L=L_alloc, f0=f0, f1=f1, response=response,
        family_state_kwargs=family_state_kwargs, prior_variance=prior_variance,
        nullweight=nullweight,
    )
    if greedy:
        return fit_ibss_greedy(data, state, default_schedule(), tol_L=tol_L,
                               stride=stride, max_L=L_alloc, max_iter=max_iter)
    return fit_ibss(data, state, default_schedule(), max_iter=max_iter)


fit = fit_twogroup_susie  # back-compat alias


def default_schedule() -> Schedule:
    # Intercept and mixture updates run AFTER the effects (see approximation 5 in
    # the module docstring): the effects structure eta, which pins the intercept
    # to its interior value; the mixture M-step then sees the fresh b0.
    return Schedule(
        effect_update=(
            subtract_message_index_step,
            update_effect_index_step,
            update_prior_variance_index_step,
            add_message_index_step,
        ),
        after_sweep=(
            update_intercept_step,
            update_mixture_step,
        ),
        check_convergence=check_alpha_skl_convergence_step,
        after_fit=(to_numpy_state_step,),
    )
