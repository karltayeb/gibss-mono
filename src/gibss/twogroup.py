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
  4. f0/f1: the coordinate maximum of the collapsed ELBO once per sweep, by EM run to
     convergence with the effects and q(b0) fixed (`update_mixture_step`). Each EM
     step's weights are Ez = E[sigmoid(eta + o + llr)], averaged over the same offset
     law the effects use (`offset_rule`: the plug-in under the point law, GH over the
     message variance under GO, the CF identity E sigma(z + o) = sigma(z) + (1/pi)
     INT Im[e^{itz}(phi - 1)]/t ghat dt under the mixture law), with q(b0)'s spread
     included. The law does not depend on f0/f1, so it is built once per sweep.
  5. Intercept: a variational factor q(b0) = N(m0, v0) under the prior N(0,
     `intercept_prior_variance` = 9), updated once per sweep AFTER the effects by
     maximizing the collapsed ELBO in (m0, log v0) (`estimate_intercept`). The
     marginal saturates (-> llr as eta -> +inf), so without a prior the b0-alone
     objective can be maximized on the boundary b0 -> +inf ("everything non-null",
     when f1 can mimic f0); the prior's KL makes the optimum finite.
     `intercept="profiled"`/`"null"` are refused (the per-feature b0 has no such
     prior).
  6. Convergence: a sweep that moves the collapsed ELBO (`compute_elbo`) by less
     than `elbo_tolerance` nats ends the fit (`check_elbo_convergence_step`).
  7. Init: covariate-free two-group EB EM (f0/f1 M-steps alternating with the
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

from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import glm
from .cf_spectral import CharFnSpectral
from .distributions import NormalMixture, PointMass, ash_scale_mixture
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
from .mellin import cloglog_cumulant
from .response import Smoothed, TwoGroupMarginal

__all__ = [
    "OffsetLaw",
    "TwoGroupData",
    "TwoGroupELBO",
    "TwoGroupFamilyState",
    "compute_Ez",
    "compute_elbo",
    "cumulant_fn",
    "default_response",
    "default_schedule",
    "expect_cumulant",
    "expect_marginal",
    "expect_sigmoid",
    "expect_softplus",
    "fit",
    "fit_twogroup_susie",
    "initialize_state",
    "log_likelihood",
    "offset_rule",
    "prep_data",
    "psi_rest",
    "update_covariate_blocks_step",
    "update_effect_index_step",
    "update_intercept_step",
    "update_mixture_step",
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
    # q(b0) = N(m0, v0) is a variational factor under the prior N(0, intercept_prior_
    # variance) (logit scale; sd 3 keeps the base rate in ~(0.002, 0.998) at 2 sd). The
    # prior is what keeps b0 finite: the likelihood is bounded in b0.
    intercept_prior_variance: float = 9.0
    # Convergence (`check_elbo_convergence_step`): stop when a sweep moves the collapsed
    # ELBO (`compute_elbo`) by less than `elbo_tolerance` nats.
    elbo_tolerance: float = 1e-4
    elbo_history: list = field(default_factory=list)

    def __post_init__(self):
        # explicit base call: dataclass(slots=True) recreates the class, so the
        # zero-arg super() would bind the stale pre-slots class cell
        glm.GLMFamilyState.__post_init__(self)
        base = self.response.base if isinstance(self.response, Smoothed) else self.response
        if not isinstance(base, TwoGroupMarginal):
            raise TypeError(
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


def psi_rest(state):
    """The mean of psi without b0, (n,): the effects' message mean, `glm_offset` and every
    covariate block's Z_b m_b. b0's mean is added by each caller (the b0 update integrates
    q(b0) itself)."""
    fs = state.family_state
    rest = (fs.glm_offset + jnp.asarray(state.total_message.mean)
            + glm._blocks_sum(fs, "eta", None))
    return jnp.broadcast_to(jnp.asarray(rest, dtype=float), jnp.shape(state.total_message.mean))


def _blocks_var(fs):
    """Per-row variance of the covariate blocks' contribution to psi (0.0 without blocks)."""
    return glm._blocks_sum(fs, "row_var", None)


def compute_Ez(state, include_intercept_var=True, data=None):
    """Posterior non-null probability E[z_i | data] = E_q[sigmoid(eta_i + o_i + llr_i)],
    eta the posterior-mean predictor and o the zero-mean offset under the fit's offset
    law (`offset_rule`): the plug-in for a plain response or the point law, GH over the
    message variance under the Gaussian law, the exact CF under the mixture law. The
    E-step and the effect fits see one model. `data` is needed under the mixture law
    (the offset's CF is built from the design)."""
    fs = state.family_state
    eta = fs.intercept_value + psi_rest(state)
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
    w2: Any = None
    wq0: Any = None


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
    return ((jax.nn.softplus(z + llr) - jax.nn.softplus(z))
            + _softplus_resid(law, z + llr) - _softplus_resid(law, z))


def _softplus_resid(law, c):
    """CF form of `E A(c_i + o_i) - A(c_i)` (n,), zero beyond the window `|c| > zmax`.
    The cloglog law's weights `cv` are complex: the real part then comes after the sum."""
    cc = jnp.clip(c, -law.zmax, law.zmax)
    terms = jnp.exp(1j * law.tau[None, :] * cc[:, None]) * (1.0 - law.phi)
    s = jnp.real(terms @ law.cv) if jnp.iscomplexobj(law.cv) else jnp.real(terms) @ law.cv
    r = (s + law.edge) / jnp.pi
    return jnp.where(jnp.abs(c) <= law.zmax, r, 0.0)


def cumulant_fn(cumulant):
    """The cumulant A by name: "logistic" (softplus) or "cloglog" (G(z) = z - log(1 -
    exp(-e^z)), `mellin.cloglog_cumulant`)."""
    if cumulant == "logistic":
        return jax.nn.softplus
    if cumulant == "cloglog":
        return lambda z: cloglog_cumulant(z)[0]
    raise ValueError(f"unknown cumulant {cumulant!r}; 'logistic' or 'cloglog'")


def expect_cumulant(law, c, cumulant="logistic"):
    """`E A(c_i + o_i)` per row under `law` (`OffsetLaw`); `c` (n,). A is softplus
    ("logistic") or the cloglog cumulant G ("cloglog"; the CF form then needs the law
    built on the Mellin grid, `sigmoid_law(cumulant="cloglog")`). GH form: `sum_k w_k A(c
    + sd x_k)`; CF form: `A(c)` plus the Fourier residual within the window."""
    c = jnp.asarray(c)
    A = cumulant_fn(cumulant)
    if law.phi is None:
        return jnp.sum(law.wts * A(c + law.sd * law.nodes), axis=0)
    return A(c) + _softplus_resid(law, c)


def expect_softplus(law, c):
    """`E A(c_i + o_i)`, `A = softplus` (`expect_cumulant`). The single-cumulant form of
    `expect_marginal`, for families whose nuisance enters as a shift (the
    proportional-odds thresholds)."""
    return expect_cumulant(law, c, "logistic")


_B0_NODES, _B0_WTS = np.polynomial.hermite.hermgauss(64)


def law_plus(law, v):
    """`law` with an independent zero-mean `N(0, v)` added to the offset (the intercept's
    own spread, for its update and the ELBO). GH form: the variances add; the plug-in
    (one node) becomes a 32-node GH rule; CF form: `phi e^{-t^2 v / 2}` and the t = 0
    limit `wq_0 (V + v) / 2`. Traceable in `v` (the CF grid was sized with headroom,
    `sigmoid_law(reach_var=)`)."""
    if law.phi is not None:
        g = jnp.exp(-0.5 * v * law.tau**2)
        return law._replace(phi=law.phi * g[None, :], edge=law.edge + 0.5 * law.wq0 * v)
    if law.nodes.shape[0] == 1:
        nodes, wts = np.polynomial.hermite.hermgauss(32)
        return OffsetLaw(jnp.sqrt(2.0 * v) + 0.0 * law.sd, jnp.asarray(nodes)[:, None],
                         jnp.asarray(wts / np.sqrt(np.pi))[:, None])
    return law._replace(sd=jnp.sqrt(law.sd**2 + 2.0 * v))


def intercept_objective(m0, v0, rest, law, llr, penalty, tau):
    """The collapsed ELBO's terms in q(b0) = N(m0, v0) (and in llr, for a caller that
    moves f1 with it): `sum_i E[A(b0 + rest_i + o_i + llr_i) - A(b0 + rest_i + o_i)]`
    over q(b0) and the offset `law` (`law_plus`), the `nullweight` penalty `penalty E
    log sigmoid(-b0)` (ashr's null pseudo-counts, by 64-node GH), minus KL(q(b0) || N(0,
    tau))."""
    ll = jnp.sum(expect_marginal(law_plus(law, v0), m0 + rest, llr))
    b = m0 + jnp.sqrt(2.0 * v0) * jnp.asarray(_B0_NODES)
    pen = penalty * jnp.sum(jnp.asarray(_B0_WTS / np.sqrt(np.pi)) * jax.nn.log_sigmoid(-b))
    kl = 0.5 * (jnp.log(tau / v0) + (v0 + m0 * m0) / tau - 1.0)
    return ll + pen - kl


def offset_rule(state, include_intercept_var=True, data=None, reach_var=0.0):
    """The `OffsetLaw` the nuisance E-steps average the offset with, matching the effects'
    offset law: the plug-in (one node at sd = 0) for a plain response or the spectral
    point law; GH of `quadrature_order` over the message variance (plus the intercept's
    unless excluded) under the Gaussian law (the spectral default, or a GH smoother); the
    exact CF of all L effects' mixtures (+ the intercept's N(0, v0) unless excluded) under
    the spectral mixture law, which needs `data`. The covariate blocks' per-row spread is
    in the offset under the Gaussian and mixture laws (their means are in `psi_rest`)."""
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
        ov = (glm._nuisance_var(fs) if include_intercept_var else 0.0) + _blocks_var(fs)
        return OffsetLaw(**sm.sigmoid_law(
            data.X, effects, sm.design(data.X, colmean), offset_var=ov, colmean=colmean,
            reach_var=reach_var))
    ov = glm._offset_var(state, include_intercept_var)
    order = fs.quadrature_order if sm is not None else getattr(
        fs.response.smoother, "order", fs.quadrature_order)
    nodes_np, wts_np = np.polynomial.hermite.hermgauss(order)
    sd = jnp.sqrt(2.0 * jnp.maximum(jnp.asarray(ov), 0.0))
    return OffsetLaw(sd, jnp.asarray(nodes_np)[:, None],
                     jnp.asarray(wts_np / np.sqrt(np.pi))[:, None])


@jax.jit
def _mixture_objective(law, eta, llr, log_f0):
    """The collapsed ELBO's terms in (f0, f1): `sum_i log f0(y_i) + E[A(psi_i + llr_i)
    - A(psi_i)]` over the offset `law` (the effects and q(b0) fixed)."""
    return jnp.sum(log_f0) + jnp.sum(expect_marginal(law, eta, llr))


_expect_sigmoid = jax.jit(expect_sigmoid)


@jax.jit
def _weights_value_and_grad(a, law, eta, log_comp, log_f0):
    """`_mixture_objective` (f0 fixed) as a function of f1's mixture logits `a`:
    f1(y_i) = sum_k softmax(a)_k exp(log_comp_ik). Concave in the weights."""
    def F(a):
        llr = jax.nn.logsumexp(jax.nn.log_softmax(a)[None, :] + log_comp, axis=1) - log_f0
        return jnp.sum(expect_marginal(law, eta, llr))
    return jax.value_and_grad(F)(a)


def _weights_only(f):
    return (isinstance(f, NormalMixture) and f.estimate_weights and not f.estimate_locs
            and not f.estimate_scales)


def _maximize_f1_weights(data, f0, f1, law, eta):
    """f1's mixture weights at the maximum of the collapsed ELBO, f0 fixed. With f1(y) =
    sum_k w_k L_k(y), each row's term E[A(psi + log f1 - log f0)] = E log(1 + e^{psi}
    f1/f0) is the log of an affine function of w, so the objective is concave in w: a
    convex problem on the simplex, solved by L-BFGS on softmax logits with the exact
    gradient (EM on the weights, the ashr experience, crawls: 5000 steps still moved it
    by 3e-2 nats)."""
    log_comp = f1._normal_means_component_log_likelihood(data.bhat, data.se)
    log_f0 = jnp.asarray(f0.log_likelihood_nm(data.bhat, data.se))
    a0 = np.log(np.maximum(np.asarray(f1.weights, dtype=float), 1e-300))
    a0 = np.maximum(a0 - a0.max(), -50.0)
    a = maximize_lbfgs(lambda a: _weights_value_and_grad(a, law, eta, log_comp, log_f0), a0,
                       bounds=[(-60.0, 0.0)] * a0.shape[0], max_iter=2000)
    return replace(f1, weights=jax.nn.softmax(jnp.asarray(a)))


def update_mixture_step(data, state, max_steps=500, tol=1e-8):
    """f0/f1 at the coordinate maximum of the collapsed ELBO, the effects and q(b0) held
    fixed: EM to convergence. Each step's weights are Ez = E[sigmoid(psi + llr)] under
    the fit's offset law (`offset_rule`, q(b0)'s spread included), and `update_nm` is
    the exact M-step of the Ez-weighted complete-data loglik, so each step is an MM
    step on `_mixture_objective` (the EM bound holds for every value of the offset, so
    it holds in expectation). One step per sweep left f1 far behind the rest of the fit
    (a 4-nat gap measured at n = 1500 under the mixture law) and could stop the fit
    through the ELBO tolerance while f1 still moved. The offset law does not depend on
    f0/f1, so it is built once. Stops when a step gains less than `tol` (1 + |F|) nats
    or after `max_steps`; distributions that estimate nothing return themselves, so a
    fixed f0 (e.g. PointMass) is never touched. The default case, a fixed f0 and an f1
    that estimates only its mixture weights, is a concave problem in the weights and is
    solved directly (`_maximize_f1_weights`); EM covers the rest."""
    fs = state.family_state
    law = offset_rule(state, include_intercept_var=True, data=data)
    eta = fs.intercept_value + psi_rest(state)
    f0, f1, llr = fs.f0, fs.f1, jnp.asarray(fs.llr)

    def objective(f0, llr):
        return float(_mixture_objective(law, eta, llr, f0.log_likelihood_nm(data.bhat, data.se)))

    if _weights_only(f1) and f0.update_nm(data.bhat, data.se, jnp.ones_like(eta)) is f0:
        f1 = _maximize_f1_weights(data, f0, f1, law, eta)  # the default (ash f1, fixed f0)
        return replace(state, family_state=replace(fs, f1=f1, llr=_llr(f0, f1, data)))
    F = objective(f0, llr)
    moved = False
    for _ in range(max_steps):
        ez = _expect_sigmoid(law, eta + llr)
        g0 = f0.update_nm(data.bhat, data.se, 1.0 - ez)
        g1 = f1.update_nm(data.bhat, data.se, ez)
        if g0 is f0 and g1 is f1:  # nothing to estimate
            break
        llr_new = _llr(g0, g1, data)
        F_new = objective(g0, llr_new)
        if not F_new > F:  # MM: a step that does not ascend is roundoff; stop here
            break
        f0, f1, llr, moved = g0, g1, llr_new, True
        if F_new - F < tol * (1.0 + abs(F_new)):
            F = F_new
            break
        F = F_new
    if not moved:
        return state
    return replace(state, family_state=replace(fs, f0=f0, f1=f1, llr=llr))


_b0_value_and_grad = jax.jit(jax.value_and_grad(
    lambda q, rest, law, llr, penalty, tau: intercept_objective(
        q[0], jnp.exp(q[1]), rest, law, llr, penalty, tau)))


def maximize_lbfgs(fun_value_and_grad, q0, bounds=None, max_iter=500):
    """Maximize a smooth objective given its jitted value-and-gradient by L-BFGS-B (the
    starting point is kept if the optimizer does not improve on it)."""
    from scipy.optimize import minimize

    q0 = np.asarray(q0, dtype=float)

    def fun(x):
        v, g = fun_value_and_grad(jnp.asarray(x))
        return -float(v), -np.asarray(g, dtype=float)

    r = minimize(fun, q0, jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": max_iter, "ftol": 1e-15, "gtol": 1e-9})
    return r.x if -r.fun >= -fun(q0)[0] else q0


def estimate_intercept(data, state):
    """The intercept's variational factor q(b0) = N(m0, v0) under its prior N(0, tau)
    (tau = `intercept_prior_variance`): the coordinate update of the collapsed ELBO,
    `intercept_objective` maximized over (m0, log v0) by L-BFGS on its exact gradient,
    with the other effects integrated under the fit's offset law and b0's own spread by
    `law_plus`. The prior keeps the optimum finite (the likelihood is bounded in b0, so
    without it the maximum can sit at b0 -> +inf when f1 can mimic f0). Returns `(m0, v0,
    kl)`.

    The ashr `nullweight` penalty enters as `penalty = nullweight - 1` pseudo-null
    observations at the intercept-only base rate, `penalty E log sigmoid(-b0)`: with no
    effects and v0 -> 0 this is the classic penalized base rate pi1 = sum(ez) / (n +
    penalty)."""
    fs = state.family_state
    rest = psi_rest(state)
    tau = float(fs.intercept_prior_variance)
    law = offset_rule(state, include_intercept_var=False, data=data, reach_var=tau)
    args = (rest, law, jnp.asarray(fs.llr), float(fs.nullweight - 1.0), tau)
    v_start = float(fs.intercept_var) if float(fs.intercept_var) > 0 else 1.0 / rest.shape[0]
    q0 = [float(fs.intercept_value), np.log(min(v_start, tau))]
    q = maximize_lbfgs(lambda q: _b0_value_and_grad(q, *args), q0,
                       bounds=[(None, None), (np.log(1e-12), np.log(tau))])
    m0, v0 = float(q[0]), float(np.exp(q[1]))
    kl = 0.5 * (np.log(tau / v0) + (v0 + m0 * m0) / tau - 1.0)
    return m0, v0, float(kl)


def update_intercept_step(data, state):
    # Runs in after_sweep, after the effects have structured eta.
    fs = state.family_state
    if not fs.estimate_intercept:
        return state
    b0, v0, kl = estimate_intercept(data, state)
    return replace(
        state,
        family_state=replace(fs, intercept_value=b0, intercept_var=v0, intercept_kl=kl),
    )


def update_effect_index_step(data, l, state):
    """The effect's CAVI update, with its prior variance when `estimate_prior_variance`:
    under `prior_variance_method="profile"` on a collapsed spectral design, sigma^2
    maximizes the SER's ELBO with q re-solved at each trial value, in the same solve
    (`cf_spectral.glm_spectral_ser_profiled`); otherwise (the "em" method, the exact
    per-entry kernels, the GH routes) the E[b^2] step follows the solve."""
    effect = state.single_effects[l]
    fs = state.family_state
    offset = glm._effect_offset(fs, state)  # LOO mean + intercept (+ glm_offset)
    if _spectral(fs) is not None:
        profile = glm.profile_spec(fs)  # range and cap: glm.PROFILE_PV_HI
        out = glm._fit_effect_spectral(
            data, state, l, offset, effect.prior_variance, y=jnp.asarray(fs.llr),
            profile=profile,
        )
        new_effect, profiled = out if profile is not None else (out, False)
    else:
        new_effect, profiled = glm._fit_effect(
            data, fs, _aux(data, state), offset, effect.prior_variance,
            fs.quadrature_order,
        ), False
    state = replace_effect_in_gibss_state(state, l, new_effect)
    if profiled:
        return state
    return update_prior_variance_index_step(data, l, state)


def update_covariate_blocks_step(data, state):
    """Each covariate block's factor q(alpha_b) = N(m_b, V_b) by Gaussian VI on the
    collapsed ELBO, every other factor fixed (`glm._spectral_factor` with the llr as the
    observation leaf: the rows are A(psi + llr) - A(psi)), under the fit's offset law;
    then the blocks' prior EM. Spectral kernel only."""
    fs = state.family_state
    if not fs.covariate_blocks:
        return state
    if _spectral(fs) is None:
        raise NotImplementedError(
            "two-group covariate_blocks need the spectral kernel (the default response).")
    return glm.estimate_covariate_blocks_step(data, state, y=jnp.asarray(fs.llr))


def check_elbo_convergence_step(data, prev_state, state):
    """Stop when a sweep changes the collapsed ELBO (`compute_elbo`, exact under every
    offset law) by less than `elbo_tolerance` nats. The ELBO is what every update ascends
    (the effects, b0, f0/f1, the prior variances), so it covers them all, where the
    alpha SKL misses f0/f1, b0 and the effect sizes. Its sweep-to-sweep change is in
    nats, the scale of a log BF, whatever n is. One CF build per sweep."""
    del prev_state
    fs = state.family_state
    hist = list(fs.elbo_history) + [compute_elbo(data, state)]
    state = replace(state, family_state=replace(fs, elbo_history=hist))
    if len(hist) >= 2 and abs(hist[-1] - hist[-2]) < fs.elbo_tolerance:
        return replace(state, converged=True)
    return state


class TwoGroupELBO(NamedTuple):
    """The additive pieces of the two-group collapsed ELBO (nats): `elbo =
    expected_loglik - kl + intercept_terms`; `expected_loglik` includes `sum_i log
    f0(y_i)` (`base_measure`); `intercept_terms` is the nullweight penalty's expectation
    minus KL(q(b0) || N(0, tau))."""

    elbo: float
    expected_loglik: float
    kl: float
    intercept_terms: float
    base_measure: float


def compute_elbo(data, state, *, return_breakdown=False):
    """The collapsed ELBO of a fitted two-group state, z summed out exactly:

        F = sum_i E_q[A(psi_i + llr_i) - A(psi_i) + log f0(y_i)] - sum_l KL(q_l || g_l)
            + (nullweight - 1) E_q log sigmoid(-b0) - KL(q(b0) || N(0, tau)),

    `psi_i = b0 + glm_offset_i + sum_l x_i b_l + sum_b z_bi' alpha_b`, b0 ~ q(b0) =
    N(intercept_value, intercept_var), each covariate block alpha_b ~ N(m_b, V_b) (its KL
    in `kl`). Every effect is integrated under its exact Gaussian-mixture law and
    b0 under q(b0) (`CharFnSpectral.sigmoid_law`, the CF identity for the cumulant),
    whatever law the fit used, so point, Gaussian and mixture fits are scored by the same
    functional. Exact up to the CF quadrature. Returns the ELBO as a float, or a
    `TwoGroupELBO` with `return_breakdown=True`."""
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
    law = OffsetLaw(**sm.sigmoid_law(data.X, effects, sm.design(data.X, colmean),
                                     offset_var=_blocks_var(fs), colmean=colmean))
    rest = psi_rest(state)
    tau = float(fs.intercept_prior_variance)
    m0, v0 = float(fs.intercept_value), float(fs.intercept_var)
    marginal = float(jnp.sum(expect_marginal(law_plus(law, v0), m0 + rest,
                                             jnp.asarray(fs.llr))))
    b0_terms = float(intercept_objective(m0, v0, rest, law, jnp.asarray(fs.llr),
                                         float(fs.nullweight - 1.0), tau)) - marginal
    base_measure = float(jnp.sum(fs.f0.log_likelihood_nm(data.bhat, data.se)))
    kl = float(sum(float(e.kl) for e in state.single_effects))
    kl += float(sum(float(b.kl) for b in fs.covariate_blocks))
    expected = marginal + base_measure
    elbo = expected - kl + b0_terms
    if return_breakdown:
        return TwoGroupELBO(elbo, expected, kl, b0_terms, base_measure)
    return elbo


def log_likelihood(data, state):
    """Plug-in marginal log-likelihood at the posterior-mean predictor (an
    evaluation diagnostic, NOT the evidence: b and the message are not
    integrated). Includes the eta-free log f0 base measure, so values are
    comparable across f0/f1 updates."""
    fs = state.family_state
    eta = fs.intercept_value + psi_rest(state)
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
        family_state=glm._init_covariate_blocks(TwoGroupFamilyState(**kw), n),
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
    covariate_blocks=(),  # CovariateBlocks: extra designs Z_b in eta, each its own
    # Gaussian factor q(alpha_b) = N(m_b, V_b) and prior (gibss.covariate_blocks)
    initial_state=None,  # warm start: seed q from a prior fit (see glm.fit_glm_susie)
):
    """One-call two-group enrichment SuSiE. Returns the fitted GIBSSState:
    `state.single_effects[l].alpha` are the PIPs, `state.family_state.f0/f1` the
    fitted components, `compute_Ez(state)` the posterior enrichment
    probabilities. `nullweight` > 1 makes the null-proportion estimate
    conservative (ashr-style); 1.0 = no penalty.

    center=True pre-centers the columns (decoupling the shared intercept from the
    features); dense X is centered eagerly, BCOO X implicitly via the chebyshev row
    background. It is the two-group's only intercept-decoupling route, since the
    profiled intercept is degenerate here.

    `covariate_blocks` adds gene-level covariates (e.g. gene length, expression level)
    to eta, each block Z_b a dense (n, k) design with its own Gaussian factor and prior,
    fit by Gaussian VI on the collapsed ELBO once per sweep under the fit's offset law
    (spectral kernel only, the default response). Do not include a constant column."""
    greedy = L == "auto"
    L_alloc = (min(20, X.shape[1]) if max_L is None else int(max_L)) if greedy else int(L)
    data = prep_data(X, bhat=bhat, se=se, center=center)
    if covariate_blocks:
        family_state_kwargs = {**(family_state_kwargs or {}),
                               "covariate_blocks": tuple(covariate_blocks)}
    state = initialize_state(
        data, L=L_alloc, f0=f0, f1=f1, response=response,
        family_state_kwargs=family_state_kwargs, prior_variance=prior_variance,
        nullweight=nullweight,
    )
    fixed = (family_state_kwargs or {}).get("estimate_prior_variance", True) is False
    state = apply_warm_start(state, initial_state, data, greedy=greedy,
                             fixed_prior_variance=prior_variance if fixed else None)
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
            update_effect_index_step,  # the prior variance included
            add_message_index_step,
        ),
        after_sweep=(
            update_covariate_blocks_step,
            update_intercept_step,
            update_mixture_step,
        ),
        check_convergence=check_elbo_convergence_step,
        after_fit=(to_numpy_state_step,),
    )

