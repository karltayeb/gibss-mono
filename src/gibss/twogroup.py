"""Two-group enrichment SuSiE: the marginalized family, first-class on glm machinery.

Per observation: a summary statistic `bhat_i (se_i)`, a latent membership
`z_i ~ Bernoulli(sigmoid(eta_i))` with `eta = b0 + X (sum_l b_l gamma_l)`, and a
normal-means observation model `bhat | z ~ (f_z * N(0, se^2))`. `z` is integrated
out ANALYTICALLY (`response.TwoGroupMarginal`): the per-observation marginal is

    loglik_i(eta) = softplus(eta + llr_i) - softplus(eta)   (+ log f0, eta-free),
    llr_i = log f1(bhat_i; se_i) - log f0(bhat_i; se_i),

so there is no E-step over z in any effect fit -- each per-feature fit is an SER
on the exact z-marginal via the ordinary glm kernels. The family-specific coupling
(f0/f1 and the llr they induce) is quarantined into engine-refreshed per-row state,
the same pattern as cox_poisson's Breslow offset: `llr` lives on the family state
in the slot glm fills with `data.y`, refreshed by `update_mixture_step` whenever
f0/f1 move. No inner/outer state nesting, no response injection, no schedule
wrapping (this module replaces the old wrapper + twogroup_marginal +
twogrouplocaljj trio).

Every approximation, named (details in `notes/twogroup rework.md`):

  1. z-marginalization: EXACT (closed form).
  2. b per feature: GH quadrature on the exact marginal (`glm_ser`), centered at
     the MM stationary point with the majorizer-Laplace width. The marginal in b
     is non-log-concave (its curvature `w(eta) - w(eta+llr)` is indefinite;
     `weight = w(eta)` is the monotone majorizer), so the mode is local and the
     GH tail captures only mass inside the (conservatively wide) proposal.
  3. Across effects: gIBSS -- each effect sees the leave-one-out posterior MEAN.
     `Smoothed(TwoGroupMarginal(), GH(k))` additionally integrates the LOO
     message as a random offset o ~ N(mean, var) (the only valid smoother here:
     Taylor needs an exact cumulant curvature, JJ needs Bernoulli).
  4. f0/f1: generalized EM -- ONE M-step per sweep with weights
     Ez = E[sigmoid(psi + llr)] under the fit's offset law (`offset_law`): the
     plug-in at the posterior-mean predictor for a plain response, GH over the
     message variance (and q(b0)'s) under a Smoothed one. These weights are the
     llr-derivative of the collapsed term E[A(psi + llr) - A(psi)], so the step is
     EM on the collapsed ELBO, not on its plug-in.
  5. Intercept: a variational factor q(b0) = N(m0, v0) under the prior N(0,
     `intercept_prior_variance` = 9), updated once per sweep AFTER the effects by
     maximizing the collapsed ELBO's b0 terms over (m0, log v0)
     (`intercept_objective`, `estimate_intercept`): E[A(psi + llr) - A(psi)] with
     the other effects under the fit's offset law and b0's own spread added
     (`law_plus`), the nullweight penalty, minus KL(q(b0) || prior). The marginal
     saturates (-> llr as eta -> +inf) and is bounded in b0, so without the prior
     the optimum can sit on the boundary b0 -> +inf ("everything non-null"); the
     prior's KL keeps it finite. `intercept="profiled"`/`"null"` are refused --
     both hit that boundary mode.
  6. Init: covariate-free two-group EB EM (f0/f1 M-steps alternating with the
     exact no-covariate intercept M-step b0 = logit(mean Ez)), so the sweeps
     start from the classic two-group fit and add covariate moderation.

Conservative null proportion (`nullweight`, ashr's): the null proportion here is
the base enrichment rate set by the intercept (pi0 = mean(1 - sigmoid(eta))), so
ashr's Dirichlet(nullweight, 1, ...) prior -- the (nullweight-1) log(pi0) penalty
-- specializes to `(nullweight - 1) E log sigmoid(-b0)` in the intercept objective
(`nullweight - 1` pseudo-null observations at the base rate), biasing pi0 UP (b0
down). nullweight=1 is no penalty (the default); larger values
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
from .linear import LinearData, _empty_effect, update_prior_variance_index_step
from .response import Smoothed, TwoGroupMarginal

__all__ = [
    "OffsetLaw",
    "TwoGroupData",
    "TwoGroupFamilyState",
    "compute_Ez",
    "default_schedule",
    "estimate_intercept",
    "expect_marginal",
    "fit",
    "fit_twogroup_susie",
    "initialize_state",
    "intercept_objective",
    "law_plus",
    "log_likelihood",
    "offset_law",
    "prep_data",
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
    # variance) (logit scale; sd 3 keeps the base rate in ~(0.002, 0.998) at 2 sd).
    # The prior is what keeps b0 finite: the likelihood is bounded in b0. Overrides
    # glm's diffuse 1e6, which leaves the boundary mode b0 -> +inf in reach.
    intercept_prior_variance: float = 9.0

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
                f"q(b0) update under its N(0, intercept_prior_variance) prior) is "
                f"supported."
            )
        if self.kernel == "vi" and not isinstance(self.response, Smoothed):
            raise ValueError(
                "kernel='vi' needs a Smoothed response (the scheme is the "
                "variational expectation operator): use "
                "Smoothed(TwoGroupMarginal(), GH(k))."
            )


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


class OffsetLaw(NamedTuple):
    """How the nuisance updates average over the zero-mean offset o of each row:
    `E f(z + o) = sum_k wts[k] f(z + sd * nodes[k])`, a Gauss-Hermite rule in the
    probabilists' scaling (`sd = sqrt(2 var)`, `wts` summing to 1). The plug-in is one
    node at sd = 0."""

    sd: Any  # () or (n,)
    nodes: Any  # (K, 1)
    wts: Any  # (K, 1)


def _gh_law(var, order):
    nodes, wts = np.polynomial.hermite.hermgauss(order)
    return OffsetLaw(
        jnp.sqrt(2.0 * jnp.maximum(jnp.asarray(var, dtype=float), 0.0)),
        jnp.asarray(nodes)[:, None], jnp.asarray(wts / np.sqrt(np.pi))[:, None],
    )


_PLUGIN = OffsetLaw(jnp.zeros(()), jnp.zeros((1, 1)), jnp.ones((1, 1)))


def offset_law(state, include_intercept_var=True):
    """The `OffsetLaw` matching the effects' offset law: the plug-in for a plain
    `TwoGroupMarginal`, GH over the message variance (plus q(b0)'s v0 unless excluded)
    under `Smoothed(TwoGroupMarginal(), GH(k))`, at the smoother's order."""
    fs = state.family_state
    if not isinstance(fs.response, Smoothed):
        return _PLUGIN
    order = getattr(fs.response.smoother, "order", fs.quadrature_order)
    return _gh_law(glm._offset_var(state, include_intercept_var), order)


def law_plus(law, v):
    """`law` with an independent zero-mean N(0, v) added to the offset (q(b0)'s own
    spread). GH: the variances add. The plug-in becomes a 32-node GH rule over v, so
    under the point law b0 is still integrated under its own q(b0). Traceable in v."""
    if law.nodes.shape[0] == 1:
        return _gh_law(v, 32)
    return law._replace(sd=jnp.sqrt(law.sd**2 + 2.0 * v))


def expect_sigmoid(law, z):
    """`E sigma(z_i + o_i)` per row under `law`."""
    return jnp.sum(law.wts * jax.nn.sigmoid(jnp.asarray(z) + law.sd * law.nodes), axis=0)


def expect_marginal(law, z, llr):
    """`E[A(z_i + o_i + llr_i) - A(z_i + o_i)]` per row under `law`: the two-group
    marginal log-likelihood (log f0 dropped) averaged over the offset -- the collapsed
    ELBO's term that b0 and f1 enter. Its llr-derivative is `expect_sigmoid(law, z +
    llr)` (the f1 EM weights) and its z-derivative is that minus `expect_sigmoid(law,
    z)`; the plug-in versions sigma(E psi + llr) and sigma(E psi) belong to a different
    objective."""
    zz = jnp.asarray(z) + law.sd * law.nodes
    llr = jnp.asarray(llr)
    return jnp.sum(law.wts * (jax.nn.softplus(zz + llr) - jax.nn.softplus(zz)), axis=0)


def compute_Ez(state, include_intercept_var=True):
    """Posterior non-null probability E[z_i | data] = E_q[sigmoid(eta_i + o_i + llr_i)],
    eta the posterior-mean predictor and o the zero-mean offset under the fit's offset
    law (`offset_law`): the plug-in for a plain response, GH over the message variance
    (and q(b0)'s) under a Smoothed one. The E-step and the effect fits see one model."""
    fs = state.family_state
    eta = fs.intercept_value + fs.glm_offset + jnp.asarray(state.total_message.mean)
    return expect_sigmoid(offset_law(state, include_intercept_var), eta + jnp.asarray(fs.llr))


def update_mixture_step(data, state):
    """f0/f1 M-steps + llr refresh: one generalized-EM iteration per sweep.

    `update_nm` maximizes the Ez-weighted expected complete-data loglik (exact
    M-step) with Ez = E[sigmoid(psi + llr)] under the fit's offset law (see
    compute_Ez), the llr-derivative of the collapsed term: one EM step on the
    collapsed ELBO. Distributions that estimate nothing return themselves, so a
    fixed f0 (e.g. PointMass) is simply never touched."""
    fs = state.family_state
    ez = compute_Ez(state)
    f0 = fs.f0.update_nm(data.bhat, data.se, 1.0 - ez)
    f1 = fs.f1.update_nm(data.bhat, data.se, ez)
    if f0 is fs.f0 and f1 is fs.f1:
        return state
    return replace(
        state, family_state=replace(fs, f0=f0, f1=f1, llr=_llr(f0, f1, data))
    )


_B0_NODES, _B0_WTS = np.polynomial.hermite.hermgauss(64)


def _intercept_kl(m0, v0, tau):
    return 0.5 * (jnp.log(tau / v0) + (v0 + m0 * m0) / tau - 1.0)


def intercept_objective(m0, v0, rest, law, llr, penalty, tau):
    """The collapsed ELBO's terms in q(b0) = N(m0, v0):
    `sum_i E[A(b0 + rest_i + o_i + llr_i) - A(b0 + rest_i + o_i)]` over q(b0) and the
    offset `law` (`law_plus`), the `nullweight` penalty `penalty E log sigmoid(-b0)`
    (ashr's null pseudo-counts, by 64-node GH), minus KL(q(b0) || N(0, tau))."""
    ll = jnp.sum(expect_marginal(law_plus(law, v0), m0 + rest, llr))
    b = m0 + jnp.sqrt(2.0 * v0) * jnp.asarray(_B0_NODES)
    pen = penalty * jnp.sum(jnp.asarray(_B0_WTS / np.sqrt(np.pi)) * jax.nn.log_sigmoid(-b))
    return ll + pen - _intercept_kl(m0, v0, tau)


_b0_value_and_grad = jax.jit(jax.value_and_grad(
    lambda q, rest, law, llr, penalty, tau: intercept_objective(
        q[0], jnp.exp(q[1]), rest, law, llr, penalty, tau)))


def _maximize_lbfgs(fun_value_and_grad, q0, bounds=None, max_iter=500):
    """Maximize a smooth objective given its jitted value-and-gradient by L-BFGS-B (the
    starting point is kept if the optimizer does not improve on it)."""
    from scipy.optimize import minimize

    q0 = np.asarray(q0, dtype=float)

    def fun(x):
        v, g = fun_value_and_grad(jnp.asarray(x))
        return -float(v), -np.asarray(g, dtype=float)

    r = minimize(fun, q0, jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": max_iter, "ftol": 1e-15, "gtol": 1e-9})
    return r.x if r.fun <= fun(q0)[0] else q0


def estimate_intercept(data, state):
    """The coordinate update of q(b0) = N(m0, v0) under its prior N(0, tau), tau =
    `intercept_prior_variance`: `intercept_objective` maximized over (m0, log v0) by
    L-BFGS on its exact gradient, the other effects integrated under the fit's offset
    law (`offset_law`, b0's own variance excluded) and b0's spread by `law_plus`. At
    the optimum sum_i E[sigma(psi_i + llr_i)] - E[sigma(psi_i)] balances the prior and
    penalty pulls -- both sigmoids averaged under the same law, where an EM step on
    Ez = sigma(E psi + llr) mixes a smoothed E-step with a plug-in M-step. Returns
    `(m0, v0, kl)`.

    The ashr `nullweight` penalty enters as `penalty = nullweight - 1` pseudo-null
    observations at the intercept-only base rate, `penalty E log sigmoid(-b0)`: with
    no effects and v0 -> 0 this is the classic penalized base rate pi1 = sum(ez) / (n
    + penalty)."""
    fs = state.family_state
    n = data.bhat.shape[0]
    rest = jnp.asarray(state.total_message.mean) + fs.glm_offset
    rest = jnp.broadcast_to(jnp.asarray(rest, dtype=float), (n,))
    tau = float(fs.intercept_prior_variance)
    law = offset_law(state, include_intercept_var=False)
    args = (rest, law, jnp.asarray(fs.llr), float(fs.nullweight - 1.0), tau)
    v_start = float(fs.intercept_var) if float(fs.intercept_var) > 0 else 1.0 / n
    q0 = [float(fs.intercept_value), np.log(min(v_start, tau))]
    q = _maximize_lbfgs(lambda q: _b0_value_and_grad(q, *args), q0,
                        bounds=[(None, None), (np.log(1e-12), np.log(tau))])
    m0, v0 = float(q[0]), float(np.exp(q[1]))
    return m0, v0, float(_intercept_kl(m0, v0, tau))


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
    effect = state.single_effects[l]
    fs = state.family_state
    offset = glm._effect_offset(fs, state)  # LOO mean + intercept (+ glm_offset)
    new_effect = glm._fit_effect(
        data, fs, _aux(data, state), offset, effect.prior_variance,
        fs.quadrature_order,
    )
    return replace_effect_in_gibss_state(state, l, new_effect)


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
    two-group EM. `response` must be TwoGroupMarginal (default) or
    `Smoothed(TwoGroupMarginal(), GH(k))` for LOO-message offset integration.
    Defaults: f0 = PointMass(0) (fixed null), f1 = ash_scale_mixture(bhat, se) --
    a zero-mean scale mixture on ash's data-driven `autoselect_scales` grid, with
    EM-estimated weights (the ash-style non-null effect-size shape). `nullweight`
    (ashr's) makes the null-proportion (base enrichment rate) estimate
    conservative; 1.0 = no penalty."""
    f0 = PointMass() if f0 is None else f0
    f1 = ash_scale_mixture(data.bhat, data.se) if f1 is None else f1
    response = TwoGroupMarginal() if response is None else response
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
