"""Beta two-group SuSiE: gene-set enrichment from p-values with a uniform null.

Each gene i is null (z_i = 0) or non-null (z_i = 1), z_i ~ Bernoulli(sigmoid(eta_i)),
eta = b0 + X (sum_l b_l gamma_l), as in `twogroup`. The observation is a p-value
u_i in (0, 1) with

    f0 = Uniform(0, 1)                     (calibrated null p-values)
    f1 = a Lehmann alternative of f0, one of
      form="cdf" (default):  F1 = F0^a              ->  f1 = Beta(a, 1),    0 < a <= 1
      form="survival":       1 - F1 = (1 - F0)^lam  ->  f1 = Beta(1, lam),  lam >= 1
      BetaMixture(grid):     f1 = sum_k pi_k Beta(a_k, 1), fixed a_k, estimated pi_k

The two single forms are reflections of each other about 1/2. "survival" is
proportional hazards on u; "cdf" is proportional REVERSED hazards on u (proportional
hazards on 1 - u) and is the beta-uniform mixture (BUM) of Pounds & Morris. For
p-values the cdf form is the better model: its llr, log a + (1 - a) log(1/u), is
unbounded as u -> 0 (on the z scale ~ (1 - a) z^2 / 2, a normal scale alternative with
a ~ 1/sigma^2), while Beta(1, lam) caps the evidence of any p-value at log lam. The
mixture removes the single-exponent misfit (strong and weak non-null genes, the
everything-non-null collapse a single a can fall into); with a grid it is ash's scale
mixture moved to the p-value scale.

The family is `twogroup` with a different f0/f1: p-values ride in the `bhat` slot and
`se` is ignored.

One change from twogroup: b0 and the f1 parameters are fit by DIRECT maximization of the marginal at
the current effects (a damped Newton, `update_nuisance_step`), not by twogroup's one EM
M-step per sweep. The mixture likelihood is nearly flat along a pi-lam ridge, where EM
crawls: on 4000 simulated p-values (true pi 0.08, lam e) plain EM needed ~2000
iterations, and twogroup's 20 warm-start iterations plus one step per sweep stopped at
pi 0.44, lam 1.2, 10 nats below the maximum. The marginal of a gene is linear in its
prior probability, so under a Smoothed response it only needs the offset-averaged
prior p_i = E sigmoid(eta_i + o):

    loglik_i = log(1 - p_i + p_i f1(u_i)).

This is the parametric counterpart of `lehmann_twogroup`. There f0 is left free (the
baseline hazard is profiled), so only the ranking is used and pi and the Lehmann
strength are confounded along a ridge. Here the uniform null pins f0, so the scale of
the p-values identifies pi and lam separately -- at the price of trusting the null
calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from . import twogroup
from .engine import Schedule, fit_ibss, fit_ibss_greedy, apply_warm_start

__all__ = [
    "BetaMixture",
    "LehmannBeta",
    "Uniform",
    "default_grid",
    "default_schedule",
    "fit_beta_twogroup_susie",
    "prep_data",
    "update_nuisance_step",
]

_EPS = 1e-300


@dataclass(frozen=True, slots=True)
class Uniform:
    """Uniform(0, 1): the null p-value density (log density 0). Never updated."""

    def log_likelihood_nm(self, bhat, se):
        del se
        return jnp.zeros_like(jnp.asarray(bhat, dtype=float))

    def update_nm(self, bhat, se, weights):
        del bhat, se, weights
        return self


@dataclass(frozen=True, slots=True)
class LehmannBeta:
    """Lehmann alternative of Uniform(0, 1). form="survival": Beta(1, lam), lam >= 1;
    form="cdf": Beta(lam, 1), lam <= 1. `lam` is the Lehmann exponent; the bound keeps
    the non-null mass at small p (lam = 1 is the null itself). `estimate_lam` turns on
    the closed-form weighted MLE (clipped to the bound: the 1-D loglik is concave)."""

    lam: float = 2.0
    form: str = "survival"
    estimate_lam: bool = True

    def __post_init__(self):
        if self.form not in ("survival", "cdf"):
            raise ValueError(f"form must be 'survival' or 'cdf'; got {self.form!r}")
        ok = self.lam >= 1.0 if self.form == "survival" else 0.0 < self.lam <= 1.0
        if not ok:
            bound = "lam >= 1" if self.form == "survival" else "0 < lam <= 1"
            raise ValueError(f"form={self.form!r} needs {bound}; got lam={self.lam}")

    def _log_t(self, u):
        u = jnp.asarray(u, dtype=float)
        # survival: log(1 - u); cdf: log u
        return jnp.log1p(-u) if self.form == "survival" else jnp.log(u)

    def log_likelihood_nm(self, bhat, se):
        del se
        return jnp.log(self.lam) + (self.lam - 1.0) * self._log_t(bhat)

    def update_nm(self, bhat, se, weights):
        del se
        if not self.estimate_lam:
            return self
        w = jnp.asarray(weights, dtype=float)
        s = -float(jnp.sum(w * self._log_t(bhat)))
        lam = float(jnp.sum(w)) / max(s, _EPS)
        lam = max(lam, 1.0) if self.form == "survival" else min(max(lam, 1e-6), 1.0)
        return replace(self, lam=lam)

    # unconstrained parameterization for `update_nuisance_step`
    def _pack(self):
        return np.array([_phi_of(self.lam, self.form)])

    def _free(self):
        return [bool(self.estimate_lam)]

    def _spec(self):
        return ("single", self.form)

    def _unpack(self, q):
        return replace(self, lam=float(_lam_of(q[0], self.form)))


def default_grid(n=10, lo=0.01, hi=0.8):
    """Geometric grid of BUM exponents a_k in (0, 1). On the z scale a ~ 1/sigma^2, so
    the default 0.01..0.8 spans non-null z-score scales sigma ~ 1.1..10. The top stays
    below 1: a component at a -> 1 is the null itself and trades off with pi."""
    return tuple(float(a) for a in np.geomspace(lo, hi, n))


@dataclass(frozen=True, slots=True)
class BetaMixture:
    """f1 = sum_k weights_k Beta(grid_k, 1): a BUM-component mixture on a FIXED grid of
    exponents (0 < a_k < 1) with estimated weights (uniform start). `update_nm` is one
    EM step on the weights (twogroup's interface); the fit itself maximizes the
    weights jointly with b0 (`update_nuisance_step`)."""

    grid: tuple = default_grid()
    weights: tuple | None = None
    estimate_weights: bool = True

    def __post_init__(self):
        a = np.asarray(self.grid, dtype=float)
        if a.ndim != 1 or a.size == 0 or np.any(a <= 0) or np.any(a >= 1):
            raise ValueError("grid must be a non-empty 1-D sequence of exponents in (0, 1)")
        if self.weights is None:
            object.__setattr__(self, "weights", tuple(np.full(a.size, 1.0 / a.size)))
        w = np.asarray(self.weights, dtype=float)
        if w.shape != a.shape or np.any(w < 0) or not np.isclose(w.sum(), 1.0):
            raise ValueError("weights must be non-negative, sum to 1, and match the grid")

    def _log_components(self, u):
        a = jnp.asarray(self.grid)
        logu = jnp.log(jnp.asarray(u, dtype=float))
        return jnp.log(a)[None, :] + (a - 1.0)[None, :] * logu[:, None]

    def log_likelihood_nm(self, bhat, se):
        del se
        logw = jnp.log(jnp.maximum(jnp.asarray(self.weights), 1e-300))
        return jax.nn.logsumexp(logw[None, :] + self._log_components(bhat), axis=1)

    def update_nm(self, bhat, se, weights):
        del se
        if not self.estimate_weights:
            return self
        logw = jnp.log(jnp.maximum(jnp.asarray(self.weights), 1e-300))
        r = jax.nn.softmax(logw[None, :] + self._log_components(bhat), axis=1)
        mass = jnp.sum(jnp.asarray(weights, dtype=float)[:, None] * r, axis=0)
        return replace(self, weights=tuple(np.asarray(mass / jnp.sum(mass)).tolist()))

    def _pack(self):
        logw = np.log(np.maximum(np.asarray(self.weights), 1e-12))
        return logw - logw[0]

    def _free(self):
        k = len(self.grid)
        return [False] + [bool(self.estimate_weights)] * (k - 1)

    def _spec(self):
        return ("mixture", tuple(self.grid))

    def _unpack(self, q):
        return replace(self, weights=tuple(np.asarray(jax.nn.softmax(q)).tolist()))


def _lam_of(phi, form):
    # survival: lam = 1 + e^phi > 1;  cdf: lam = sigmoid(phi) in (0, 1)
    return 1.0 + jnp.exp(phi) if form == "survival" else jax.nn.sigmoid(phi)


def _phi_of(lam, form):
    lam = float(lam)
    if form == "survival":
        return float(np.log(max(lam - 1.0, 1e-8)))
    lam = min(max(lam, 1e-8), 1.0 - 1e-8)
    return float(np.log(lam) - np.log1p(-lam))


def _offset_rule(data, state):
    """`(rest, law)`: the offset mean without b0, and the fit's offset law of the effects
    (`twogroup.offset_rule`) without the intercept's own spread, which the objective adds
    for q(b0) (`twogroup.law_plus`; the CF grid leaves room for it)."""
    fs = state.family_state
    rest = twogroup.psi_rest(state)  # effects + glm_offset + covariate blocks
    law = twogroup.offset_rule(state, include_intercept_var=False, data=data,
                               reach_var=float(fs.intercept_prior_variance))
    return rest, law


def _log_f1(spec, q, u):
    """log f1(u) at unconstrained parameters q; `spec` (hashable, static) is
    ("single", form) or ("mixture", grid)."""
    u = jnp.asarray(u, dtype=float)
    if spec[0] == "single":
        form = spec[1]
        lam = _lam_of(q[0], form)
        t = jnp.log1p(-u) if form == "survival" else jnp.log(u)
        return jnp.log(lam) + (lam - 1.0) * t
    a = jnp.asarray(spec[1])
    comps = jnp.log(a)[None, :] + (a - 1.0)[None, :] * jnp.log(u)[:, None]
    return jax.nn.logsumexp(jax.nn.log_softmax(q)[None, :] + comps, axis=1)


def _nuisance_objective(q, spec, u, rest, law, penalty, tau):
    # The collapsed ELBO's terms in q(b0) = N(q[0], e^{q[1]}) and the f1 parameters q[2:]
    # (`twogroup.intercept_objective`; f0 uniform: llr = log f1): sum_i E[A(psi_i + llr_i)
    # - A(psi_i)] over the offset law and q(b0), whose f1-gradient weights each row by
    # E[sigmoid(psi + llr)], the exact EM step (NOT log(1 + E[sigmoid(psi)] (f1 - 1)), the
    # log of the expectation); the nullweight penalty; minus KL(q(b0) || N(0, tau)).
    return twogroup.intercept_objective(
        q[0], jnp.exp(q[1]), rest, law, _log_f1(spec, q[2:], u), penalty, tau)


_objective_value_and_grad = jax.jit(
    jax.value_and_grad(_nuisance_objective), static_argnames=("spec",)
)


def _maximize(spec, args, q0, free, bounds, max_iter=5000):
    """Maximize the objective over the `free` coordinates by L-BFGS on the jitted value
    and gradient. Quasi-Newton, because the objective is nearly flat along the pi-f1
    ridge and, for the mixture, in the softmax directions of vanishing weights: EM
    crawls there and an exact Newton step stalls."""
    from scipy.optimize import minimize

    free = np.asarray(free, dtype=bool)
    base = np.asarray(q0, dtype=float)

    def full(x):
        q = base.copy()
        q[free] = x
        return jnp.asarray(q)

    def fun(x):
        v, g = _objective_value_and_grad(full(x), spec, *args)
        return -float(v), -np.asarray(g, dtype=float)[free]

    r = minimize(fun, base[free], jac=True, method="L-BFGS-B",
                 bounds=[b for b, f in zip(bounds, free) if f],
                 options={"maxiter": max_iter, "ftol": 1e-15, "gtol": 1e-9})
    x = r.x if -r.fun >= -fun(base[free])[0] else base[free]
    return full(x)


def update_nuisance_step(data, state):
    """Maximize the collapsed ELBO jointly over q(b0) = N(m0, v0) and the f1 parameters
    (whichever are estimated) at the current effects, with ashr's nullweight penalty
    (nullweight - 1) E log pi0 on the base null proportion and b0's prior N(0, tau)."""
    fs = state.family_state
    f1 = fs.f1
    est = bool(fs.estimate_intercept)
    free = [est, est, *f1._free()]
    if not any(free):
        return state
    tau = float(fs.intercept_prior_variance)
    rest, law = _offset_rule(data, state)
    args = (jnp.asarray(data.bhat, dtype=float), rest, law, float(fs.nullweight - 1.0), tau)
    v_start = float(fs.intercept_var) if float(fs.intercept_var) > 0 else 1.0 / rest.shape[0]
    q0 = np.concatenate([[float(fs.intercept_value), np.log(min(v_start, tau))], f1._pack()])
    bounds = [(None, None), (np.log(1e-12), np.log(tau))] + [(None, None)] * (len(q0) - 2)
    q = _maximize(f1._spec(), args, q0, free, bounds)
    f1 = f1._unpack(q[2:])
    new = {"f1": f1, "llr": twogroup._llr(fs.f0, f1, data)}
    if est:
        m0, v0 = float(q[0]), float(np.exp(q[1]))
        kl = 0.5 * (np.log(tau / v0) + (v0 + m0 * m0) / tau - 1.0)
        new.update(intercept_value=m0, intercept_var=v0, intercept_kl=float(kl))
    return replace(state, family_state=replace(fs, **new))


def default_schedule() -> Schedule:
    """twogroup's schedule with the intercept and mixture M-steps replaced by the
    joint direct maximization (after the effects and the covariate blocks, as in
    twogroup)."""
    s = twogroup.default_schedule()
    return replace(s, after_sweep=(twogroup.update_covariate_blocks_step, update_nuisance_step))


def prep_data(X, p, *, center=True, clip=1e-300):
    """Package (X, p-values). p is clipped into [clip, 1 - 1e-16] (log p and log(1 - p)
    stay finite)."""
    p = np.asarray(p, dtype=float)
    if p.ndim != 1:
        raise ValueError("p must be a 1-D array of p-values")
    if np.any(~np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
        raise ValueError("p-values must be finite and in [0, 1]")
    p = np.clip(p, clip, 1.0 - 1e-16)
    return twogroup.prep_data(X, bhat=jnp.asarray(p), se=jnp.ones_like(jnp.asarray(p)),
                              center=center)


def fit_beta_twogroup_susie(
    X,
    p,
    *,
    form="cdf",  # "cdf" (BUM, Beta(a, 1)), "survival" (Beta(1, lam)), or "mixture"
    lam=None,  # single forms: starting exponent; default 0.5 (cdf) / 2 (survival)
    estimate_lam=True,
    grid=None,  # form="mixture": exponents a_k in (0, 1); default `default_grid()`
    L=5,  # int, or "auto" for greedy forward-selection (grows to max_L)
    max_iter=50,
    response=None,
    prior_variance=1.0,
    nullweight=1.0,
    center=True,
    max_L=None,
    tol_L=1.0,
    stride=1,
    family_state_kwargs=None,
    covariate_blocks=(),  # CovariateBlocks: gene-level covariates in eta, each its own
    # Gaussian factor and prior (as in twogroup.fit_twogroup_susie)
    initial_state=None,  # warm start: seed q from a prior fit (see glm.fit_glm_susie)
):
    """One-call Beta two-group enrichment SuSiE from p-values.

        fit_beta_twogroup_susie(X, p)                    # f1 = Beta(a, 1), a <= 1 (BUM)
        fit_beta_twogroup_susie(X, p, form="mixture")    # f1 = sum_k pi_k Beta(a_k, 1)
        fit_beta_twogroup_susie(X, p, form="survival")   # f1 = Beta(1, lam), lam >= 1

    Returns the fitted GIBSSState: `single_effects[l].alpha` are the gene-set PIPs,
    `twogroup.compute_Ez(state)` the per-gene posterior non-null probabilities,
    `family_state.f1` the fitted alternative (`.lam`, or `.grid`/`.weights`),
    sigmoid(`family_state.intercept_value`) the base non-null fraction. pi and f1 are
    both estimated: the covariate-free
    maximum as the warm start, then the joint maximum at the current effects after
    every sweep."""
    if form == "mixture":
        f1 = BetaMixture(default_grid() if grid is None else tuple(map(float, grid)),
                         estimate_weights=estimate_lam)
    elif form in ("cdf", "survival"):
        if grid is not None:
            raise ValueError("grid applies to form='mixture'")
        f1 = LehmannBeta(
            (0.5 if form == "cdf" else 2.0) if lam is None else lam, form, estimate_lam
        )
    else:
        raise ValueError(f"form must be 'cdf', 'survival' or 'mixture'; got {form!r}")
    greedy = L == "auto"
    L_alloc = (min(20, X.shape[1]) if max_L is None else int(max_L)) if greedy else int(L)
    data = prep_data(X, p, center=center)
    if covariate_blocks:
        family_state_kwargs = {**(family_state_kwargs or {}),
                               "covariate_blocks": tuple(covariate_blocks)}
    state = twogroup.initialize_state(
        data, L=L_alloc, f0=Uniform(), f1=f1,
        response=response, family_state_kwargs=family_state_kwargs,
        prior_variance=prior_variance, nullweight=nullweight,
    )
    # finish the covariate-free warm start (twogroup's 20 EM steps stop on the ridge)
    state = update_nuisance_step(data, state)
    fixed = (family_state_kwargs or {}).get("estimate_prior_variance", True) is False
    state = apply_warm_start(state, initial_state, data, greedy=greedy,
                             fixed_prior_variance=prior_variance if fixed else None)
    sched = default_schedule()
    if greedy:
        return fit_ibss_greedy(data, state, sched, tol_L=tol_L, stride=stride,
                               max_L=L_alloc, max_iter=max_iter)
    return fit_ibss(data, state, sched, max_iter=max_iter)
