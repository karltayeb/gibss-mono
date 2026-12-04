"""Beta two-group SuSiE: gene-set enrichment from p-values with a uniform null.

Each gene i is null (z_i = 0) or non-null (z_i = 1), z_i ~ Bernoulli(sigmoid(eta_i)),
eta = b0 + X (sum_l b_l gamma_l), as in `twogroup`. The observation is a p-value
u_i in (0, 1) with

    f0 = Uniform(0, 1)                     (calibrated null p-values)
    f1 = a Lehmann alternative of f0:
      form="survival":  1 - F1 = (1 - F0)^lam   ->  f1 = Beta(1, lam),  lam >= 1
      form="cdf":       F1 = F0^a               ->  f1 = Beta(a, 1),    a <= 1 (BUM)

Both put the non-null mass near u = 0; "survival" is the proportional-hazards form
(Cox / Plackett-Luce read from the top of the list), "cdf" the reverse form (the
beta-uniform mixture of Pounds & Morris). The llr is closed form,

    survival: log lam + (lam - 1) log(1 - u)
    cdf:      log a + (a - 1) log u,

and so is the weighted M-step (`update_nm`), so the family is `twogroup` with a
different f0/f1: p-values ride in the `bhat` slot and `se` is ignored.

One change from twogroup: (b0, lam) are fit by DIRECT maximization of the marginal at
the current effects (a 2-D Newton, `update_nuisance_step`), not by twogroup's one EM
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

from . import glm, twogroup
from .engine import Schedule, fit_ibss, fit_ibss_greedy
from .response import Smoothed

__all__ = [
    "LehmannBeta",
    "Uniform",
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


def _lam_of(phi, form):
    # survival: lam = 1 + e^phi > 1;  cdf: lam = sigmoid(phi) in (0, 1)
    return 1.0 + jnp.exp(phi) if form == "survival" else jax.nn.sigmoid(phi)


def _phi_of(lam, form):
    lam = float(lam)
    if form == "survival":
        return float(np.log(max(lam - 1.0, 1e-8)))
    lam = min(max(lam, 1e-8), 1.0 - 1e-8)
    return float(np.log(lam) - np.log1p(-lam))


def _prior_prob(state, b0_free):
    """p_i(b0) = E sigmoid(b0 + rest_i + o), o ~ N(0, ov) under a Smoothed response
    (GH, the intercept's own variance excluded), the plug-in otherwise."""
    fs = state.family_state
    rest = jnp.asarray(fs.glm_offset + jnp.asarray(state.total_message.mean), dtype=float)
    if not isinstance(fs.response, Smoothed):
        return lambda b0: jax.nn.sigmoid(b0 + rest)
    ov = glm._offset_var(state, include_intercept_var=not b0_free)
    order = getattr(fs.response.smoother, "order", fs.quadrature_order)
    x, w = np.polynomial.hermite.hermgauss(order)
    nodes = jnp.asarray(x)[:, None]
    wts = jnp.asarray(w / np.sqrt(np.pi))[:, None]
    sd = jnp.sqrt(2.0 * jnp.maximum(jnp.asarray(ov), 0.0))
    return lambda b0: jnp.sum(wts * jax.nn.sigmoid(b0 + rest + sd * nodes), axis=0)


def _maximize(obj, q0, free, max_iter=100, tol=1e-10):
    """Damped Newton (backtracking) on a smooth objective over the `free` coordinates;
    falls back to gradient ascent where the Hessian is not negative definite."""
    free = np.asarray(free, dtype=bool)
    q = jnp.asarray(q0, dtype=float)
    val = float(obj(q))
    grad_fn, hess_fn = jax.grad(obj), jax.hessian(obj)
    for _ in range(max_iter):
        g = np.where(free, np.asarray(grad_fn(q)), 0.0)
        if np.max(np.abs(g)) < tol:
            break
        H = np.asarray(hess_fn(q))[np.ix_(free, free)]
        step = np.zeros_like(g)
        try:
            d = np.linalg.solve(-H, g[free])
            ok = float(d @ g[free]) > 0
        except np.linalg.LinAlgError:
            ok = False
        step[free] = d if ok else g[free] / max(1.0, np.abs(g).max())
        t = 1.0
        while t > 1e-8:
            cand = q + t * jnp.asarray(np.clip(step, -5.0, 5.0))
            cv = float(obj(cand))
            if np.isfinite(cv) and cv >= val - 1e-12:
                break
            t *= 0.5
        if t <= 1e-8:
            break
        improved = cv - val
        q, val = cand, cv
        if improved < tol:
            break
    return q


def update_nuisance_step(data, state):
    """Maximize the marginal over (b0, lam) at the current effects (whichever of the
    two are estimated), with ashr's nullweight penalty (nullweight - 1) log pi0 on the
    base null proportion."""
    fs = state.family_state
    f1 = fs.f1
    free = [bool(fs.estimate_intercept), bool(f1.estimate_lam)]
    if not any(free):
        return state
    prior = _prior_prob(state, free[0])
    logt = f1._log_t(data.bhat)
    penalty = fs.nullweight - 1.0

    def obj(q):
        b0, phi = q[0], q[1]
        lam = _lam_of(phi, f1.form)
        log_f1 = jnp.log(lam) + (lam - 1.0) * logt
        pr = prior(b0)
        # log(1 - p + p f1) = log1p(p (f1 - 1)), stable for f1 near 1
        ll = jnp.sum(jnp.log1p(pr * jnp.expm1(log_f1)))
        return ll + penalty * jax.nn.log_sigmoid(-b0)

    q = _maximize(obj, [fs.intercept_value, _phi_of(f1.lam, f1.form)], free)
    b0, lam = float(q[0]), float(_lam_of(q[1], f1.form))
    f1 = replace(f1, lam=lam)
    llr = twogroup._llr(fs.f0, f1, data)
    pr = prior(b0)
    v0 = 1.0 / max(float(jnp.sum(pr * (1.0 - pr))), 1e-8)
    new = {"f1": f1, "llr": llr}
    if free[0]:
        new.update(intercept_value=b0, intercept_var=v0)
    return replace(state, family_state=replace(fs, **new))


def default_schedule() -> Schedule:
    """twogroup's schedule with the intercept and mixture M-steps replaced by the
    joint direct maximization (after the effects, as in twogroup)."""
    s = twogroup.default_schedule()
    return replace(s, after_sweep=(update_nuisance_step,))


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
    form="survival",
    lam=None,  # starting Lehmann exponent; default 2 (survival) / 0.5 (cdf)
    estimate_lam=True,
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
):
    """One-call Beta two-group enrichment SuSiE from p-values.

        fit_beta_twogroup_susie(X, p)                  # f1 = Beta(1, lam), lam >= 1
        fit_beta_twogroup_susie(X, p, form="cdf")      # f1 = Beta(a, 1), a <= 1 (BUM)

    Returns the fitted GIBSSState: `single_effects[l].alpha` are the gene-set PIPs,
    `twogroup.compute_Ez(state)` the per-gene posterior non-null probabilities,
    `family_state.f1.lam` the fitted exponent, sigmoid(`family_state.intercept_value`)
    the base non-null fraction. pi and lam are both estimated: the covariate-free
    maximum as the warm start, then the joint maximum at the current effects after
    every sweep."""
    if lam is None:
        lam = 2.0 if form == "survival" else 0.5
    greedy = L == "auto"
    L_alloc = (min(20, X.shape[1]) if max_L is None else int(max_L)) if greedy else int(L)
    data = prep_data(X, p, center=center)
    state = twogroup.initialize_state(
        data, L=L_alloc, f0=Uniform(), f1=LehmannBeta(lam, form, estimate_lam),
        response=response, family_state_kwargs=family_state_kwargs,
        prior_variance=prior_variance, nullweight=nullweight,
    )
    # finish the covariate-free warm start (twogroup's 20 EM steps stop on the ridge)
    state = update_nuisance_step(data, state)
    sched = default_schedule()
    if greedy:
        return fit_ibss_greedy(data, state, sched, tol_L=tol_L, stride=stride,
                               max_L=L_alloc, max_iter=max_iter)
    return fit_ibss(data, state, sched, max_iter=max_iter)
