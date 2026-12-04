"""Lehmann two-group SuSiE: gene-set enrichment from a ranking alone.

Each gene i is null (z_i = 0) or non-null (z_i = 1), z_i ~ Bernoulli(sigmoid(eta_i)),
eta = b0 + X (sum_l b_l gamma_l): gene-set membership moves a gene's prior odds of
being non-null. The data are a ranking of the genes -- full, top-k, tied, read forward
or in reverse (`grouped_ph`) -- modeled by the latent arrival-time picture of
Plackett-Luce: gene i arrives with hazard e^{theta z_i} lambda0(t), so the non-null
genes follow the Lehmann alternative S1 = S0^b, b = e^theta, of a SHARED null f0 that
is never parameterized. Given the baseline Lambda0 the genes are independent and

    llr_i = log f1 / f0 = theta - (b - 1) Lambda0_i        (an exact arrival)

(censored and tied rows in `grouped_ph.lehmann_llr`), which is all the family needs:
z is integrated out analytically by the two-group marginal (`response.TwoGroupMarginal`)
and the effects are ordinary twogroup SER fits on `llr`. f0's density cancels; only
the baseline enters, so the model is valid for any null distribution of the ranking
statistic -- the Lehmann property the name refers to.

The pieces, and what is fixed:

  1. Baseline: one shared Lambda0, the weighted Breslow / grouped-PH profile at the
     current posterior Ez (`grouped_ph.solve_baseline`, per-row hazard {1, b} with
     probabilities {1 - Ez, Ez}). Refreshed after every sweep by an inner EM in
     Lambda0 (E-step Ez, exact M-step) at fixed eta, run to convergence.
  2. pi (the fraction of non-null genes): FIXED by the user, b0 = logit(pi). A ranking
     carries no information about the overall non-null rate -- pi and theta trade off
     along a ridge -- so b0 is frozen (no intercept EM).
  3. theta: a fixed scalar. User-facing `omega` > 0 means the non-null genes sit at
     the TOP of the list in either direction; theta is omega in fit orientation
     (+omega forward, -omega reverse).

Direction matters: forward makes f1 = Beta(1, b) on the rank quantile under a uniform
f0 (concentrated at the top, light-tailed), reverse makes f1 = Beta(1/b, 1) -- the
BUM-like shape, with a long flat tail into the null bulk.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import glm, twogroup
from .engine import (
    GIBSSState,
    Message,
    Schedule,
    add_message_index_step,
    check_alpha_skl_convergence_step,
    fit_ibss,
    fit_ibss_greedy,
    subtract_message_index_step,
    to_numpy_state_step,
)
from .grouped_ph import (
    Baseline,
    GroupedPHContext,
    bins_from_ranking,
    lehmann_llr,
    lehmann_log_likelihood,
    prepare_grouped_context,
    solve_baseline,
)
from .linear import LinearData, _empty_effect, update_prior_variance_index_step
from .response import Smoothed, TwoGroupMarginal

__all__ = [
    "LehmannData",
    "LehmannFamilyState",
    "compute_Ez",
    "default_schedule",
    "fit_lehmann_twogroup_susie",
    "initialize_state",
    "log_likelihood",
    "prep_data",
    "update_baseline_step",
]

compute_Ez = twogroup.compute_Ez


@dataclass(frozen=True)
class LehmannData(LinearData):
    # X, obs_variance, column_center from LinearData; `y` is a placeholder the family
    # never reads (the response slot is `family_state.llr`).
    grouped: GroupedPHContext | None = None


def prep_data(X, ranking=None, *, bins=None, top_k=None, direction="reverse",
              ties="exact", center=None) -> LehmannData:
    """Package (X, ranking). `ranking` (n,): smaller = higher in the list (rank 1 =
    top; p-values work as is); ties share a block. `top_k` keeps the order of the top
    k genes and pools the rest into an unordered tail. Or pass `bins` (ordered
    partition labels, 0 = top) directly. `direction`: "reverse" (default; reads the
    list bottom-up) or "forward". `ties`: "exact" or "breslow"."""
    if (ranking is None) == (bins is None):
        raise ValueError("Pass exactly one of ranking= or bins=.")
    if bins is None:
        bins = bins_from_ranking(ranking, top_k=top_k)
    elif top_k is not None:
        raise ValueError("top_k applies to ranking=; with bins= put the tail in one block.")
    ctx = prepare_grouped_context(bins, direction, ties)
    n = ctx.bin_of.shape[0]
    if X.shape[0] != n:
        raise ValueError(f"X has {X.shape[0]} rows but the ranking has {n} genes.")
    ld = glm.prep_data(X, jnp.zeros(n), center=center)
    return LehmannData(X=ld.X, y=ld.y, obs_variance=ld.obs_variance,
                       column_center=ld.column_center, grouped=ctx)


@dataclass(frozen=True, slots=True)
class LehmannFamilyState(twogroup.TwoGroupFamilyState):
    """twogroup family state with the Lehmann pieces: `theta` (fit orientation), the
    fitted `baseline` (`grouped_ph.Baseline`), and the inner-EM controls. `llr` is
    `grouped_ph.lehmann_llr(baseline, theta)`; the intercept is frozen at logit(pi)."""

    theta: float = 1.0
    baseline: Any = None
    inner_max_iter: int = 200
    inner_tol: float = 1e-8

    def __post_init__(self):
        twogroup.TwoGroupFamilyState.__post_init__(self)
        if self.estimate_intercept:
            raise ValueError(
                "the Lehmann two-group freezes the intercept at logit(pi): a ranking "
                "carries no information about the non-null fraction."
            )


def _hazard_mixture(theta, ez):
    n = ez.shape[0]
    log_w = jnp.stack([jnp.zeros(n), jnp.full(n, theta)], axis=1)
    prob = jnp.stack([1.0 - ez, ez], axis=1)
    return log_w, prob


@partial(jax.jit, static_argnames=("max_iter",))
def _inner_em(ctx, theta, eta, sd, nodes, wts, llr0, max_iter, tol):
    """Inner EM in the baseline at fixed eta, compiled as one loop. E-step:
    Ez = sum_k wts_k sigmoid(eta + sd nodes_k + llr) (one node with sd = 0 is the
    plug-in; GH nodes average over the message-variance offset, as `compute_Ez` does
    under a Smoothed response). M-step: the grouped-PH profile (exact, the per-row
    hazard mixture is the complete-data likelihood). Stops when max |d llr| < tol."""

    def ez_of(llr):
        return jnp.sum(wts * jax.nn.sigmoid(eta + sd * nodes + llr), axis=0)

    def step(carry):
        llr, _, _, it = carry
        base = solve_baseline(ctx, *_hazard_mixture(theta, ez_of(llr)))
        new = lehmann_llr(ctx, base, theta)
        return new, base, jnp.max(jnp.abs(new - llr)), it + 1

    def cond(carry):
        _, _, delta, it = carry
        return (it < max_iter) & (delta >= tol)

    base0 = solve_baseline(ctx, *_hazard_mixture(theta, ez_of(llr0)))
    init = (lehmann_llr(ctx, base0, theta), base0, jnp.inf, jnp.asarray(1))
    llr, base, delta, it = jax.lax.while_loop(cond, step, init)
    return llr, base, delta, it


def _profile_baseline(data, state):
    fs = state.family_state
    eta = fs.intercept_value + fs.glm_offset + jnp.asarray(state.total_message.mean)
    eta = jnp.broadcast_to(jnp.asarray(eta, dtype=float), (data.grouped.bin_of.shape[0],))
    if isinstance(fs.response, Smoothed):
        ov = glm._offset_var(state, True)
        order = getattr(fs.response.smoother, "order", fs.quadrature_order)
        nodes_np, wts_np = np.polynomial.hermite.hermgauss(order)
        nodes = jnp.asarray(nodes_np)[:, None]
        wts = jnp.asarray(wts_np / np.sqrt(np.pi))[:, None]
        sd = jnp.sqrt(2.0 * jnp.maximum(jnp.asarray(ov), 0.0))
    else:
        nodes, wts, sd = jnp.zeros((1, 1)), jnp.ones((1, 1)), jnp.zeros(())
    llr, base, _, _ = _inner_em(data.grouped, fs.theta, eta, sd, nodes, wts,
                                jnp.asarray(fs.llr), fs.inner_max_iter, fs.inner_tol)
    return replace(state, family_state=replace(fs, llr=llr, baseline=base))


def update_baseline_step(data, state):
    """Refresh the shared baseline (and llr) at the current predictor: the inner EM of
    `_inner_em`, with the same E-step the effects see (`compute_Ez`)."""
    return _profile_baseline(data, state)


def initialize_state(data, L=1, theta=1.0, pi=0.1, response=None,
                     family_state_kwargs=None, prior_variance=1.0):
    """Engine state, warm-started at the covariate-free fit: the baseline profiled by
    the inner EM at eta = logit(pi) for every gene (no effects yet)."""
    if not 0.0 < pi < 1.0:
        raise ValueError(f"pi (the fraction of non-null genes) must be in (0, 1); got {pi}")
    response = TwoGroupMarginal() if response is None else response
    n = data.grouped.bin_of.shape[0]
    p = data.X.shape[1]
    b0 = float(np.log(pi) - np.log1p(-pi))
    base = solve_baseline(data.grouped, *_hazard_mixture(theta, jnp.full(n, pi)))
    kw = {
        "response": response,
        "theta": float(theta),
        "baseline": base,
        "llr": lehmann_llr(data.grouped, base, theta),
        "intercept_value": b0,
        "estimate_intercept": False,
        **({} if family_state_kwargs is None else dict(family_state_kwargs)),
    }
    state = GIBSSState(
        single_effects=[_empty_effect(p, prior_variance) for _ in range(L)],
        total_message=Message(jnp.zeros(n), jnp.zeros(n)),
        family_state=LehmannFamilyState(**kw),
    )
    return update_baseline_step(data, state)


def log_likelihood(data, state):
    """Plug-in log-likelihood of the ranking at the posterior-mean predictor and the
    fitted baseline: sum_i log[(1 - pi_i) f0_i + pi_i f1_i] in the grouped-PH row
    densities (an evaluation diagnostic, not the evidence)."""
    fs = state.family_state
    eta = fs.intercept_value + fs.glm_offset + jnp.asarray(state.total_message.mean)
    base = Baseline(*(jnp.asarray(a) for a in fs.baseline))
    return float(lehmann_log_likelihood(data.grouped, base, fs.theta, eta))


def default_schedule() -> Schedule:
    # The baseline moves with Ez, so it is refreshed after the effects, like
    # twogroup's mixture M-step; there is no intercept step (pi is fixed).
    return Schedule(
        effect_update=(
            subtract_message_index_step,
            twogroup.update_effect_index_step,
            update_prior_variance_index_step,
            add_message_index_step,
        ),
        after_sweep=(update_baseline_step,),
        check_convergence=check_alpha_skl_convergence_step,
        after_fit=(to_numpy_state_step,),
    )


def fit_lehmann_twogroup_susie(
    X,
    ranking=None,
    *,
    bins=None,
    top_k=None,
    direction="reverse",
    omega=1.0,
    pi=0.1,
    ties="exact",
    L=5,  # int, or "auto" for greedy forward-selection (grows to max_L)
    max_iter=50,
    response=None,
    prior_variance=1.0,
    estimate_prior_variance=True,
    center=True,
    max_L=None,
    tol_L=1.0,
    stride=1,
    family_state_kwargs=None,
):
    """One-call Lehmann two-group enrichment SuSiE from a ranking.

        fit_lehmann_twogroup_susie(X, ranking=p_values, omega=1.0, pi=0.1)

    `ranking` (n,): smaller = higher in the list (ranks, p-values, -z, ...); `top_k`
    for a partial list; `bins` for an explicit ordered partition (0 = top).
    `omega` (fixed): log hazard ratio of non-null genes; omega > 0 puts them at the
    top of the list in either `direction`. `pi` (fixed): the fraction of non-null
    genes before covariates, b0 = logit(pi). Returns the fitted GIBSSState:
    `single_effects[l].alpha` are the gene-set PIPs, `compute_Ez(state)` the per-gene
    posterior non-null probabilities, `family_state.baseline` the fitted Lambda0."""
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse'; got {direction!r}")
    theta = float(omega) if direction == "forward" else -float(omega)
    greedy = L == "auto"
    L_alloc = (min(20, X.shape[1]) if max_L is None else int(max_L)) if greedy else int(L)
    data = prep_data(X, ranking, bins=bins, top_k=top_k, direction=direction, ties=ties,
                     center=center)
    kw = {"estimate_prior_variance": bool(estimate_prior_variance),
          **({} if family_state_kwargs is None else dict(family_state_kwargs))}
    state = initialize_state(data, L=L_alloc, theta=theta, pi=pi, response=response,
                             family_state_kwargs=kw, prior_variance=prior_variance)
    if greedy:
        return fit_ibss_greedy(data, state, default_schedule(), tol_L=tol_L,
                               stride=stride, max_L=L_alloc, max_iter=max_iter)
    return fit_ibss(data, state, default_schedule(), max_iter=max_iter)
