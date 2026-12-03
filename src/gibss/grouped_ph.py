"""Proportional hazards observed as an ordered partition: the shared baseline.

A ranking is an ordered partition of the items: blocks 0, 1, ..., K-1 in the order the
fit reads them (the "direction"), each block a set of items whose order among
themselves is unknown. Under the latent-time picture of Plackett-Luce (item i arrives
at an exponential time with rate w_i lambda0(t)), the only thing an item reveals is the
block it arrived in. With a free baseline that puts cumulative hazard dLambda_k on
block k, item i in block k contributes

    exp(-Lambda_{k-1} w_i) * [1 - exp(-dLambda_k w_i)],    Lambda_{k-1} = sum_{j<k} dLambda_j,

which is exact for "arrived in block k, order unknown" (grouped-time PH, Prentice &
Gloeckler). Three row kinds follow from the block an item sits in:

  EVENT     a singleton block (or any block under Breslow ties): an exact arrival.
            Poisson working row, log dLambda_k + eta - e^eta Lambda_k, Lambda_k
            including the block's own jump; Breslow's closed form dLambda_k = d_k / R_k.
  INTERVAL  a block of d >= 2 that is not last (exact ties): the grouped row above.
            dLambda_k solves a 1-D concave profile (vectorized Newton).
  CENSORED  the last block when d >= 2 (exact ties): the profile sends its
            dLambda -> infinity, leaving survival only, exp(-Lambda_{K-2} w_i): it is
            right-censored automatically.

So every case is one model with two inputs, the partition and the direction:
forward top-k = k singletons + a censored tail; reverse top-k = an interval first block
(left-censored, Lambda_{k-1} = 0, a cloglog row) + k singletons; a hit list = two blocks
(cloglog on the first block); tied blocks in a full ranking = interval rows. The last
singleton stays an EVENT row (its Breslow jump 1/w makes it carry no information about
the weights, exactly as in the partial likelihood), which keeps all-singleton input
bit-identical to `cox_poisson`'s Breslow baseline.

The solver takes, per row, a small discrete distribution over the row's hazard --
`log_w` (n, J) and `prob` (n, J) -- and maximizes the expected complete-data loglik in
the dLambda's. Cox passes J = 1 (w = e^eta); the Lehmann two-group passes J = 2
({1, e^theta} with probabilities {1 - Ez, Ez}); a mixture over the Lehmann strength is
a J-point grid with no change here.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .response import cloglog_curv, cloglog_phi, log1mexp

__all__ = [
    "CENSORED",
    "EVENT",
    "INTERVAL",
    "Baseline",
    "GroupedPHContext",
    "bins_from_ranking",
    "grouped_log_likelihood",
    "lehmann_llr",
    "lehmann_log_likelihood",
    "prepare_grouped_context",
    "solve_baseline",
]

EVENT, INTERVAL, CENSORED = 0, 1, 2
_LOG_FLOOR = 1e-30  # log of a zero cumulative hazard (rows before the first event)


class GroupedPHContext(NamedTuple):
    """Static structure of an ordered partition, in FIT order (block 0 arrives first).

    bin_of    (n,) block of each item
    bin_size  (K,) items per block
    bin_kind  (K,) EVENT / INTERVAL / CENSORED
    row_kind  (n,) bin_kind[bin_of]
    fit_time  (n,) float block index in fit order (the event time `cox` contexts use)
    """

    bin_of: jax.Array
    bin_size: jax.Array
    bin_kind: jax.Array
    row_kind: jax.Array
    fit_time: jax.Array

    @property
    def n_bins(self) -> int:
        return int(self.bin_size.shape[0])

    @property
    def has_interval(self) -> bool:
        return bool(np.any(np.asarray(self.bin_kind) == INTERVAL))


class Baseline(NamedTuple):
    """The fitted baseline: per block dLambda_k and its cumulative ends, plus the per-row
    quantities the rows read (the Poisson offset or the interval (offset, rho))."""

    delta: jax.Array  # (K,) dLambda_k (0 for a CENSORED last block)
    cum_start: jax.Array  # (K,) Lambda_{k-1}
    cum_end: jax.Array  # (K,) Lambda_k
    log_offset: jax.Array  # (n,) EVENT: log Lambda_k; INTERVAL: log dLambda_k; CENSORED: log Lambda_{k-1}
    rho: jax.Array  # (n,) INTERVAL: Lambda_{k-1} / dLambda_k; else 0


def bins_from_ranking(ranking, top_k=None):
    """Ordered-partition labels (0 = top of the list) from a ranking.

    `ranking` (n,): smaller = higher in the list (ranks, p-values, -|z|, ...). Equal
    values share a block (order unknown). `top_k`: keep the order of the first `top_k`
    items only; every item with at least `top_k` items strictly ahead of it joins one
    unordered tail block (a tie group straddling the cut is kept whole)."""
    r = np.asarray(ranking)
    if r.ndim != 1:
        raise ValueError("ranking must be a 1-D array")
    _, labels = np.unique(r, return_inverse=True)
    if top_k is None:
        return labels.astype(np.int64)
    top_k = int(top_k)
    if not 0 < top_k < r.shape[0]:
        raise ValueError(f"top_k must be in (0, n); got {top_k} for n = {r.shape[0]}")
    counts = np.bincount(labels)
    ahead = np.concatenate([[0], np.cumsum(counts)[:-1]])  # items strictly ahead of each block
    tail = ahead >= top_k
    first_tail = int(np.argmax(tail)) if tail.any() else counts.shape[0]
    return np.minimum(labels, first_tail).astype(np.int64)


def prepare_grouped_context(bins, direction="forward", ties="exact") -> GroupedPHContext:
    """Context for an ordered partition. `bins` (n,) integer labels in ORIGINAL order
    (0 = top of the list; any increasing labels, they are compressed). `direction`:
    "forward" reads the list top-down (the top arrives first), "reverse" bottom-up.
    `ties`: "exact" (grouped rows for blocks of d >= 2) or "breslow" (every block is
    EVENT rows with Breslow's tied-jump d_k / R_k -- `cox_poisson`'s convention)."""
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse'; got {direction!r}")
    if ties not in ("exact", "breslow"):
        raise ValueError(f"ties must be 'exact' or 'breslow'; got {ties!r}")
    b = np.asarray(bins)
    if b.ndim != 1:
        raise ValueError("bins must be a 1-D array")
    _, b = np.unique(b, return_inverse=True)
    K = int(b.max()) + 1
    fit = b if direction == "forward" else (K - 1 - b)
    size = np.bincount(fit, minlength=K)
    kind = np.full(K, EVENT, dtype=np.int64)
    if ties == "exact":
        multi = size >= 2
        kind[multi] = INTERVAL
        if multi[K - 1]:
            kind[K - 1] = CENSORED
    return GroupedPHContext(
        bin_of=jnp.asarray(fit),
        bin_size=jnp.asarray(size, dtype=float),
        bin_kind=jnp.asarray(kind),
        row_kind=jnp.asarray(kind[fit]),
        fit_time=jnp.asarray(fit, dtype=float),
    )


def _interval_delta(ctx, log_w, prob, risk_after, bin_total, n_newton):
    """dLambda_k for the INTERVAL blocks: the root in u = log dLambda of

        F_k(u) = sum_{i in k} sum_j p_ij phi(dLambda w_ij) - dLambda R_{k+1},

    (the stationarity condition times dLambda; phi(x) = x / (e^x - 1)), decreasing in
    u with F' = -(sum p h(dLambda w) + dLambda R_{k+1}) < 0, so Newton in u converges
    from the equal-weights start dLambda0 = log(R_k / R_{k+1}) / wbar_k (exact when the
    weights in the block are equal). Non-interval blocks get a dummy value."""
    K = ctx.n_bins
    is_int = ctx.bin_kind == INTERVAL
    d = ctx.bin_size
    r_after = jnp.where(is_int, risk_after, 1.0)
    tot = jnp.where(is_int, bin_total, 1.0)
    wbar = tot / jnp.maximum(d, 1.0)
    u0 = jnp.log(jnp.log1p(tot / r_after) / wbar)
    w = jnp.exp(log_w)  # (n, J), already max-shifted by the caller

    def step(_, u):
        dl = jnp.exp(u)[ctx.bin_of][:, None]  # (n, 1)
        x = dl * w
        f_row = jnp.sum(prob * cloglog_phi(x), axis=1)
        h_row = jnp.sum(prob * cloglog_curv(x), axis=1)
        f = jax.ops.segment_sum(f_row, ctx.bin_of, num_segments=K) - jnp.exp(u) * r_after
        fp = -(jax.ops.segment_sum(h_row, ctx.bin_of, num_segments=K) + jnp.exp(u) * r_after)
        return u - jnp.clip(f / fp, -2.0, 2.0)

    u = jax.lax.fori_loop(0, n_newton, step, u0)
    return jnp.where(is_int, jnp.exp(u), 0.0)


@partial(jax.jit, static_argnames=("n_newton",))
def solve_baseline(ctx: GroupedPHContext, log_w, prob=None, n_newton: int = 40) -> Baseline:
    """The profiled baseline at fixed per-row hazard distributions.

    `log_w` (n,) or (n, J): log hazard multipliers; `prob` (n, J): their probabilities
    (default: J = 1, prob 1). Scale-equivariant (dLambda scales as 1/c when every w
    scales by c), so the weights are max-shifted for overflow safety and the shift is
    put back on the log offsets."""
    log_w = jnp.asarray(log_w, dtype=float)
    if log_w.ndim == 1:
        log_w = log_w[:, None]
    prob = jnp.ones_like(log_w) if prob is None else jnp.asarray(prob, dtype=float)
    m = jnp.max(log_w)
    lw = log_w - m
    K = ctx.n_bins
    e_row = jnp.sum(prob * jnp.exp(lw), axis=1)  # expected hazard multiplier per row
    bin_total = jax.ops.segment_sum(e_row, ctx.bin_of, num_segments=K)
    risk = jnp.cumsum(bin_total[::-1])[::-1]  # R_k: rows in blocks >= k
    risk_after = risk - bin_total  # R_{k+1}
    breslow = ctx.bin_size / jnp.maximum(risk, 1e-300)
    interval = _interval_delta(ctx, lw, prob, risk_after, bin_total, n_newton)
    delta = jnp.where(
        ctx.bin_kind == EVENT, breslow, jnp.where(ctx.bin_kind == INTERVAL, interval, 0.0)
    )
    cum_end = jnp.cumsum(delta)
    cum_start = cum_end - delta
    kind = ctx.row_kind
    lam_row = jnp.where(
        kind == EVENT,
        cum_end[ctx.bin_of],
        jnp.where(kind == INTERVAL, delta[ctx.bin_of], cum_start[ctx.bin_of]),
    )
    log_offset = jnp.log(jnp.maximum(lam_row, _LOG_FLOOR)) - m
    rho = jnp.where(
        kind == INTERVAL,
        cum_start[ctx.bin_of] / jnp.maximum(delta[ctx.bin_of], 1e-300),
        0.0,
    )
    # unshift the block quantities so they live on the caller's weight scale
    scale = jnp.exp(-m)
    return Baseline(delta * scale, cum_start * scale, cum_end * scale, log_offset, rho)


def grouped_log_likelihood(ctx: GroupedPHContext, eta, delta):
    """The explicit grouped-PH log-likelihood at hazards e^eta and block increments
    `delta` (K,): sum of the per-row terms in the module docstring (EVENT rows in the
    Poisson working form, log dLambda_k + eta - e^eta Lambda_k). Maximizing it over
    `delta` at fixed eta is what `solve_baseline` does; tests use it to check the
    solver (stationarity) and the GroupedPH row terms (envelope theorem)."""
    eta = jnp.asarray(eta)
    delta = jnp.asarray(delta)
    cum_end = jnp.cumsum(delta)
    cum_start = cum_end - delta
    k = ctx.bin_of
    w = jnp.exp(eta)
    kind = ctx.row_kind
    # untaken branches see safe inputs, so gradients through jnp.where stay finite
    d_ev = jnp.where(kind == EVENT, delta[k], 1.0)
    d_iv = jnp.where(kind == INTERVAL, delta[k], 1.0)
    ev = jnp.log(jnp.maximum(d_ev, 1e-300)) + eta - w * cum_end[k]
    iv = -w * cum_start[k] + log1mexp(w * d_iv)
    ce = -w * cum_start[k]
    return jnp.sum(jnp.where(kind == EVENT, ev, jnp.where(kind == INTERVAL, iv, ce)))


def _lehmann_log_f(ctx, base: Baseline, log_w):
    """Per-row log density of the block observation at hazard multiplier e^{log_w}
    (broadcast over a trailing axis): the same three row kinds as the grouped loglik."""
    k = ctx.bin_of
    lw = jnp.asarray(log_w)
    expand = (lambda a: a[:, None]) if lw.ndim == 2 else (lambda a: a)
    w = jnp.exp(lw)
    dl, cs, ce = expand(base.delta[k]), expand(base.cum_start[k]), expand(base.cum_end[k])
    kind = expand(ctx.row_kind)
    d_ev = jnp.where(kind == EVENT, dl, 1.0)  # safe untaken branches (finite gradients)
    d_iv = jnp.where(kind == INTERVAL, dl, 1.0)
    ev = jnp.log(jnp.maximum(d_ev, 1e-300)) + lw - w * ce
    iv = -w * cs + log1mexp(w * d_iv)
    cn = -w * cs
    return jnp.where(kind == EVENT, ev, jnp.where(kind == INTERVAL, iv, cn))


@jax.jit
def lehmann_llr(ctx: GroupedPHContext, base: Baseline, theta):
    """log f1 / f0 per row for the Lehmann pair S1 = S0^b, b = e^theta (theta in FIT
    orientation), given the shared baseline:

        EVENT     theta - (b - 1) Lambda_k
        INTERVAL  -(b - 1) Lambda_{k-1} + log[(1 - e^{-b dLambda_k}) / (1 - e^{-dLambda_k})]
        CENSORED  -(b - 1) Lambda_{k-1}

    The null density f0 never appears: only the baseline does."""
    zero = jnp.zeros(ctx.bin_of.shape[0])
    return _lehmann_log_f(ctx, base, zero + theta) - _lehmann_log_f(ctx, base, zero)


@jax.jit
def lehmann_log_likelihood(ctx: GroupedPHContext, base: Baseline, theta, eta):
    """The profile objective at the given baseline: sum_i log[(1 - pi_i) f0_i + pi_i f1_i],
    pi_i = sigmoid(eta_i), f_z the grouped-PH row density at hazard e^{theta z}."""
    zero = jnp.zeros(ctx.bin_of.shape[0])
    log_f0 = _lehmann_log_f(ctx, base, zero)
    log_f1 = _lehmann_log_f(ctx, base, zero + theta)
    eta = jnp.asarray(eta)
    mix = jnp.logaddexp(log_f0 - jax.nn.softplus(eta), log_f1 - jax.nn.softplus(-eta))
    return jnp.sum(mix)
