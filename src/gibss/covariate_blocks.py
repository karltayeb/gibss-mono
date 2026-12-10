"""Covariate blocks: extra covariate designs, each fit as its own Gaussian factor.

A block is a dense (n, k) design Z_b with coefficients alpha_b ~ N(0, diag(tau_b)) and a
variational factor q(alpha_b) = N(m_b, V_b) (full covariance within the block). Blocks
are mean-field against each other, the shared intercept factor and the single effects:
row i sees block b only through z_i' alpha_b ~ N(z_i' m_b, z_i' V_b z_i), so its mean
rides in eta and its per-row variance in the offset variance, like the random intercept.

Each block has its own prior variance (scalar or per column), its own EM estimate of it
and its own cap. A SuSiE-inf style dense effect X b, b ~ N(0, tau^2 I_p), is the block
Z = U_K S_K (`design_pcs`) with prior tau^2: with the SVD X = U S V', X b = U S (V' b)
and V' b ~ N(0, tau^2 I) again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse

__all__ = ["CovariateBlock", "block_kl", "block_prior_em", "design_pcs",
           "profile_block_variance"]


@dataclass(frozen=True)
class CovariateBlock:
    """One covariate block: the spec (`Z`, `name`, prior settings) and, once fit, its
    posterior (`mean`, `cov`) with the per-row summaries the other factors read (`eta` =
    Z mean, `row_var` = diag(Z cov Z')) and its KL against the prior.

    `prior_variance` is a scalar (one tau for the block) or a (k,) vector (one per
    column). `estimate_prior_variance` re-estimates it once per sweep, by
    `prior_variance_method`: "em" takes one EM step (a scalar estimate pools the block's
    columns, a vector estimate is per column); "profile" (scalar only) solves the EM
    fixed-point equation within the sweep (`profile_block_variance`), re-solving q at each
    trial. EM crawls where the data say little about alpha (a PC block's small singular
    directions), the profile does not. `max_prior_variance` caps the estimate."""

    Z: object
    name: str = "block"
    prior_variance: object = 1.0
    estimate_prior_variance: bool = False
    max_prior_variance: float | None = None
    prior_variance_method: str = "em"
    mean: object = None
    cov: object = None
    eta: object = None
    row_var: object = None
    kl: float = 0.0

    def __post_init__(self):
        if self.prior_variance_method not in ("em", "profile"):
            raise ValueError(
                f"CovariateBlock {self.name!r}: prior_variance_method must be 'em' or "
                f"'profile'; got {self.prior_variance_method!r}.")
        if self.prior_variance_method == "profile" and np.ndim(self.prior_variance) != 0:
            raise ValueError(
                f"CovariateBlock {self.name!r}: prior_variance_method='profile' needs a "
                "scalar prior_variance (one tau for the block); per-column taus take 'em'.")

    @property
    def k(self) -> int:
        return int(np.shape(self.Z)[1])


def block_kl(m, V, tau):
    """KL(N(m, V) || N(0, diag(tau))), tau scalar or (k,)."""
    m, V = jnp.asarray(m), jnp.asarray(V)
    tau = jnp.broadcast_to(jnp.asarray(tau, dtype=m.dtype), m.shape)
    _, logdet = jnp.linalg.slogdet(V)
    return 0.5 * (
        jnp.sum(jnp.diag(V) / tau) + jnp.sum(m**2 / tau) - m.shape[0]
        + jnp.sum(jnp.log(tau)) - logdet
    )


def block_prior_em(m, V, tau, cap=None):
    """EM update of the block prior variance: the posterior second moments, pooled over
    the block when `tau` is a scalar, per column when it is a vector."""
    second = np.asarray(m) ** 2 + np.diag(np.asarray(V))
    new = float(np.mean(second)) if np.ndim(tau) == 0 else second
    if cap is not None:
        new = np.minimum(new, cap)
    return np.maximum(new, 1e-12) if np.ndim(new) else max(new, 1e-12)


def profile_block_variance(solve, tau, k, lo=1e-10, hi=1e4, xtol=1e-3, max_trials=60):
    """The block's scalar prior variance at the EM fixed point, solved within one update:
    the root of h(x) = log(S(tau) / k) - x in x = log tau, `S = |m|^2 + tr V` of the block
    factor `(m, V) = solve(tau, warm)` re-solved at each trial (`warm` the previous
    trial's (m, V), or None). h = 0 is dF/dtau = 0 for F the ELBO profiled over q (the
    envelope theorem: q is optimal at each tau); one EM step is x <- x + h, which crawls
    when h barely moves with x (S tracks tau where the data are weak).

    Only h's SIGN is read, never its size: as tau -> 0 the data stop moving q, S / k ->
    tau and h -> 0 whatever the answer, so a small |h| says nothing. A maximum has h > 0
    below it and h < 0 above it. From `tau` (clipped to [lo, hi]), steps of doubling size
    in h's direction (the first the EM step) until h changes sign, then Illinois to an
    `xtol`-wide bracket in log tau. h of one sign all the way to a bound makes that bound
    the answer: `lo` is the block shrunk off (F rises toward tau = 0), `hi` the cap.
    Returns `(tau, m, V)`, `(m, V)` solved at that tau."""
    xlo, xhi = math.log(lo), math.log(hi)
    trials = [0]

    def h(x, warm):
        trials[0] += 1
        m, V = solve(math.exp(x), warm)
        S = float(jnp.sum(jnp.asarray(m) ** 2) + jnp.trace(jnp.asarray(V))) / k
        return math.log(max(S, 1e-300)) - x, (m, V)

    xa = min(max(math.log(max(float(tau), lo)), xlo), xhi)
    ha, sol_a = h(xa, None)
    if ha == 0.0:
        return math.exp(xa), *sol_a
    up = ha > 0
    step = max(abs(ha), 0.1)
    while True:  # bracket: double the step in h's direction until h changes sign
        xb = min(max(xa + (step if up else -step), xlo), xhi)
        hb, sol_b = h(xb, sol_a)
        if (hb > 0) != up or hb == 0.0:
            break
        if xb in (xlo, xhi) or trials[0] >= max_trials:
            return {xlo: lo, xhi: hi}.get(xb, math.exp(xb)), *sol_b
        xa, ha, sol_a = xb, hb, sol_b
        step *= 2.0
    # Illinois on [xa, xb]: h(xa) has sign `up`, h(xb) the other (or is 0)
    x, sol, side = xb, sol_b, 0
    while hb != 0.0 and abs(xb - xa) > xtol and trials[0] < max_trials:
        x = (xa * hb - xb * ha) / (hb - ha)
        x = min(max(x, min(xa, xb) + 0.01 * abs(xb - xa)), max(xa, xb) - 0.01 * abs(xb - xa))
        hx, sol = h(x, sol)
        if hx == 0.0:
            break
        if (hx > 0) == up:
            xa, ha = x, hx
            hb = 0.5 * hb if side == -1 else hb
            side = -1
        else:
            xb, hb = x, hx
            ha = 0.5 * ha if side == 1 else ha
            side = 1
    return math.exp(x), *sol


def design_pcs(X, rank=None, center=True, rtol=1e-10):
    """`U_K S_K` (n, K) of the (column-centered) design X: the block design of a
    SuSiE-inf style dense effect. Dense X or BCOO (the BCOO Gram is formed with scipy, X is
    never densified). Keeps the top `rank` directions (None = numerical rank)."""
    n, p = X.shape
    sparse = isinstance(X, jsparse.BCOO)
    if sparse:
        import scipy.sparse as sp

        idx = np.asarray(X.indices)
        S = sp.csc_matrix((np.asarray(X.data, dtype=float), (idx[:, 0], idx[:, 1])), shape=(n, p))
        c = np.asarray(S.mean(0)).ravel() if center else np.zeros(p)
        G = (S.T @ S).toarray() - n * np.outer(c, c)
    else:
        Xd = np.asarray(X, dtype=float)
        if center:
            Xd = Xd - Xd.mean(0)
        G = Xd.T @ Xd
    lam, V = np.linalg.eigh(0.5 * (G + G.T))
    lam, V = lam[::-1], V[:, ::-1]
    keep = int(np.sum(lam > rtol * max(lam[0], 0.0)))
    if rank is not None:
        keep = min(keep, int(rank))
    V = V[:, :keep]
    F = (S @ V - (c @ V)[None, :]) if sparse else Xd @ V
    return np.asarray(F)
