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

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse

__all__ = ["CovariateBlock", "block_kl", "block_prior_em", "design_pcs"]


@dataclass(frozen=True)
class CovariateBlock:
    """One covariate block: the spec (`Z`, `name`, prior settings) and, once fit, its
    posterior (`mean`, `cov`) with the per-row summaries the other factors read (`eta` =
    Z mean, `row_var` = diag(Z cov Z')) and its KL against the prior.

    `prior_variance` is a scalar (one tau for the block) or a (k,) vector (one per
    column). `estimate_prior_variance` EM-updates it once per sweep (a scalar estimate
    pools the block's columns, a vector estimate is per column); `max_prior_variance`
    caps the estimate."""

    Z: object
    name: str = "block"
    prior_variance: object = 1.0
    estimate_prior_variance: bool = False
    max_prior_variance: float | None = None
    mean: object = None
    cov: object = None
    eta: object = None
    row_var: object = None
    kl: float = 0.0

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
