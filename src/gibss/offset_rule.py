"""Per-row Gauss quadrature rules for the offset law `o_i = sum_l x_i b_l + N(0, ov_i)`.

With q(b) fixed (the h-step of a transformation model), `E_o g_i(m_i + o_i)` for a
function g with no closed-form expectation is `sum_k w_ik g_i(m_i + o_ik - E o_i)` on a
K-node rule per row, exact for polynomials of degree 2K - 1 in o. The rule is built
once per h-step, and then every evaluation of the objective costs K evaluations of g per
row, where the windowed CF route rebuilds the row's spectrum from hundreds of samples.

Each effect's per-row law is a Gaussian mixture over the features, `sum_j alpha_j
N(x_ij mu_j, x_ij^2 s_j^2)`. Its `top` largest-alpha features are explicit components
(each by K-point Gauss-Hermite); the rest of the alpha mass, a diffuse mixture of small
effects, is the `REST`-node Gauss rule of its exact moments to degree 2 REST (computed
by matmuls with X^k, so a sparse design stays sparse; Golub-Welsch on the standardized
Hankel matrix). The measure is compressed to K
nodes by the Stieltjes procedure (which keeps every moment to degree 2K - 1), and the
effects and the Gaussian part combine by convolution and recompression. So the rule is
exact to degree 2K - 1 whenever each effect's alpha lies in its top features (a strong
effect), and otherwise to degree 2 REST - 1 in the diffuse rest.
"""

from __future__ import annotations

from math import comb

import jax
import jax.numpy as jnp
import jax.experimental.sparse as jsparse
import numpy as np

# features per effect taken as explicit components, and the nodes of the rest's rule
# (exact to degree 2 REST - 1 in the rest's own law)
TOP = 16
REST = 4


def _gh(K):
    x, w = np.polynomial.hermite.hermgauss(K)
    return jnp.asarray(np.sqrt(2.0) * x), jnp.asarray(w / np.sqrt(np.pi))


def stieltjes(x, w, K):
    """K-node Gauss rule `(nodes, weights)` (n, K) of the discrete measures `(x, w)`
    (n, P), `w >= 0`: the orthonormal three-term recurrence on the standardized points,
    then the Jacobi matrix's eigensystem (Golub-Welsch). A measure with fewer than K
    support points gives its points, the other nodes at weight 0."""
    W = jnp.sum(w, axis=1, keepdims=True)
    W = jnp.where(W > 0, W, 1.0)
    w = w / W
    mu = jnp.sum(w * x, axis=1, keepdims=True)
    var = jnp.sum(w * (x - mu) ** 2, axis=1, keepdims=True)
    sd = jnp.sqrt(jnp.where(var > 0, var, 1.0))
    u = (x - mu) / sd
    p_prev = jnp.zeros_like(u)
    p = jnp.ones_like(u)
    beta = jnp.zeros_like(mu)
    a, b = [], []
    for k in range(K):
        ak = jnp.sum(w * u * p * p, axis=1, keepdims=True)
        a.append(ak[:, 0])
        q = (u - ak) * p - beta * p_prev
        nb = jnp.sqrt(jnp.sum(w * q * q, axis=1, keepdims=True))
        ok = nb > 1e-10
        nb = jnp.where(ok, nb, 0.0)
        if k < K - 1:
            b.append(nb[:, 0])
        p_prev, p, beta = p, jnp.where(ok, q / jnp.where(ok, nb, 1.0), 0.0), nb
    J = jax.vmap(jnp.diag)(jnp.stack(a, axis=1))
    if K > 1:
        off = jax.vmap(lambda v: jnp.diag(v, 1))(jnp.stack(b, axis=1))
        J = J + off + jnp.swapaxes(off, 1, 2)
    lam, vec = jnp.linalg.eigh(J)
    return mu + sd * lam, W * vec[:, 0, :] ** 2


def _columns(X, idx, colmean):
    """X[:, idx] (n, J) dense, as the kernel reads it (a sparse design's column means
    taken out)."""
    if isinstance(X, jsparse.BCOO):
        E = jax.nn.one_hot(idx, X.shape[1], dtype=X.dtype).T  # (p, J)
        cols = X @ E
        if colmean is not None:
            cols = cols - jnp.asarray(colmean)[idx][None, :]
        return cols
    return jnp.asarray(X)[:, idx]


def _power_matvec(X, k, v, colmean):
    """`sum_j (x_ij - c_j)^k v_j` (n,), the design as the kernel reads it."""
    if not isinstance(X, jsparse.BCOO):
        return jnp.asarray(X) ** k @ v
    if colmean is None:
        Xk = jsparse.BCOO((X.data ** k, X.indices), shape=X.shape)
        return Xk @ v
    c = jnp.asarray(colmean)
    out = jnp.full(X.shape[0], jnp.sum(v * (-c) ** k))  # r = 0: every entry
    for r in range(1, k + 1):
        coef = float(comb(k, r))
        Xr = jsparse.BCOO((X.data ** r, X.indices), shape=X.shape)
        out = out + coef * (Xr @ (v * (-c) ** (k - r)))
    return out


def _normal_moments(mu, var, kmax):
    """E (mu + s Z)^k, k = 0..kmax, each (p,)."""
    out = [jnp.ones_like(mu), mu]
    for k in range(2, kmax + 1):
        out.append(mu * out[k - 1] + (k - 1) * var * out[k - 2])
    return out


def _two_point(m1, m2, m3):
    """The two-point law (nodes, weights) (n, 2) with raw moments m1, m2, m3 (n,)."""
    v = jnp.maximum(m2 - m1 * m1, 0.0)
    c3 = m3 - 3.0 * m1 * m2 + 2.0 * m1 ** 3
    sd = jnp.sqrt(v)
    g = jnp.where(v > 1e-300, c3 / jnp.where(v > 1e-300, v * sd, 1.0), 0.0)
    r = jnp.sqrt(g * g + 4.0)
    lo, hi = 0.5 * (g - r), 0.5 * (g + r)
    nodes = m1[:, None] + sd[:, None] * jnp.stack([lo, hi], axis=1)
    weights = jnp.stack([hi / (hi - lo), -lo / (hi - lo)], axis=1)
    return nodes, weights


def moment_rule(m, r):
    """The r-node Gauss rule (n, r) of a law given by its raw moments `m` = [m_1 .. m_2r]
    (each (n,), m_0 = 1): standardized central moments, the Hankel matrix's Cholesky
    factor, its Jacobi matrix (Golub-Welsch). Rows whose Hankel matrix is not positive
    definite (fewer than r + 1 support points, or roundoff) take the two-point rule of
    their first three moments, padded with zero weights."""
    mean = m[0]
    raw = [jnp.ones_like(mean)] + list(m)
    # central moments by the binomial transform
    cen = [sum(comb(k, j) * raw[j] * (-mean) ** (k - j) for j in range(k + 1))
           for k in range(2 * r + 1)]
    var = jnp.maximum(cen[2], 0.0)
    sd = jnp.sqrt(jnp.where(var > 1e-300, var, 1.0))
    z = [c / sd ** k for k, c in enumerate(cen)]
    H = jnp.stack([jnp.stack([z[i + j] for j in range(r + 1)], -1) for i in range(r + 1)],
                  -2)
    R = jnp.swapaxes(jnp.linalg.cholesky(H), -1, -2)  # upper: H = R' R
    d = jnp.diagonal(R, axis1=-2, axis2=-1)
    sup = jnp.diagonal(R, offset=1, axis1=-2, axis2=-1)
    ratio = sup / d[:, :-1]
    a = ratio[:, :r] - jnp.concatenate([jnp.zeros_like(ratio[:, :1]), ratio[:, :r - 1]], 1)
    b = d[:, 1:r] / d[:, :r - 1]
    ok = (jnp.all(jnp.isfinite(R.reshape(R.shape[0], -1)), axis=1)
          & jnp.all(d > 1e-7, axis=1) & (var > 1e-300))
    a = jnp.where(ok[:, None], a, 0.0)
    b = jnp.where(ok[:, None], b, 0.0)
    Jm = jax.vmap(jnp.diag)(a)
    if r > 1:
        off = jax.vmap(lambda v: jnp.diag(v, 1))(b)
        Jm = Jm + off + jnp.swapaxes(off, 1, 2)
    lam, vec = jnp.linalg.eigh(Jm)
    nodes = mean[:, None] + sd[:, None] * lam
    weights = vec[:, 0, :] ** 2
    tn, tw = _two_point(m[0], m[1], m[2])
    pad = ((0, 0), (0, r - 2))
    tn, tw = jnp.pad(tn, pad, constant_values=0.0), jnp.pad(tw, pad)
    tn = jnp.where(tw > 0, tn, mean[:, None])
    return (jnp.where(ok[:, None], nodes, tn), jnp.where(ok[:, None], weights, tw))


def effect_rule(X, alpha, mu, var, K, colmean=None, top=TOP):
    """K-node rule (n, K) for one effect's per-row law `x_i b`, b ~ sum_j alpha_j
    N(mu_j, var_j) over the features (module docstring)."""
    alpha, mu, var = (jnp.asarray(a, dtype=float) for a in (alpha, mu, var))
    p = alpha.shape[0]
    J = min(top, p)
    idx = jnp.argsort(-alpha)[:J]
    gx, gw = _gh(K)
    xc = _columns(X, idx, colmean)  # (n, J)
    pts = (xc * mu[idx])[:, :, None] + (jnp.abs(xc) * jnp.sqrt(var[idx]))[:, :, None] * gx
    wts = jnp.broadcast_to(alpha[idx][None, :, None] * gw, pts.shape)
    n = pts.shape[0]
    pts, wts = pts.reshape(n, -1), wts.reshape(n, -1)
    rest = jnp.ones(p, dtype=bool).at[idx].set(False)
    a_rest = jnp.where(rest, alpha, 0.0)
    rho = jnp.sum(a_rest)
    if J < p:
        M = _normal_moments(mu, var, 2 * REST)
        m = [_power_matvec(X, k, a_rest * M[k], colmean) / jnp.where(rho > 0, rho, 1.0)
             for k in range(1, 2 * REST + 1)]
        rn, rw = moment_rule(m, REST)
        pts = jnp.concatenate([pts, rn], axis=1)
        wts = jnp.concatenate([wts, rho * rw], axis=1)
    return stieltjes(pts, wts, K)


def _convolve(a, b, K):
    (xa, wa), (xb, wb) = a, b
    n = xa.shape[0]
    x = (xa[:, :, None] + xb[:, None, :]).reshape(n, -1)
    w = (wa[:, :, None] * wb[:, None, :]).reshape(n, -1)
    return stieltjes(x, w, K)


def offset_rule(X, effects, offset_var, K, colmean=None, top=TOP):
    """K-node rule `(nodes, weights)` (n, K) for `o_i = sum_l x_i b_l + N(0,
    offset_var_i)`, the effects `(alpha, mu, var)` each a mixture over the features (the
    nodes include the effects' means)."""
    n = X.shape[0]
    rule = (jnp.zeros((n, 1)), jnp.ones((n, 1)))
    for alpha, mu, var in effects:
        rule = _convolve(rule, effect_rule(X, alpha, mu, var, K, colmean, top), K)
    ov = jnp.zeros(n) + jnp.asarray(offset_var, dtype=float)
    if bool(jnp.any(ov > 0)):
        gx, gw = _gh(K)
        g = (jnp.sqrt(ov)[:, None] * gx[None, :], jnp.broadcast_to(gw, (n, K)))
        rule = _convolve(rule, g, K)
    if rule[0].shape[1] < K:  # no effects and no Gaussian part: the point law
        rule = (jnp.pad(rule[0], ((0, 0), (0, K - 1))),
                jnp.pad(rule[1], ((0, 0), (0, K - 1))))
    return rule
