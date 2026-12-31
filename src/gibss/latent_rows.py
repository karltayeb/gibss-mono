"""Rows of a latent ordered group: `g_i(eta) = log sum_m w_im pi_m(eta)`, any weights.

Row i belongs to one of K ordered groups, z_i = m with probability pi_m(eta_i) =
F(theta_m - eta_i) - F(theta_{m-1} - eta_i) (F an error law of `transformation`), and enters
only through its log weights `logw_im = log p(data_i | z_i = m)`, up to a constant per row.
The noisy transformation model is the case of Gaussian weights on a grid of atoms; two
groups with one cut at 0 and `logw = (log f0, log f1)` is the two-group marginal
A(eta + llr) - A(eta).

Two exact forms of the row, z summed out:

  * `collapsed_rows` (logistic F): a sum of softplus terms at the cuts and at the roots of
    the mixture's numerator. The roots are real when the row's weights are unimodal across
    the groups (`unimodal`): every row at M = 2, every Gaussian-noise row.
  * `NoisyWindowedRows` (any F, any weights): the row by its windowed curvature
    (`windowed_rows`).

`direct_loglik` is the row itself, the reference both reproduce.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import transformation as TM
from .mellin import cloglog_cumulant
from .monotone_spline import StepDesign
from .response import log1mexp
from .windowed_rows import WindowedRows

__all__ = [
    "LatentRows",
    "NoisyWindowedRows",
    "collapsed_rows",
    "direct_loglik",
    "latent_rows",
    "noisy_params",
    "pseudo_rows",
    "unimodal",
]

# the finite bracket of the outer roots, past the outermost pole
_OUTER = 100.0
# a root farther than this past the cuts takes its logistic limit (`collapsed_rows`; the
# two-group row's `TwoGroupMarginal.llr_cut`)
ROOT_CUT = 40.0


class LatentRows(NamedTuple):
    """The arrays the rows are built from, a pytree for jitted code: `design`, the (n M)
    pseudo-rows' `StepDesign` (row (i, m) is group m of row i's window as an interval of the
    cuts); `logw` (n, M), the groups' log weights, -inf off the window; `slots`, the
    logistic root form's fixed structure (`_Slots`) or None. The functions here take one of
    these or a data object whose `fixed` is one."""

    design: Any
    logw: Any
    slots: Any = None


def latent_rows(logw, j0=None, n_groups=None, slots=True):
    """`LatentRows` for the log weights `logw` (n, M) of groups j0_i .. j0_i + M - 1 out of
    `n_groups` ordered ones (default: every row carries all M groups). `slots=False` leaves
    out the logistic root form (the windowed and EM rows do not read it)."""
    logw = np.asarray(logw, dtype=float)
    n, M = logw.shape
    j0 = np.zeros(n, dtype=np.int64) if j0 is None else np.asarray(j0)
    K = M if n_groups is None else int(n_groups)
    return LatentRows(_pseudo_design(j0, M, K), jnp.asarray(logw),
                      _slots(logw, j0, K) if slots else None)


class _Slots(NamedTuple):
    """The collapsed rows' fixed structure (it depends on the weights only). Per row, the
    cut slots q = 0..M (cut index j0 - 1 + q), compacted to the ones with a nonzero
    coefficient c_q = w_{q-1} - w_q (the poles of p): `cut` the cut index (clipped),
    `neg` / `pos` for the cuts at -inf (below the first atom) / +inf (past the last),
    `eff` for a real slot, `c` the coefficient (w scaled to max 1), `pairs` (n, M) for an
    adjacent pair of real slots with coefficients of one sign (a root between), `z` 1 when
    no slot is at -inf (a root at u = 0)."""

    cut: Any
    neg: Any
    pos: Any
    eff: Any
    c: Any
    kappa: Any
    pairs: Any
    z: Any


def unimodal(logw):
    """Whether each row's weights rise then fall across the groups (n,): the condition for
    the logistic root form (`_slots`). Always true at M = 2, and for Gaussian noise."""
    lw = np.asarray(logw, dtype=float)
    w = np.exp(lw - np.max(lw, axis=1, keepdims=True))
    d = np.sign(np.diff(w, axis=1))
    fell = np.cumsum(d < 0, axis=1) > 0
    return ~np.any(fell & (d > 0), axis=1)


def _slots(lw, j0, K):
    n, M = lw.shape
    w = np.exp(lw - np.max(lw, axis=1, keepdims=True))
    w = np.where(np.isfinite(lw), w, 0.0)
    wp = np.concatenate([np.zeros((n, 1)), w, np.zeros((n, 1))], axis=1)
    c = wp[:, :-1] - wp[:, 1:]  # (n, M + 1), slot q: w_{q-1} - w_q
    k = j0[:, None] - 1 + np.arange(M + 1)[None, :]
    eff = c != 0.0
    order = np.argsort(~eff, axis=1, kind="stable")  # real slots first, in order
    take = lambda a: np.take_along_axis(a, order, axis=1)  # noqa: E731
    c, k, eff = take(c), take(k), take(eff)
    neg, pos = eff & (k < 0), eff & (k > K - 2)
    kappa = np.sum(np.where(pos, c, 0.0), axis=1)
    pairs = eff[:, :-1] & eff[:, 1:] & (c[:, :-1] * c[:, 1:] > 0.0)
    n_eff = eff.sum(axis=1)
    if np.any(pairs.sum(axis=1) != n_eff - 2):
        raise ValueError("the row weights are not unimodal across the atoms (complex roots): "
                         "method='windowed' takes any weights")
    z = (~neg.any(axis=1)).astype(float)
    j = jnp.asarray
    return _Slots(j(np.clip(k, 0, K - 2)), j(neg), j(pos), j(eff), j(np.where(eff, c, 0.0)),
                  j(kappa), j(pairs), j(z))


def _pseudo_design(j0, M, K):
    """The step design of the (n M) pseudo-rows: row (i, m) is atom j = j0_i + m, the
    interval (theta_{j-1}, theta_j], open below for j = 0 and above for j = K - 1. Slots past
    the window read the last atom (their weight is 0)."""
    n = j0.shape[0]
    j = np.minimum(j0[:, None] + np.arange(M)[None, :], K - 1)
    has_lo = (j >= 1).astype(float)
    has_hi = (j <= K - 2).astype(float)
    i_lo = np.maximum(j - 1, 0)
    i_hi = np.minimum(j, K - 2)
    a = jnp.asarray
    return StepDesign(a(i_lo.ravel()), a(i_hi.ravel()), a(np.zeros(n * M)),
                      a(has_lo.ravel()), a(has_hi.ravel()))


def _fx(data):
    return data if isinstance(data, LatentRows) else data.fixed


def _masks(data):
    fx = _fx(data)
    n, M = fx.logw.shape
    return fx.design.has_lo.reshape(n, M), fx.design.has_hi.reshape(n, M)


def _ends(data, theta):
    fx = _fx(data)
    n, M = fx.logw.shape
    h_lo, h_hi = fx.design.ends(jnp.asarray(theta))
    return h_lo.reshape(n, M), h_hi.reshape(n, M)


@partial(jax.jit, static_argnums=0)
def pseudo_rows(error, h_lo, h_hi, m, law, has_lo, has_hi):
    """`E log pi_j(eta_i)` (n, M) for each row's window atoms, eta_i = m_i + o_i under the
    `transformation.HLaw` `law` (`transformation.expected_rows` per window slot)."""
    zero = jnp.zeros(m.shape)

    def one(a, b, lo, hi):
        return TM.expected_rows(error, a, b, m, law, zero, lo, hi)

    return jax.vmap(one, in_axes=(1, 1, 1, 1), out_axes=1)(h_lo, h_hi, has_lo, has_hi)


def _cols(a):
    return tuple(a[:, k] for k in range(a.shape[1]))


def _logsumexp_rows(a):
    top = jnp.max(a, axis=1)
    safe = jnp.where(jnp.isfinite(top), top, 0.0)
    s = jnp.sum(jnp.exp(a - safe[:, None]), axis=1)
    return jnp.where(jnp.isfinite(top), safe + jnp.log(s), -jnp.inf)


@jax.custom_jvp
def _roots(x, c, kappa, pairs, fin):
    """The roots of g(t) = kappa + sum_q c_q / (1 - e^{t - x_q}) (the finite poles x_q,
    `fin`), one between each adjacent pair of slots in `pairs` (n, Q - 1), by bisection:
    just right of pole q, g has the sign of -c_q, just left of pole q + 1 that of
    c_{q + 1}; the outer intervals (a pole at -inf or +inf) are bracketed `_OUTER` past
    the finite pole. 0 where `pairs` is False."""
    lo, hi = x[:, :-1], x[:, 1:]
    lo = jnp.where(jnp.isfinite(lo), lo, hi - _OUTER)
    hi = jnp.where(jnp.isfinite(hi), hi, lo + _OUTER)
    ok = pairs & jnp.isfinite(lo) & jnp.isfinite(hi)
    lo, hi = jnp.where(ok, lo, 0.0), jnp.where(ok, hi, 1.0)
    s_lo = -jnp.sign(c[:, :-1])
    xf = jnp.where(fin, x, 0.0)
    cf = jnp.where(fin, c, 0.0)

    def g(t):  # (n, R)
        d = t[:, :, None] - xf[:, None, :]
        term = jnp.where(fin[:, None, :], -cf[:, None, :] / jnp.expm1(d), 0.0)
        return kappa[:, None] + jnp.sum(term, axis=2)

    def body(_, b):
        a, e = b
        mid = 0.5 * (a + e)
        same = jnp.sign(g(mid)) == s_lo
        return jnp.where(same, mid, a), jnp.where(same, e, mid)

    a, e = jax.lax.fori_loop(0, 110, body, (lo, hi))
    return jnp.where(ok, 0.5 * (a + e), 0.0)


@_roots.defjvp
def _roots_jvp(primals, tangents):
    """Implicit derivative in the poles: g(t_r; x) = 0 gives dt_r = sum_q a_rq dx_q /
    sum_q a_rq, a_rq = c_q e^{d} / (1 - e^{d})^2 = c_q / (4 sinh^2(d / 2)), d = t_r - x_q
    (the other arguments are constants of the fit)."""
    x, c, kappa, pairs, fin = primals
    dx = tangents[0]
    t = _roots(x, c, kappa, pairs, fin)
    d = t[:, :, None] - jnp.where(fin, x, 0.0)[:, None, :]
    use = fin[:, None, :] & pairs[:, :, None]
    sh = jnp.sinh(0.5 * jnp.where(use, d, 1.0))
    # a root on its pole to roundoff (an atom of weight ~1e-10) moves with that pole: floor
    # |sinh| so its weight is finite and dominant instead of inf / inf
    sh = jnp.where(jnp.abs(sh) < 1e-150, 1e-150, sh)
    a = jnp.where(use, c[:, None, :] / (4.0 * sh * sh), 0.0)
    den = jnp.sum(a, axis=2)
    W = a / jnp.where(den != 0.0, den, 1.0)[:, :, None]
    dt = jnp.einsum("nrq,nq->nr", W, jnp.where(fin, dx, 0.0))
    return t, jnp.where(pairs, dt, 0.0)


def _log_pi(error, h_lo, h_hi, has_lo, has_hi, eta):
    """log pi_m(eta) (n, M) at a point eta (n,) (`transformation.expected_rows` at sd 0)."""
    law = TM.HLaw(offset=TM._point_law(), log_kappa=jnp.zeros(eta.shape))
    return pseudo_rows(error, h_lo, h_hi, eta, law, has_lo, has_hi)


def direct_loglik(data, theta, eta, error="logistic"):
    """`log p(yhat_i | eta_i) = log sum_m w_im pi_m(eta_i)` (n,) directly (any law, in
    the kernel's frame for Gumbel-min): the reference the collapsed rows reproduce."""
    h_lo, h_hi = _ends(data, theta)
    has_lo, has_hi = _masks(data)
    lp = _log_pi(error, h_lo, h_hi, has_lo, has_hi, jnp.asarray(eta, dtype=float))
    logw = _fx(data).logw
    a = jnp.where(jnp.isfinite(logw), logw + lp, -jnp.inf)
    return _logsumexp_rows(a)


def collapsed_rows(data, theta):
    """`(aux, const)`: the collapsed logistic row as `SoftplusSumRows` aux (y = z; +1 at
    each pole, -1 at each root, a root past `ROOT_CUT` at its limit) and its eta-free constant log C (n,), fixed by matching
    `direct_loglik` at one eta per row (the mean of its finite poles). Differentiable in
    theta."""
    return _collapsed_rows(_fx(data), jnp.asarray(theta))


@jax.jit
def _collapsed_rows(fx, theta):
    sl = fx.slots
    theta = jnp.asarray(theta)
    fin = sl.eff & ~sl.neg & ~sl.pos
    xq = jnp.where(sl.neg, -jnp.inf, jnp.where(sl.pos, jnp.inf, theta[sl.cut]))
    t = _roots(xq, sl.c, sl.kappa, sl.pairs, fin)
    # a root far out is at its logistic limit, which keeps the kernel's grid from reaching
    # out to it: A(eta - t) = 0 far right, eta - t far left (the slope joins z, the
    # constant is in log C)
    far = ROOT_CUT + jnp.max(jnp.where(fin, jnp.abs(xq), 0.0), axis=1, keepdims=True)
    near = sl.pairs & (jnp.abs(t) <= far)
    z = sl.z + jnp.sum(sl.pairs & (t < -far), axis=1)
    s = jnp.concatenate([fin.astype(theta.dtype), -near.astype(theta.dtype)], axis=1)
    cc = jnp.concatenate([jnp.where(fin, -xq, 0.0), jnp.where(near, -t, 0.0)], axis=1)
    nf = jnp.maximum(jnp.sum(fin, axis=1), 1)
    eta0 = jnp.sum(jnp.where(fin, xq, 0.0), axis=1) / nf
    form = z * eta0 - jnp.sum(s * jax.nn.softplus(eta0[:, None] + cc), axis=1)
    const = direct_loglik(fx, theta, eta0) - form
    return (z, _cols(s), _cols(cc)), const


def noisy_params(error, h_lo, h_hi, logw, has_lo, has_hi):
    """The windowed noisy rows' params (`NoisyWindowedRows`), each leaf (n,): the window's
    log weights (M), then each slot's cell params in the kernel's frame
    (`transformation.windowed_params` of the cell's interval, M times)."""
    zero = jnp.zeros_like(h_lo)
    cells = TM.windowed_params(error, h_lo, h_hi, zero, has_lo, has_hi)  # leaves (n, M)
    M = logw.shape[1]
    return _cols(logw) + tuple(leaf[:, m] for m in range(M) for leaf in cells)


@dataclass(frozen=True)
class NoisyWindowedRows(WindowedRows):
    """The collapsed noisy row `log sum_m w_m pi_m(eta)` over a window of M cells under
    `error`, as windowed rows (`windowed_rows`). params = `noisy_params`. Under the Gumbel
    laws the row's exposure term is its smallest live cell rate (the cell that dominates
    as eta grows), and each cell keeps only its rate past it, `e^{eta + log w_m} (1 -
    e^{lr - log w_m})`, so the windowed remainder never carries the e^eta growth; no
    exposure term when a live cell has no rate (the window holds the open top cell)."""

    error: str = "logistic"
    M: int = 1
    # a Gumbel row's cell handovers keep spectrum to Tmax: tapered (`WindowedRows.taper`)
    taper_from = 0.75

    def _split(self, params):
        """(log w, cell params): each (..., M), the cells on a trailing axis, so a cell's
        terms trace once whatever M."""
        M = self.M
        lw, rest = params[:M], params[M:]
        P = len(rest) // M
        stack = lambda leaves: jnp.stack(jnp.broadcast_arrays(*leaves), axis=-1)  # noqa: E731
        return stack(lw), tuple(stack(rest[k::P]) for k in range(P))

    def _gumbel(self):
        return self.error in ("gumbel_min", "gumbel_max")

    def log_rate(self, params):
        if not self._gumbel():
            return None
        lw, cells = self._split(params)
        live = jnp.isfinite(lw)
        logr = cells[3]
        lr = jnp.min(jnp.where(live, logr, jnp.inf), axis=-1)
        norate = jnp.any(live & ~jnp.isfinite(logr), axis=-1)
        return jnp.where(norate, -jnp.inf, lr)

    def _cells(self, params, z):
        """Per cell (..., M): live, log w, and the cell's (l, l', l'') in z, closed form
        (the Gumbel cells net of the row's exposure term)."""
        lw, cells = self._split(params)
        z = jnp.asarray(z)[..., None]
        live = jnp.isfinite(lw)
        if self._gumbel():
            y, s, c, logr, const = cells
            lr = self.log_rate(params)[..., None]
            split = jnp.isfinite(lr)
            G0, G1, G2 = cloglog_cumulant(z + c)
            has = live & jnp.isfinite(logr)
            # the rate past the row's exposure: all of it with no exposure term, none on
            # the dominant cell, else e^{logr} (1 - e^{lr - logr})
            gap = jnp.where(has & split, logr - lr, 1.0)
            past = has & (~split | (gap > 0.0))
            lrem = (jnp.where(has, logr, 0.0)
                    + jnp.where(split, log1mexp(jnp.where(gap > 0.0, gap, 1.0)), 0.0))
            rate = jnp.where(past, jnp.exp(jnp.where(past, z + lrem, 0.0)), 0.0)
            ell = (y * z - s * G0 + const - rate, y - s * G1 - rate, -s * G2 - rate)
        else:
            ell = TM._windowed_row(self.error, self.window).derivs(cells, z)
        return live, lw, ell

    def derivs(self, params, z):
        """`(g, g', g'')` closed form from the cells': g = logsumexp(log w + l), g' =
        sum r l', g'' = sum r (l'' + l'^2) - g'^2, r the posterior over the cells."""
        live, lw, (l0, l1, l2) = self._cells(params, z)
        terms = jnp.where(live, jnp.where(live, lw, 0.0) + l0, -jnp.inf)
        g = jax.scipy.special.logsumexp(terms, axis=-1)
        # a cell of zero width (tied cuts) has l = -inf and l' = 0 / 0: weight 0
        ok = live & jnp.isfinite(l0)
        r = jnp.where(ok, jnp.exp(terms - g[..., None]), 0.0)
        l1 = jnp.where(ok, l1, 0.0)
        g1 = jnp.sum(r * l1, axis=-1)
        g2 = jnp.sum(r * (jnp.where(ok, l2, 0.0) + l1 * l1), axis=-1) - g1 * g1
        return g, g1, g2

    def loglik(self, params, z):
        live, lw, (l0, _, _) = self._cells(params, z)
        terms = jnp.where(live, jnp.where(live, lw, 0.0) + l0, -jnp.inf)
        return jax.scipy.special.logsumexp(terms, axis=-1)


def _noisy_rows(error, window, M):
    return NoisyWindowedRows(window, error=error, M=M)


def _cell_logpi(error, h_lo, h_hi, has_lo, has_hi, eta):
    """log pi_m(eta_i) (n, M), each cell whole (the Gumbel rates included)."""
    zero = jnp.zeros_like(h_lo)
    params = TM.windowed_params(error, h_lo, h_hi, zero, has_lo, has_hi)
    base = TM._windowed_row(error, TM.DEFAULT_WINDOW)
    return base.terms(eta[:, None] + zero, (params,))[0]
