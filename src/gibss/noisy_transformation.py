"""Transformation-model SuSiE on noisy observations: yhat_i = y_i + e_i, e_i ~ N(0, se_i^2).

Model. The latent y_i sits on a fixed grid of atoms u_0 < ... < u_{K-1} (the deconvolution
grid), and y_i given eta_i = x_i b follows the transformation model on the step basis:
P(y_i <= u_j | eta_i) = F(theta_j - eta_i), theta (K - 1,) increasing, F one of the four
error laws of `transformation`. The latent level z_i (y_i = u_{z_i}) is a cumulative-link
ordinal regression (proportional odds under the logistic law), and the data likelihood is
the mixture

    p(yhat_i | eta_i) = sum_j w_ij pi_j(eta_i),    w_ij = N(yhat_i; u_j, se_i^2),
                                                   pi_j = F(theta_j - eta) - F(theta_{j-1} - eta).

Row i keeps the atoms within `reach` se_i of yhat_i (its window, at most M atoms); the
others carry likelihood below e^{-reach^2 / 2} of the row's best atom and are dropped.

Two fits of the same model:

  * method="em": mean-field over z. q(z_i) = r_i with r_ij proportional to
    w_ij exp(E_q log pi_j(eta_i)), closed form. Given r, row i is
    sum_j r_ij log pi_j(eta_i), a weighted sum of interval rows at one eta, which every
    law's kernel takes as one row (`response.SoftplusSumRows`, `HazardSumRows`,
    `CensoredNormalSumRows`); the h-step is the weighted step-basis h-step
    (`monotone_spline.maximize_h`, tridiagonal, concave). Every error law and offset law of
    `transformation`. The ELBO is the collapsed one minus sum_i E_q KL(r_i || p(z_i |
    yhat_i, eta_i)).
  * method="collapsed": z summed out, logistic law only. With u = e^eta, the logistic F
    makes p(yhat_i | eta) a rational function of u whose poles are the cuts. Its numerator
    has real negative roots -e^{x_r}: the w_ij are log-concave in j, so the partial-fraction
    coefficients c_q = w_{q-1} - w_q change sign once and one root sits between each pair
    of adjacent poles whose coefficients agree in sign (`_roots`). So

        log p(yhat_i | eta) = log C_i + z_i eta + sum_r A(eta - x_r) - sum_q A(eta - theta_q),

    A = softplus, z_i = 1 when the window misses the first atom (a root at u = 0): a
    `SoftplusSumRows` row on the CF kernel, integrated exactly under every offset law. The
    row is not concave in eta. The h-step maximizes the exact expected log-likelihood by
    L-BFGS-B, the roots differentiated implicitly (their derivative is a weighted average
    of the poles' moves).

  * method="windowed": z summed out, any law. Row i is `g_i(eta) = log sum_m w_im
    pi_m(eta)` itself (a logsumexp over its window's cells), put on the CF kernel by its
    windowed curvature (`windowed_rows`): no roots, no factorization, the exact evidence
    under every offset law. A Gumbel row's exponential tail (the window's top cell's
    rate, when the window stops short of the last atom) is split off as the kernel's
    exposure term without cancellation: each cell carries only its rate past the row's
    smallest. The h-step holds q(b), so the offset law is fixed: each row's law goes on a
    K-node Gauss rule once (`offset_rule`, exact to degree 2K - 1), and L-BFGS-B
    maximizes `sum_ik w_ik log sum_m w_im pi_m(eta_ik)`, K row evaluations per step
    (~75x the windowed objective's speed). The exact objective then checks the step,
    and polishes it if the rule's error shows. (EM on the nodes, r per node, converges
    to the same h but linearly: ~500 rounds at se ~ 1.)

Both fits share the effects (the spectral CF kernel, or the Gaussian-VI kernel for the
normal law), the covariate blocks and the offset laws with `transformation`. Under the
mixture law each step of a sweep (effects, blocks, h, r) is a coordinate ascent on that
method's ELBO, and the fit stops when the ELBO moves by less than `elbo_tolerance`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtri
from scipy.stats import norm

from . import glm
from . import transformation as TM
from . import offset_law as OL
from .cf_spectral import CharFnSpectral
from .covariate_blocks import CovariateBlock
from .engine import (
    GIBSSState,
    Message,
    Schedule,
    add_message_index_step,
    compute_total_skl,
    covariate_blocks_skl,
    fit_ibss,
    subtract_message_index_step,
    to_numpy_state_step,
)
from .linear import _empty_effect
from .mellin import cloglog_cumulant
from .monotone_spline import (
    StepDesign,
    StepTransformation,
    elementwise_terms,
    maximize_h,
)
from .response import (
    GH,
    CensoredNormalSumRows,
    HazardSumRows,
    Smoothed,
    SoftplusSumRows,
    log1mexp,
)
from .offset_rule import offset_rule
from .windowed_rows import WindowedRows

__all__ = [
    "METHODS",
    "NoisyData",
    "NoisyFamilyState",
    "NoisyResponse",
    "collapsed_rows",
    "compute_elbo",
    "direct_loglik",
    "em_rows",
    "fit_noisy_transformation_susie",
    "initialize_state",
    "prep_data",
]

METHODS = ("em", "collapsed", "windowed")

# the windowed h-step: nodes per row of the offset law's Gauss rule (`offset_rule`), and
# rows per autodiff chunk of the exact objective's gradient (the fallback polish)
H_NODES = 7
H_CHUNK = 512
# the windowed rows' Tmax is re-measured after an h-step that moves theta by more than
# this (a smaller move cannot change the rows' spectrum materially)
TMAX_RECHECK = 1e-3
# the windowed rows' Tmax tolerance (nats over all rows), on the measured truncation
# error (`transformation._fit_tmax`): a Gumbel row's cell handovers are sharp in eta, its
# spectrum reaches t ~ 50, and the rigorous bound (which adds |psi|) is ~400x the error
WINDOW_TOL = 1e-4

# atoms within this many se of yhat are kept: the dropped ones are below e^{-24.5}
REACH = 7.0
# the most atoms one row's window may hold
MAX_WINDOW = 64
# the default grid: atoms one median se apart, at most this many
MAX_ATOMS = 400
# the finite bracket of the outer roots, past the outermost pole
_OUTER = 100.0


# ---------------------------------------------------------------- the response


class NoisyResponse(NamedTuple):
    """`yhat` (n,) observed with standard errors `se` (n,) of a latent y on `atoms` (K,).
    Row i's window is atoms j0_i .. j0_i + M - 1; `logw` (n, M) is log N(yhat_i; u_j,
    se_i^2) there and -inf past the window (or past the last atom)."""

    yhat: np.ndarray
    se: np.ndarray
    atoms: np.ndarray
    j0: np.ndarray
    logw: np.ndarray

    @classmethod
    def build(cls, yhat, se, atoms=None, n_atoms=None, reach=REACH,
              max_window=MAX_WINDOW):
        """The windows of `yhat` on `atoms` (default: `default_atoms`). A row with no
        atom within `reach` se keeps its nearest atom."""
        yhat = np.asarray(yhat, dtype=float)
        if yhat.ndim != 1:
            raise ValueError("yhat must be 1-D")
        se = np.broadcast_to(np.asarray(se, dtype=float), yhat.shape).copy()
        if not (np.all(np.isfinite(yhat)) and np.all(np.isfinite(se))):
            raise ValueError("yhat and se must be finite")
        if np.any(se <= 0.0):
            raise ValueError("se must be positive")
        if atoms is None:
            atoms = default_atoms(yhat, se, n_atoms)
        atoms = np.unique(np.asarray(atoms, dtype=float))
        K = atoms.size
        if K < 2:
            raise ValueError("the grid needs at least two atoms")
        lo = np.searchsorted(atoms, yhat - reach * se, side="left")
        hi = np.searchsorted(atoms, yhat + reach * se, side="right")
        near = np.clip(np.searchsorted(atoms, yhat), 1, K - 1)
        near = np.where(np.abs(atoms[near - 1] - yhat) <= np.abs(atoms[near] - yhat),
                        near - 1, near)
        empty = hi <= lo
        lo = np.where(empty, near, lo)
        hi = np.where(empty, near + 1, hi)
        M = int(np.max(hi - lo))
        if M > max_window:
            raise ValueError(
                f"a row's window holds {M} atoms (more than max_window={max_window}): "
                "space the atoms wider (about one median se apart) or raise max_window")
        j = lo[:, None] + np.arange(M)[None, :]
        valid = j < hi[:, None]
        u = atoms[np.minimum(j, K - 1)]
        logw = np.where(valid, norm.logpdf(yhat[:, None], u, se[:, None]), -np.inf)
        return cls(yhat, se, atoms, lo.astype(np.int64), logw)

    @property
    def n(self):
        return self.yhat.shape[0]

    @property
    def window(self):
        return self.logw.shape[1]

    @property
    def cuts(self):
        """The K - 1 cuts between adjacent atoms (their midpoints): theta_k = h there."""
        return 0.5 * (self.atoms[1:] + self.atoms[:-1])


def default_atoms(yhat, se, n_atoms=None):
    """Equally spaced atoms over the range of yhat, one median se apart (at most
    `MAX_ATOMS`), or `n_atoms` of them: finer than the noise buys nothing (the latent y is
    identified only to about se)."""
    a, b = float(np.min(yhat)), float(np.max(yhat))
    if n_atoms is None:
        step = float(np.median(se))
        n_atoms = int(min(MAX_ATOMS, max(2, np.ceil((b - a) / step) + 1)))
    return np.linspace(a, b, int(n_atoms))


# ---------------------------------------------------------------- data


@dataclass(frozen=True)
class NoisyData(TM.TransformationData):
    """`TransformationData` with the noisy response. `design` is the (n M)-row pseudo
    design: row (i, m) is the interval of atom j0_i + m on the step basis."""

    noisy: Any = None
    window: int = 0
    collapsed: Any = None  # `_Slots`, logistic law only

    @property
    def fixed(self):
        """The arrays the rows are built from, as a pytree (`_Fixed`) for jitted code."""
        return _Fixed(self.design, jnp.asarray(self.noisy.logw), self.collapsed)

    def windowed_params(self, error, theta):
        """The windowed noisy rows' params at theta (`NoisyWindowedRows`)."""
        return noisy_params(error, *_ends(self, theta), jnp.asarray(self.noisy.logw),
                            *_masks(self))


class _Fixed(NamedTuple):
    design: Any  # the pseudo-rows' StepDesign
    logw: Any  # (n, M)
    slots: Any  # `_Slots` or None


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


def _slots(noisy):
    n, M = noisy.logw.shape
    K = noisy.atoms.size
    lw = noisy.logw
    w = np.exp(lw - np.max(lw, axis=1, keepdims=True))
    w = np.where(np.isfinite(lw), w, 0.0)
    wp = np.concatenate([np.zeros((n, 1)), w, np.zeros((n, 1))], axis=1)
    c = wp[:, :-1] - wp[:, 1:]  # (n, M + 1), slot q: w_{q-1} - w_q
    k = noisy.j0[:, None] - 1 + np.arange(M + 1)[None, :]
    eff = c != 0.0
    order = np.argsort(~eff, axis=1, kind="stable")  # real slots first, in order
    take = lambda a: np.take_along_axis(a, order, axis=1)  # noqa: E731
    c, k, eff = take(c), take(k), take(eff)
    neg, pos = eff & (k < 0), eff & (k > K - 2)
    kappa = np.sum(np.where(pos, c, 0.0), axis=1)
    pairs = eff[:, :-1] & eff[:, 1:] & (c[:, :-1] * c[:, 1:] > 0.0)
    n_eff = eff.sum(axis=1)
    if np.any(pairs.sum(axis=1) != n_eff - 2):
        raise ValueError("the row weights are not unimodal across the atoms (complex roots)")
    z = (~neg.any(axis=1)).astype(float)
    j = jnp.asarray
    return _Slots(j(np.clip(k, 0, K - 2)), j(neg), j(pos), j(eff), j(np.where(eff, c, 0.0)),
                  j(kappa), j(pairs), j(z))


def _pseudo_design(noisy):
    """The step design of the (n M) pseudo-rows: row (i, m) is atom j = j0_i + m, the
    interval (theta_{j-1}, theta_j], open below for j = 0 and above for j = K - 1. Slots past
    the window read the last atom (their weight is 0)."""
    n, M = noisy.logw.shape
    K = noisy.atoms.size
    j = np.minimum(noisy.j0[:, None] + np.arange(M)[None, :], K - 1)
    has_lo = (j >= 1).astype(float)
    has_hi = (j <= K - 2).astype(float)
    i_lo = np.maximum(j - 1, 0)
    i_hi = np.minimum(j, K - 2)
    a = jnp.asarray
    return StepDesign(a(i_lo.ravel()), a(i_hi.ravel()), a(np.zeros(n * M)),
                      a(has_lo.ravel()), a(has_hi.ravel()))


def prep_data(X, noisy, error, center=None):
    """Package (X, noisy response) for the engine. Gumbel-min fits on -X
    (`transformation.prep_data`)."""
    Xk = -X if error == "gumbel_min" else X
    ld = glm.prep_data(Xk, jnp.zeros(noisy.n), center=center)
    tr = StepTransformation(noisy.cuts)
    return NoisyData(
        X=ld.X, y=ld.y, obs_variance=ld.obs_variance, column_center=ld.column_center,
        transformation=tr, design=_pseudo_design(noisy), noisy=noisy,
        window=noisy.window, collapsed=_slots(noisy) if error == "logistic" else None)


def _fx(data):
    return data.fixed if isinstance(data, NoisyData) else data


def _masks(data):
    fx = _fx(data)
    n, M = fx.logw.shape
    return fx.design.has_lo.reshape(n, M), fx.design.has_hi.reshape(n, M)


def _ends(data, theta):
    fx = _fx(data)
    n, M = fx.logw.shape
    h_lo, h_hi = fx.design.ends(jnp.asarray(theta))
    return h_lo.reshape(n, M), h_hi.reshape(n, M)


# ---------------------------------------------------------------- the pseudo-rows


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


def em_rows(error, h_lo, h_hi, has_lo, has_hi, r):
    """The EM row `sum_m r_im log pi_m(eta)` as one kernel row (the eta-free constants
    left out): `SoftplusSumRows` (logistic), `HazardSumRows` (Gumbel, in the kernel's
    frame, the rate terms summed into one) or `CensoredNormalSumRows` (normal)."""
    if error == "normal":
        return (_cols(h_lo), _cols(h_hi), _cols(has_lo), _cols(has_hi), _cols(r))
    zero = jnp.zeros_like(h_lo)
    if error == "logistic":
        (y, s1, c1, s2, c2), _ = TM.kernel_rows(error, h_lo, h_hi, zero, has_lo, has_hi)
        return (jnp.sum(r * y, axis=1), _cols(r * s1) + _cols(r * s2),
                _cols(c1) + _cols(c2))
    (y, s, c, log_w), has_rate, _ = TM.kernel_rows(error, h_lo, h_hi, zero, has_lo, has_hi)
    live = (has_rate > 0) & (r > 0)
    lw = jnp.where(live, jnp.log(jnp.where(live, r, 1.0)) + jnp.where(live, log_w, 0.0),
                   -jnp.inf)
    return jnp.sum(r * y, axis=1), _cols(r * s), _cols(c), _logsumexp_rows(lw)


def _posterior(logw, E):
    """r_im proportional to w_im exp(E_im) over the window (0 off it)."""
    a = jnp.where(jnp.isfinite(logw), logw + E, -jnp.inf)
    return jnp.exp(a - _logsumexp_rows(a)[:, None])


# ---------------------------------------------------------------- the collapsed rows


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
    each pole, -1 at each root) and its eta-free constant log C (n,), fixed by matching
    `direct_loglik` at one eta per row (the mean of its finite poles). Differentiable in
    theta."""
    sl = _fx(data).slots
    theta = jnp.asarray(theta)
    fin = sl.eff & ~sl.neg & ~sl.pos
    xq = jnp.where(sl.neg, -jnp.inf, jnp.where(sl.pos, jnp.inf, theta[sl.cut]))
    t = _roots(xq, sl.c, sl.kappa, sl.pairs, fin)
    s = jnp.concatenate([fin.astype(theta.dtype), -sl.pairs.astype(theta.dtype)], axis=1)
    cc = jnp.concatenate([jnp.where(fin, -xq, 0.0), jnp.where(sl.pairs, -t, 0.0)], axis=1)
    nf = jnp.maximum(jnp.sum(fin, axis=1), 1)
    eta0 = jnp.sum(jnp.where(fin, xq, 0.0), axis=1) / nf
    form = sl.z * eta0 - jnp.sum(s * jax.nn.softplus(eta0[:, None] + cc), axis=1)
    const = direct_loglik(data, theta, eta0) - form
    return (sl.z, _cols(s), _cols(cc)), const


def _expect_sum(law, y, s, c, m, cumulant="logistic"):
    """`E [y eta - sum_r s_r A(eta + c_r)]` (n,) under the law, eta = m + o."""
    S, C = jnp.stack(s, axis=1), jnp.stack(c, axis=1)
    if law.offset is None:
        EA = jax.nn.softplus(m[:, None] + C)
    else:
        EA = jax.vmap(lambda cc: OL.expect_cumulant(law.offset, m + cc, cumulant),
                      in_axes=1, out_axes=1)(C)
    return y * m - jnp.sum(S * EA, axis=1)


def _collapsed_value(fx, theta, m, law):
    (y, s, c), const = collapsed_rows(fx, theta)
    return jnp.sum(_expect_sum(law, y, s, c, m) + const)


_collapsed_value_and_grad = jax.jit(jax.value_and_grad(_collapsed_value, 1))


# ---------------------------------------------------------------- the windowed rows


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


def _pad_rows(a, k):
    return a if k == 0 else jnp.concatenate([a, jnp.repeat(a[-1:], k, axis=0)], axis=0)


def _law_rows(law, idx):
    """The `HLaw` (with a `WindowLaw` offset) at the rows `idx`."""
    lw = law.offset
    take = (lambda a: a) if lw.phi is None else (lambda a: a[idx])
    off = TM.WindowLaw(take(lw.phi) if lw.phi is not None else None,
                       lw.V[idx] if lw.V is not None else None, lw.tau, lw.wq,
                       lw.centre[idx])
    return TM.HLaw(offset=off, log_kappa=jnp.asarray(law.log_kappa)[idx])


@partial(jax.jit, static_argnames=("row", "error"))
def _chunk_value_grad(row, error, h_lo, h_hi, logw, has_lo, has_hi, m, law):
    """Per row `E g~_i` (n,) and the gradient of their sum in (h_lo, h_hi) (n, M)."""

    def total(a, b):
        v = TM.windowed_rows_expectation(row, noisy_params(error, a, b, logw, has_lo, has_hi),
                                         m, law)
        return jnp.sum(v), v

    (_, v), (ga, gb) = jax.value_and_grad(total, argnums=(0, 1), has_aux=True)(h_lo, h_hi)
    return v, ga, gb


def windowed_value(data, fs, theta, m, law):
    """Per row `E log p(yhat_i | eta_i)` (n,) exactly under `law` (a `WindowLaw` HLaw),
    the windowed rows at theta."""
    return TM.windowed_rows_expectation(fs.response.base,
                                        data.windowed_params(fs.error, theta), m, law)


def _windowed_value_grad(data, fs, theta, m, law):
    """`sum_i E log p(yhat_i | eta_i)` exactly under `law` and its gradient in theta: by
    autodiff in row chunks of `H_CHUNK` (the tape of one chunk at a time)."""
    n = data.noisy.n
    has_lo, has_hi = _masks(data)
    logw = jnp.asarray(data.noisy.logw)
    row = fs.response.base
    theta = jnp.asarray(theta)
    (h_lo, h_hi), back = jax.vjp(lambda th: _ends(data, th), theta)
    total, gls, ghs = 0.0, [], []
    for start in range(0, n, H_CHUNK):
        idx = jnp.arange(start, min(start + H_CHUNK, n))
        keep = idx.shape[0]
        pidx = _pad_rows(idx, H_CHUNK - keep if n > H_CHUNK else 0)
        v, ga, gb = _chunk_value_grad(row, fs.error, h_lo[pidx], h_hi[pidx], logw[pidx],
                                      has_lo[pidx], has_hi[pidx], m[pidx],
                                      _law_rows(law, pidx))
        total += float(jnp.sum(v[:keep]))
        gls.append(ga[:keep])
        ghs.append(gb[:keep])
    (g,) = back((jnp.concatenate(gls, axis=0), jnp.concatenate(ghs, axis=0)))
    return total, np.asarray(g, dtype=float)


def offset_nodes(data, state, K=H_NODES):
    """`(etas, weights)` (n, K): the fit's offset law (`offset_law`) on K Gauss nodes per
    row, eta_ik = m_i + o_ik with E o_i = 0 (the point law: one node at m_i; gaussian:
    Gauss-Hermite on the moment-matched variance; mixture: `offset_rule`, exact to degree
    2K - 1 in o). Fixed while q(b) is, so built once per h-step."""
    fs = state.family_state
    m = jnp.asarray(TM._z(state))
    n = m.shape[0]
    if fs.offset_law == "point":
        return m[:, None], jnp.ones((n, 1))
    if fs.offset_law == "gaussian":
        V = jnp.zeros(n) + jnp.asarray(glm._offset_var(state, True))
        x, w = np.polynomial.hermite.hermgauss(K)
        return (m[:, None] + jnp.sqrt(V)[:, None] * jnp.asarray(np.sqrt(2.0) * x),
                jnp.broadcast_to(jnp.asarray(w / np.sqrt(np.pi)), (n, K)))
    ov = glm._nuisance_var(fs) + glm._blocks_var(fs)
    nodes, w = offset_rule(data.X, TM._effects(state), ov, K,
                           colmean=getattr(data, "column_center", None))
    nodes = nodes - jnp.sum(w * nodes, axis=1, keepdims=True)
    return m[:, None] + nodes, w


@partial(jax.jit, static_argnames=("error",))
def _node_value(error, fx, theta, etas, ws):
    """`sum_ik w_ik log p(yhat_i | eta_ik)` at theta: the collapsed objective on the
    offset law's nodes (`offset_nodes`)."""
    n, K = etas.shape
    h_lo, h_hi = _ends(fx, theta)
    has_lo, has_hi = _masks(fx)
    tile = lambda a: jnp.tile(a, (K, 1))  # noqa: E731
    lp = _log_pi(error, tile(h_lo), tile(h_hi), tile(has_lo), tile(has_hi), etas.T.reshape(-1))
    logw = tile(fx.logw)
    a = jnp.where(jnp.isfinite(logw), logw + lp, -jnp.inf)
    return jnp.sum(ws.T.reshape(-1) * _logsumexp_rows(a))


_node_value_and_grad = jax.jit(jax.value_and_grad(_node_value, argnums=2),
                               static_argnames=("error",))


def _node_h_step(data, fs, etas, ws, floor=1e-8):
    """theta maximizing the collapsed objective on the offset law's nodes by L-BFGS-B
    on (theta_0, increments >= floor), from the current theta; kept only if it rises.
    K evaluations of the row `log sum_m w_m pi_m` per row and step, no spectrum."""
    fx = data.fixed
    th0 = np.asarray(fs.theta, dtype=float)
    K = th0.size
    gam0 = np.concatenate([[th0[0]], np.maximum(np.diff(th0), floor)])

    def f(gam):
        v, g = _node_value_and_grad(fs.error, fx, jnp.asarray(np.cumsum(gam)), etas, ws)
        g = np.asarray(g, dtype=float)
        return -float(v), -np.cumsum(g[::-1])[::-1]

    v0, _ = f(gam0)
    res = minimize(f, gam0, jac=True, method="L-BFGS-B",
                   bounds=[(None, None)] + [(floor, None)] * (K - 1),
                   options={"maxiter": fs.h_maxiter, "ftol": 1e-13, "gtol": 1e-7})
    if not np.isfinite(res.fun) or res.fun > v0:
        return th0, int(res.nit)
    return np.cumsum(res.x), int(res.nit)


def _node_update_h(data, state, exact, polish, tol):
    """The collapsed methods' h-step: the node h-step (`_node_h_step`), checked on the
    exact objective `exact(theta)`; a step that lowers it by more than `tol` (the node
    rule's error can then matter) is polished by `polish(theta) -> (theta, iterations)`
    on the exact objective, and the best of the three thetas kept."""
    fs = state.family_state
    etas, ws = offset_nodes(data, state)
    theta, it = _node_h_step(data, fs, etas, ws)
    f0, f1 = exact(fs.theta), exact(theta)
    if f1 >= f0 - tol:
        return theta, it
    th2, it2 = polish(theta)
    best = max([(f0, np.asarray(fs.theta)), (f1, theta), (exact(th2), th2)],
               key=lambda c: c[0])
    return best[1], it + it2


def _windowed_update_h(data, state, m, law):
    """`_node_update_h` on the windowed rows: exact under the fit's law to their
    truncation tolerance `window_tol`, polished by `_windowed_h_step`."""
    fs = state.family_state

    def exact(th):
        return float(jnp.sum(windowed_value(data, fs, jnp.asarray(th), m, law)))

    def polish(th):
        return _windowed_h_step(data, replace(fs, theta=jnp.asarray(th)), m, law)

    return _node_update_h(data, state, exact, polish, fs.window_tol)


def _collapsed_update_h(data, state, m, law, tol=1e-6):
    """`_node_update_h` on the root form: exact, polished by `_collapsed_h_step`."""
    fs = state.family_state

    def exact(th):
        return float(_collapsed_value(data.fixed, jnp.asarray(th), m, law))

    def polish(th):
        return _collapsed_h_step(data, replace(fs, theta=jnp.asarray(th)), m, law)

    return _node_update_h(data, state, exact, polish, tol)


def _windowed_h_step(data, fs, m, law, floor=1e-8):
    """theta maximizing `sum_i E log p(yhat_i | eta_i)` (exact under `law`; the collapsed
    row is not concave in h) by L-BFGS-B on (theta_0, increments >= floor) from the
    current theta, the gradient exact (`_windowed_value_grad`); kept only if it rises."""
    m = jnp.asarray(m)
    th0 = np.asarray(fs.theta, dtype=float)
    K = th0.size
    gam0 = np.concatenate([[th0[0]], np.maximum(np.diff(th0), floor)])

    def f(gam):
        v, g = _windowed_value_grad(data, fs, np.cumsum(gam), m, law)
        return -v, -np.cumsum(g[::-1])[::-1]

    v0, _ = f(gam0)
    res = minimize(f, gam0, jac=True, method="L-BFGS-B",
                   bounds=[(None, None)] + [(floor, None)] * (K - 1),
                   options={"maxiter": fs.h_maxiter, "ftol": 1e-12, "gtol": 1e-6})
    if not np.isfinite(res.fun) or res.fun > v0:
        return th0, int(res.nit)
    return np.cumsum(res.x), int(res.nit)


# ---------------------------------------------------------------- family state


@dataclass(frozen=True, slots=True)
class NoisyFamilyState(TM.TransformationFamilyState):
    """`TransformationFamilyState` plus the method and, for EM, q(z) (`r`, (n, M))."""

    method: str = "em"
    r: Any = None
    # the null fit at init: EM rounds of (h, r) at eta = 0
    init_rounds: int = 300
    # the approximate laws' stop also wants q(z) still (max |dr|)
    r_tolerance: float = 1e-4
    # the collapsed and windowed h-steps' L-BFGS-B iterations (the cuts past the data
    # are flat directions, which L-BFGS-B creeps along)
    h_maxiter: int = 500


def _response_for(error, offset_law, method="em", window=None, M=1):
    """(response, kernel, route): the windowed noisy rows on the CF kernel (windowed, any
    law); the sum rows on the spectral CF kernel (logistic, Gumbel), or on the
    Gaussian-VI kernel by GH (normal)."""
    if method == "windowed":
        return (Smoothed(_noisy_rows(error, window, M), CharFnSpectral(offset_law=offset_law)),
                None, "windowed")
    if error == "normal":
        if offset_law == "mixture":
            raise ValueError(
                "error='normal' integrates the other effects as one Gaussian (offset_law="
                "'gaussian', the default) or at their mean ('point'): no mixture law")
        if offset_law == "point":
            return CensoredNormalSumRows(), "vi_gh", "vi"
        return (Smoothed(CensoredNormalSumRows(), GH(order=TM.NORMAL_GH_ORDER)), "vi",
                "vi")
    base = SoftplusSumRows() if error == "logistic" else HazardSumRows()
    return Smoothed(base, CharFnSpectral(offset_law=offset_law)), None, "spectral"


def _with(fs, data, theta, r=None):
    """`fs` at theta (and q(z) r for EM), the kernel rows rebuilt."""
    theta = jnp.asarray(theta)
    if fs.method == "windowed":
        return TM._with_h(fs, data, theta)
    if fs.method == "collapsed":
        rows, _ = collapsed_rows(data, theta)
        return replace(fs, theta=theta, rows=rows)
    r = fs.r if r is None else r
    h_lo, h_hi = _ends(data, theta)
    has_lo, has_hi = _masks(data)
    return replace(fs, theta=theta, r=r, rows=em_rows(fs.error, h_lo, h_hi, has_lo, has_hi, r))


# ---------------------------------------------------------------- the h-step


@partial(jax.jit, static_argnums=(0, 1))
def _em_h_terms(error, shape, h_lo, h_hi, m, law, r, has_lo, has_hi):
    n, M = shape

    def fn(a, b):
        E = pseudo_rows(error, a.reshape(n, M), b.reshape(n, M), m, law, has_lo, has_hi)
        return (r * E).reshape(-1)

    return elementwise_terms(fn, h_lo, h_hi)


def _em_h_step(data, fs, m, law):
    """theta maximizing sum_im r_im E log pi_m(eta_i): the weighted step-basis h-step."""
    shape = (data.noisy.n, data.window)
    has_lo, has_hi = _masks(data)
    r = jnp.asarray(fs.r)

    def terms(a, b):
        return _em_h_terms(fs.error, shape, a, b, m, law, r, has_lo, has_hi)

    return maximize_h(data.design, terms, np.asarray(fs.theta), penalty=fs.penalty)


def _em_r(data, fs, theta, m, law):
    h_lo, h_hi = _ends(data, theta)
    has_lo, has_hi = _masks(data)
    E = pseudo_rows(fs.error, h_lo, h_hi, m, law, has_lo, has_hi)
    return _posterior(jnp.asarray(data.noisy.logw), E)


def _collapsed_h_step(data, fs, m, law, floor=1e-8):
    """theta maximizing sum_i E log p(yhat_i | eta_i) (exact under `law`) by L-BFGS-B on
    (theta_0, increments >= floor), from the current theta; kept only if it rises."""
    fx = data.fixed
    th0 = np.asarray(fs.theta, dtype=float)
    K = th0.size
    gam0 = np.concatenate([[th0[0]], np.maximum(np.diff(th0), floor)])

    def f(gam):
        th = jnp.asarray(np.cumsum(gam))
        v, g = _collapsed_value_and_grad(fx, th, m, law)
        g = np.asarray(g, dtype=float)
        return -float(v), -np.cumsum(g[::-1])[::-1]

    v0, _ = f(gam0)
    res = minimize(f, gam0, jac=True, method="L-BFGS-B",
                   bounds=[(None, None)] + [(floor, None)] * (K - 1),
                   options={"maxiter": fs.h_maxiter, "ftol": 1e-10, "gtol": 1e-5})
    if not np.isfinite(res.fun) or res.fun > v0:
        return th0, int(res.nit)
    return np.cumsum(res.x), int(res.nit)


def update_h_step(data, state):
    """The h-step under the fit's offset law (EM: then q(z)), the rows rebuilt."""
    if state.family_state.method == "windowed":
        state = TM._cover_window(data, state)
    fs = state.family_state
    if not fs.estimate_h:
        return state
    m = TM._z(state)
    law = TM.h_law(data, state)
    if fs.method == "windowed":
        theta, it = _windowed_update_h(data, state, m, law)
        moved = float(np.max(np.abs(np.asarray(theta) - np.asarray(fs.theta))))
        fs = _with(fs, data, theta)
        if moved > TMAX_RECHECK:  # the rows' spectrum moves with h only
            fs = TM._fit_tmax(data, fs, m, glm._offset_var(state, True))
        fs = replace(fs, h_iterations=list(fs.h_iterations) + [it])
        return replace(state, family_state=fs)
    if fs.method == "collapsed":
        theta, it = _collapsed_update_h(data, state, m, law)
        fs = _with(fs, data, theta)
    else:
        fit = _em_h_step(data, fs, m, law)
        theta, it = fit.theta, fit.iterations
        fs = _with(fs, data, theta, _em_r(data, fs, theta, m, law))
    fs = replace(fs, h_iterations=list(fs.h_iterations) + [it])
    return replace(state, family_state=fs)


# ---------------------------------------------------------------- the ELBO and the stop


def expected_loglik(data, state, law_kind="mixture"):
    """Per row, the method's bound on E_q log p(yhat_i | eta_i) under `law_kind` (the
    exact mixture law by default; the normal law integrates by GH, its GO law): the
    collapsed row exactly, or EM's sum_m r_im (log w_im + E log pi_m) + H(r_i)."""
    fs = state.family_state
    kind = law_kind if (fs.error != "normal" or fs.method == "windowed") else None
    law = TM.h_law(data, state, kind)
    m = TM._z(state)
    if fs.method == "windowed":
        return windowed_value(data, fs, fs.theta, m, law)
    if fs.method == "collapsed":
        (y, s, c), const = collapsed_rows(data, fs.theta)
        return _expect_sum(law, y, s, c, m) + const
    h_lo, h_hi = _ends(data, fs.theta)
    has_lo, has_hi = _masks(data)
    E = pseudo_rows(fs.error, h_lo, h_hi, m, law, has_lo, has_hi)
    logw = data.fixed.logw
    r = jnp.asarray(fs.r)
    live = r > 0
    val = jnp.where(live, r * (jnp.where(live, logw + E, 0.0)
                               - jnp.log(jnp.where(live, r, 1.0))), 0.0)
    return jnp.sum(val, axis=1)


def compute_elbo(data, state):
    """F = sum_i (the method's expected log-likelihood of yhat_i) - sum KL, every effect
    under its exact Gaussian-mixture law (the GO law for the normal rows). The collapsed
    ELBO bounds log p(yhat | h); EM's is below it by sum_i E_q KL(r_i || p(z_i | yhat_i,
    eta_i)), zero only at the point law."""
    fs = state.family_state
    ll = float(jnp.sum(expected_loglik(data, state)))
    kl = float(sum(float(e.kl) for e in state.single_effects))
    kl += float(sum(float(b.kl) for b in fs.covariate_blocks))
    return ll - kl


def check_convergence_step(data, prev_state, state):
    """Mixture law: the ELBO moves by less than `elbo_tolerance` over a sweep. The
    approximate laws: the effects (full SKL) move by less than `skl_tolerance`, theta by
    less than `h_tolerance` and (EM) r by less than `r_tolerance`."""
    fs = state.family_state
    exact = fs.offset_law == "mixture" and (fs.error != "normal" or fs.method == "windowed")
    if exact or fs.track_elbo:
        fs = TM.rebased_history(data, prev_state, state, compute_elbo, rebuild=_with)
        fs = replace(fs, elbo_history=list(fs.elbo_history) + [compute_elbo(
            data, replace(state, family_state=fs))])
        state = replace(state, family_state=fs)
    if exact:
        hist = fs.elbo_history
        if len(hist) >= 2 and abs(hist[-1] - hist[-2]) < fs.elbo_tolerance:
            return replace(state, converged=True)
        return state
    skl = float(compute_total_skl(state, prev_state) + covariate_blocks_skl(state, prev_state))
    pf = prev_state.family_state
    dh = float(np.max(np.abs(np.asarray(fs.theta) - np.asarray(pf.theta))))
    dr = 0.0 if fs.method != "em" else float(
        np.max(np.abs(np.asarray(fs.r) - np.asarray(pf.r))))
    state = replace(state, family_state=replace(fs, skl_history=list(fs.skl_history) + [skl]))
    if skl < fs.skl_tolerance and dh < fs.h_tolerance and dr < fs.r_tolerance:
        return replace(state, converged=True)
    return state


def default_schedule() -> Schedule:
    return Schedule(
        effect_update=(
            subtract_message_index_step,
            TM.update_effect_index_step,
            add_message_index_step,
        ),
        after_sweep=(TM.update_covariate_blocks_step, update_h_step),
        check_convergence=check_convergence_step,
        after_fit=(to_numpy_state_step,),
    )


# ---------------------------------------------------------------- init and the front door


def _quantile(error, p):
    """F^{-1}(p) for the error law (natural frame)."""
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    if error == "logistic":
        return np.log(p) - np.log1p(-p)
    if error == "gumbel_max":  # F(z) = exp(-e^{-z})
        return -np.log(-np.log(p))
    if error == "gumbel_min":  # F(z) = 1 - exp(-e^z)
        return np.log(-np.log1p(-p))
    return ndtri(p)


def _theta_start(noisy, error):
    """theta at the error law's quantiles of yhat's ECDF at the cuts (h for no noise and
    no covariates), made increasing."""
    n = noisy.n
    p = (np.searchsorted(np.sort(noisy.yhat), noisy.cuts, side="right") + 0.5) / (n + 1.0)
    return np.maximum.accumulate(_quantile(error, p))


def initialize_state(data, error, method="em", L=1, offset_law="mixture",
                     family_state_kwargs=None, prior_variance=1.0):
    """Engine state with h (and q(z)) at the no-covariate fit: EM rounds of (h-step, r)
    at eta = 0 from the ECDF start, then (collapsed) the collapsed h-step from there."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}; got {method!r}")
    if method == "collapsed" and error != "logistic":  # (method="windowed" takes any law)
        raise ValueError(
            "method='collapsed' needs the logistic law (its row factors into softplus "
            "terms); the other laws take method='em'")
    p, n = data.X.shape[1], data.X.shape[0]
    fsk = {} if family_state_kwargs is None else dict(family_state_kwargs)
    window = fsk.pop("window", TM.DEFAULT_WINDOW) if method == "windowed" else None
    response, kernel, route = _response_for(error, offset_law, method, window, data.window)
    kw = {
        "response": response,
        "error": error,
        "route": route,
        "offset_law": offset_law,
        "method": method,
        "intercept": "shared",
        "estimate_intercept": False,
        "intercept_value": 0.0,
        "intercept_var": 0.0,
        **({} if kernel is None else {"kernel": kernel, "prior_variance_method": "profile"}),
        **({"centres": jnp.zeros(n), "window_check": "measured",
            "window_tol": WINDOW_TOL} if method == "windowed" else {}),
        **fsk,
    }
    if error == "gumbel_min":  # eta~ = -eta: the blocks fit on -Z, as the effects on -X
        kw["covariate_blocks"] = tuple(replace(b, Z=-jnp.asarray(b.Z, dtype=jnp.float64))
                                       for b in kw.get("covariate_blocks", ()))
    fs = glm._init_covariate_blocks(
        NoisyFamilyState(**kw, theta=jnp.asarray(_theta_start(data.noisy, error)),
                         transformation=data.transformation), n)
    zero = jnp.zeros(n)
    null = TM.HLaw(offset=TM._point_law(), log_kappa=zero)
    em = replace(fs, method="em")
    em = replace(em, r=_em_r(data, em, em.theta, zero, null))
    # the collapsed methods fit the collapsed h at eta = 0 directly from the ECDF start
    if fs.estimate_h and method == "em":
        for _ in range(fs.init_rounds):
            fit = _em_h_step(data, em, zero, null)
            r = _em_r(data, em, fit.theta, zero, null)
            moved = float(np.max(np.abs(np.asarray(fit.theta) - np.asarray(em.theta))))
            em = replace(em, theta=jnp.asarray(fit.theta), r=r)
            if moved < 1e-7:
                break
    fs = replace(fs, theta=em.theta, r=em.r)
    if method == "collapsed" and fs.estimate_h:  # one node per row: eta = 0
        fs = replace(fs, theta=jnp.asarray(
            _node_h_step(data, fs, zero[:, None], jnp.ones((n, 1)))[0]))
    if method == "windowed":
        fs = TM._fit_tmax(data, _with(replace(fs, r=None), data, fs.theta))
        if fs.estimate_h:  # the collapsed fit at eta = 0 (one node per row: exact)
            th = _node_h_step(data, fs, zero[:, None], jnp.ones((n, 1)))[0]
            fs = TM._fit_tmax(data, _with(fs, data, th))
        fs = replace(fs, window_epoch=0)
    fs = _with(fs, data, fs.theta, fs.r)
    return GIBSSState(
        single_effects=[_empty_effect(p, prior_variance) for _ in range(L)],
        total_message=Message(jnp.zeros(n), jnp.zeros(n)),
        family_state=fs,
    )


def fit_noisy_transformation_susie(
    X,
    yhat,
    se,
    error="logistic",
    method=None,
    L=5,
    atoms=None,
    n_atoms=None,
    reach=REACH,
    max_window=MAX_WINDOW,
    offset_law=None,
    estimate_h=True,
    max_iter=50,
    prior_variance=1.0,
    family_state_kwargs=None,
    center=True,
    covariates=None,
    covariate_blocks=(),
):
    """One-call transformation-model SuSiE on noisy observations yhat = y + N(0, se^2):
    P(y <= u | x) = F(h(u) - x b) with y on a grid of atoms and h a step function on it.

    The latent atom is summed out (exact evidence) by `method="collapsed"` (its roots:
    `error="logistic"` only, and its default) or `method="windowed"` (any `error`, by the
    rows' windowed curvature: the default for "normal" (probit), "gumbel_max" and
    "gumbel_min"). `method="em"` is mean-field over the atom instead: faster per sweep,
    but its Bayes factors and posterior spreads are biased once se is not small next to
    the error scale (see `notes/noisy transformation em vs collapsed.md`). `atoms` sets
    the grid (default: `default_atoms`, one median se apart); row i keeps the atoms
    within `reach` se_i of yhat_i, at most `max_window` of them. `offset_law`,
    `covariates` and `covariate_blocks` are as in `fit_transformation_susie` (default
    "mixture"; "gaussian" for the normal law under EM). A positive effect moves y up.

    `se=None` (or every se 0) fits the exact y = yhat instead:
    `transformation.fit_transformation_susie` on exact rows (a monotone spline h), the
    method, atoms and window arguments unused.

    Returns the fitted GIBSSState: PIPs in `state.single_effects[l].alpha`;
    `state.family_state.theta` is h at the cuts between atoms
    (`state.family_state.transformation.cuts`), `.r` q(z) on each row's window (EM)."""
    error = TM._error_name(error)
    if se is None or not np.any(np.asarray(se) > 0):
        return TM.fit_transformation_susie(
            X, np.asarray(yhat, dtype=float), error=error, L=L, offset_law=offset_law,
            estimate_h=estimate_h, max_iter=max_iter, prior_variance=prior_variance,
            family_state_kwargs=family_state_kwargs, center=center,
            covariates=covariates, covariate_blocks=covariate_blocks)
    if method is None:
        method = "collapsed" if error == "logistic" else "windowed"
    if offset_law is None:
        offset_law = "gaussian" if (error == "normal" and method != "windowed") else "mixture"
    if offset_law not in ("point", "gaussian", "mixture"):
        raise ValueError(f"offset_law must be point, gaussian or mixture; got {offset_law!r}")
    noisy = NoisyResponse.build(yhat, se, atoms=atoms, n_atoms=n_atoms, reach=reach,
                                max_window=max_window)
    data = prep_data(X, noisy, error, center=center)
    blocks = tuple(covariate_blocks)
    if covariates is not None:
        Z = np.asarray(covariates, dtype=float)
        Z = Z[:, None] if Z.ndim == 1 else Z
        blocks = (CovariateBlock(Z, name="covariates",
                                 prior_variance=TM.COVARIATE_PRIOR_VARIANCE),) + blocks
    fsk = {"estimate_h": estimate_h,
           **({"covariate_blocks": blocks} if blocks else {}),
           **(family_state_kwargs or {})}
    state = initialize_state(data, error, method=method, L=int(L), offset_law=offset_law,
                             family_state_kwargs=fsk, prior_variance=prior_variance)
    return fit_ibss(data, state, default_schedule(), max_iter=max_iter)
