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

`fit_latent_ordinal_susie` is the same model with any weights w_im in place of the
Gaussian ones (the rows live in `latent_rows`).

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
from .latent_rows import (
    NoisyWindowedRows,
    _cols,
    _ends,
    _log_pi,
    _logsumexp_rows,
    _masks,
    _noisy_rows,
    _roots,  # noqa: F401  (read by the tests)
    _slots,
    collapsed_rows,
    direct_loglik,
    latent_rows,
    noisy_params,
    pseudo_rows,
    unimodal,
)
from .linear import _empty_effect
from .monotone_spline import (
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
)
from .offset_rule import offset_rule

__all__ = [
    "METHODS",
    "NoisyData",
    "NoisyFamilyState",
    "NoisyResponse",
    "NoisyWindowedRows",
    "cell_posterior",
    "collapsed_rows",
    "compute_elbo",
    "direct_loglik",
    "em_rows",
    "fit_latent_ordinal_susie",
    "fit_noisy_transformation_susie",
    "initialize_state",
    "prep_data",
    "with_logw",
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
# array sizes are rounded up to these multiples, so data sets of one n share their compiled
# code (every jitted function is specialized to its shapes): the default grid's atom count
# (a slightly finer grid), and the window (padded with dead slots, logw = -inf)
ATOM_BUCKET = 8
WINDOW_BUCKET = 8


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
              max_window=MAX_WINDOW, window_bucket=WINDOW_BUCKET):
        """The windows of `yhat` on `atoms` (default: `default_atoms`). A row with no
        atom within `reach` se keeps its nearest atom. The window size is rounded up to a
        multiple of `window_bucket` (dead slots, logw = -inf); 1 leaves it exact."""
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
        M = -(-M // window_bucket) * window_bucket
        j = lo[:, None] + np.arange(M)[None, :]
        valid = j < hi[:, None]
        u = atoms[np.minimum(j, K - 1)]
        logw = np.where(valid, norm.logpdf(yhat[:, None], u, se[:, None]), -np.inf)
        return cls(yhat, se, atoms, lo.astype(np.int64), logw)

    @classmethod
    def from_logw(cls, logw):
        """K = M ordered groups with any log weights `logw` (n, M), `logw_im = log p(data_i
        | z_i = m)` up to a constant per row: no yhat, se or window (the atoms are the
        group labels 0..M - 1)."""
        logw = np.array(logw, dtype=float)
        if logw.ndim != 2 or logw.shape[1] < 2:
            raise ValueError("logw must be (n, M) with at least two groups")
        if np.any(np.isnan(logw)) or np.any(logw == np.inf):
            raise ValueError("logw must not contain nan or +inf")
        if not np.all(np.isfinite(logw).any(axis=1)):
            raise ValueError("every row of logw needs a finite entry")
        n, M = logw.shape
        return cls(None, None, np.arange(M, dtype=float), np.zeros(n, dtype=np.int64), logw)

    @property
    def n(self):
        return self.logw.shape[0]

    @property
    def window(self):
        return self.logw.shape[1]

    @property
    def cuts(self):
        """The K - 1 cuts between adjacent atoms (their midpoints): theta_k = h there."""
        return 0.5 * (self.atoms[1:] + self.atoms[:-1])


def default_atoms(yhat, se, n_atoms=None):
    """Equally spaced atoms over the range of yhat, about one median se apart (the count
    rounded up to a multiple of `ATOM_BUCKET`, at most `MAX_ATOMS`), or `n_atoms` of them:
    finer than the noise buys nothing (the latent y is identified only to about se)."""
    a, b = float(np.min(yhat)), float(np.max(yhat))
    if n_atoms is None:
        step = float(np.median(se))
        n_atoms = int(max(2, np.ceil((b - a) / step) + 1))
        n_atoms = min(MAX_ATOMS, -(-n_atoms // ATOM_BUCKET) * ATOM_BUCKET)
    return np.linspace(a, b, int(n_atoms))


# ---------------------------------------------------------------- data


@dataclass(frozen=True)
class NoisyData(TM.TransformationData):
    """`TransformationData` with the noisy response. `design` is the (n M)-row pseudo
    design: row (i, m) is the interval of atom j0_i + m on the step basis."""

    noisy: Any = None
    window: int = 0
    fixed: Any = None  # `latent_rows.LatentRows` at the response's own weights

    def rows_at(self, fs):
        """The `LatentRows` at the state's weights (`with_logw`), else the data's own."""
        if getattr(fs, "logw", None) is None:
            return self.fixed
        return self.fixed._replace(logw=jnp.asarray(fs.logw), slots=fs.slots)

    def windowed_params(self, error, theta, fs=None):
        """The windowed noisy rows' params at theta (`NoisyWindowedRows`), at the weights
        of the family state `fs` when given."""
        fx = self.fixed if fs is None else self.rows_at(fs)
        return noisy_params(error, *_ends(fx, theta), fx.logw, *_masks(fx))


def prep_data(X, noisy, error, center=None):
    """Package (X, noisy response) for the engine. Gumbel-min fits on -X
    (`transformation.prep_data`)."""
    Xk = -X if error == "gumbel_min" else X
    ld = glm.prep_data(Xk, jnp.zeros(noisy.n), center=center)
    tr = StepTransformation(noisy.cuts)
    root_form = error == "logistic" and bool(np.all(unimodal(noisy.logw)))
    fx = latent_rows(noisy.logw, noisy.j0, noisy.atoms.size, slots=root_form)
    return NoisyData(
        X=ld.X, y=ld.y, obs_variance=ld.obs_variance, column_center=ld.column_center,
        transformation=tr, design=fx.design, noisy=noisy, window=noisy.window, fixed=fx)


# ---------------------------------------------------------------- the pseudo-rows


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


@partial(jax.jit, static_argnames="cumulant")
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


# ---------------------------------------------------------------- the exact h objective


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
                                        data.windowed_params(fs.error, theta, fs), m, law)


def _windowed_value_grad(data, fs, theta, m, law):
    """`sum_i E log p(yhat_i | eta_i)` exactly under `law` and its gradient in theta: by
    autodiff in row chunks of `H_CHUNK` (the tape of one chunk at a time)."""
    n = data.noisy.n
    fx = data.rows_at(fs)
    has_lo, has_hi = _masks(fx)
    logw = fx.logw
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


def _normal_cell_derivs(a, b, l):
    """d log pi / d(a, b) and the second derivatives for pi = Phi(b) - Phi(a), log pi = `l`
    (the masked ends at +-inf give zero): with p = phi / pi, dl/db = p_b, dl/da = -p_a,
    d2l/db2 = -b p_b - p_b^2, d2l/da2 = a p_a - p_a^2, d2l/da db = p_a p_b."""
    lphi = lambda x: -0.5 * x * x - 0.5 * np.log(2.0 * np.pi)  # noqa: E731
    fa, fb = jnp.isfinite(a), jnp.isfinite(b)
    a0, b0 = jnp.where(fa, a, 0.0), jnp.where(fb, b, 0.0)
    pa = jnp.where(fa, jnp.exp(lphi(a0) - l), 0.0)
    pb = jnp.where(fb, jnp.exp(lphi(b0) - l), 0.0)
    return -pa, pb, a0 * pa - pa * pa, pa * pb, -b0 * pb - pb * pb


def _node_terms(error, fx, theta, etas, ws):
    """The node objective `F = sum_ik w_ik g_ik`, g_ik = log sum_m w_im pi_m(eta_ik), its
    gradient and its exact Hessian in theta. Cell m reads two cuts (lo, hi), so with
    l_m = log pi_m and r_m the posterior over the cells, the row's Hessian is sum_m r_m
    (dl_m dl_m' + d2 l_m), 2 x 2 blocks scattered onto the cuts, less G_ik G_ik' (G_ik =
    dg_ik = sum_m r_m dl_m): one dense (n, K - 1) matrix per node, no autodiff over theta."""
    n, M = fx.logw.shape
    Kc = theta.shape[0]
    h_lo, h_hi = _ends(fx, theta)
    has_lo, has_hi = _masks(fx)
    i_lo = fx.design.i_lo.reshape(n, M)
    i_hi = fx.design.i_hi.reshape(n, M)
    rows = jnp.broadcast_to(jnp.arange(n)[:, None], (n, M))
    live = jnp.isfinite(fx.logw)

    def one(eta, w):
        def lp(a, b):
            return _log_pi(error, a, b, has_lo, has_hi, eta)

        def grads(a, b):  # cells are separable: the gradient of the sum is per cell
            return jax.grad(lambda a, b: jnp.sum(lp(a, b)), argnums=(0, 1))(a, b)

        l = lp(h_lo, h_hi)
        if error == "normal":  # closed form: second-order autodiff through log_ndtr is slow
            da, db, daa, dab, dbb = _normal_cell_derivs(h_lo - eta[:, None],
                                                        h_hi - eta[:, None], l)
            dba = dab
        else:
            (da, db), (daa, dba) = jax.jvp(grads, (h_lo, h_hi), (jnp.ones_like(h_lo),
                                                                jnp.zeros_like(h_hi)))
            _, (dab, dbb) = jax.jvp(grads, (h_lo, h_hi), (jnp.zeros_like(h_lo),
                                                          jnp.ones_like(h_hi)))
        ok = live & jnp.isfinite(l)
        a = jnp.where(ok, fx.logw + l, -jnp.inf)
        g = _logsumexp_rows(a)
        r = jnp.where(ok, jnp.exp(a - g[:, None]), 0.0)
        z = lambda x: jnp.where(ok, x, 0.0)  # noqa: E731
        da, db = z(da) * has_lo, z(db) * has_hi
        daa, dbb = z(daa) * has_lo, z(dbb) * has_hi
        dab = z(0.5 * (dab + dba)) * has_lo * has_hi
        G = (jnp.zeros((n, Kc)).at[rows, i_lo].add(r * da)
             .at[rows, i_hi].add(r * db))
        wr = w[:, None] * r
        H = jnp.zeros((Kc, Kc))
        H = H.at[i_lo, i_lo].add(wr * (da * da + daa))
        H = H.at[i_hi, i_hi].add(wr * (db * db + dbb))
        off = wr * (da * db + dab)
        H = H.at[i_lo, i_hi].add(off).at[i_hi, i_lo].add(off)
        H = H - (G * w[:, None]).T @ G
        return jnp.sum(w * g), G.T @ w, H

    F, grad, H = jax.vmap(one, in_axes=(1, 1))(etas, ws)
    return jnp.sum(F), jnp.sum(grad, axis=0), jnp.sum(H, axis=0)


@partial(jax.jit, static_argnames=("error", "max_iter"))
def _node_newton(error, fx, gam, T, gaps, etas, ws, floor, tol, gtol, max_iter):
    """gamma maximizing the node objective (`_node_terms`) at theta = T gamma by projected
    Newton, each gamma_j with `gaps[j]` kept >= `floor`. Step h: T the cumulative sum and
    gamma = (theta_0, gaps); spline h: T = B C, B the spline basis at the cuts, so the
    coefficients increase. The step optimum is sparse (an NPMLE over the atoms: many cells
    empty, their gaps on the floor), so a gamma_j on the floor whose gradient pushes it
    down is held there and Newton runs on the rest (Bertsekas' projected Newton):
    (lam I - H_free) d = grad_free, gamma <- max(gamma + d, floor), accepted when F rises
    (lam / 4, down to a ridge of 1e-8 |H|), else lam x 8. Stops when the projected
    gradient is below `gtol`, or the least-damped projected step predicts a gain below
    `tol` (nats) or moves F by less than `tol` either way, or after `max_iter`
    iterations. Returns (gamma, F, iterations)."""
    P = gam.shape[0]
    eye = jnp.eye(P)
    # the least damping: an empty end cell's cut is a flat direction (H singular there)
    _ridge = lambda H: 1e-8 * (1.0 + jnp.max(jnp.abs(H)))  # noqa: E731

    def at(gam):
        F, gt, Ht = _node_terms(error, fx, T @ gam, etas, ws)
        return F, T.T @ gt, T.T @ Ht @ T

    def step(gam, g, H, lam):
        held = gaps & (gam <= floor) & (g < 0.0)  # the projection puts them at floor
        free = ~held
        A = jnp.where(free[:, None] & free[None, :], lam * eye - H, eye)
        L = jnp.linalg.cholesky(A)
        d = jax.scipy.linalg.cho_solve((L, True), jnp.where(free, g, 0.0))
        pd = jnp.all(jnp.isfinite(d))
        d = jnp.where(pd & free, d, 0.0)
        gn = jnp.where(gaps, jnp.maximum(gam + d, floor), gam + d)
        return gn, pd, 0.5 * jnp.dot(g, gn - gam), jnp.max(jnp.abs(jnp.where(free, g, 0.0)))

    def trial(s, gn):
        gam, F, g, H, lam, _, it = s
        Fn, g2, H2 = at(gn)
        up = jnp.isfinite(Fn) & (Fn >= F)
        keep = lambda new, old: jnp.where(up, new, old)  # noqa: E731
        # a least-damped step that moves F by less than tol either way: converged (roundoff
        # at the optimum, or an empty cell's cut drifting along a flat direction)
        done = (lam <= _ridge(H)) & (jnp.abs(Fn - F) < tol)
        lam = jnp.where(up, jnp.maximum(lam / 4.0, _ridge(H)), 8.0 * lam)
        return (keep(gn, gam), keep(Fn, F), keep(g2, g), keep(H2, H), lam,
                done | (lam > 1e12), it + 1)

    def body(s):
        gam, F, g, H, lam, _, it = s
        gn, pd, pred, pg = step(gam, g, H, lam)
        # converged, no evaluation: the projected gradient is below gtol (first order: H can
        # be slightly indefinite along a far cut's flat direction), or the least-damped
        # step predicts less than tol
        conv = (pg < gtol) | (pd & (lam <= _ridge(H)) & (pred < tol))
        bad = ~pd  # not positive definite: damp more, nothing to evaluate
        lam_bad = 8.0 * lam
        return jax.lax.cond(
            conv | bad,
            lambda: (gam, F, g, H, jnp.where(bad, lam_bad, lam), conv | (lam_bad > 1e12),
                     it + 1),
            lambda: trial(s, gn))

    F0, g0, H0 = at(gam)
    s = (gam, F0, g0, H0, _ridge(H0), jnp.asarray(False), 0)
    gam, F, _, _, _, _, it = jax.lax.while_loop(
        lambda s: (s[6] < max_iter) & ~s[5], body, s)
    return gam, F, it


def _step_map(Kc):
    """The step h's (T, gaps): theta = cumsum(gamma), gamma = (theta_0, gaps)."""
    return jnp.tril(jnp.ones((Kc, Kc))), jnp.arange(Kc) > 0


def _node_h_step(data, fs, etas, ws, floor=1e-8, tol=1e-9, gtol=1e-7):
    """theta maximizing the collapsed objective on the offset law's nodes (`_node_newton`,
    one compiled call), from the current theta; kept only if it rises. K evaluations of
    the row `log sum_m w_m pi_m` per row and iteration, no spectrum."""
    fx = data.rows_at(fs)
    th0 = jnp.asarray(fs.theta, dtype=jnp.float64)
    T, gaps = _step_map(th0.shape[0])
    gap0 = jnp.diff(th0)  # a gap on the floor to roundoff is on it
    gam0 = jnp.concatenate([th0[:1], jnp.where(gap0 <= floor * (1.0 + 1e-4), floor, gap0)])
    gam, _, it = _node_newton(fs.error, fx, gam0, T, gaps, etas, ws, floor, tol, gtol,
                              fs.h_maxiter)
    return np.asarray(T @ gam), int(it)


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
        return float(_collapsed_value(data.rows_at(fs), jnp.asarray(th), m, law))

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
    # the rows' log weights when they move with the fit (`with_logw`), and the logistic root
    # form's structure at them; None: the data's own
    logw: Any = None
    slots: Any = None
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
        rows, _ = collapsed_rows(data.rows_at(fs), theta)
        return replace(fs, theta=theta, rows=rows)
    r = fs.r if r is None else r
    h_lo, h_hi = _ends(data, theta)
    has_lo, has_hi = _masks(data)
    return replace(fs, theta=theta, r=r, rows=em_rows(fs.error, h_lo, h_hi, has_lo, has_hi, r))


def with_logw(data, state, logw):
    """`state` at new log weights `logw` (n, M), the kernel rows rebuilt: what a step that
    re-estimates the groups' densities returns (a fit never replaces `data`). The effects
    and h stay; EM's q(z) is refreshed. Under method="collapsed" every row must stay
    unimodal across the groups (always true at M = 2)."""
    logw = np.asarray(logw, dtype=float)
    if logw.shape != data.noisy.logw.shape:
        raise ValueError(f"logw must be {data.noisy.logw.shape}; got {logw.shape}")
    fs = state.family_state
    slots = _slots(logw, data.noisy.j0, data.noisy.atoms.size) if fs.method == "collapsed" else None
    fs = replace(fs, logw=jnp.asarray(logw), slots=slots)
    if fs.method == "em":
        r = _em_r(data, fs, fs.theta, TM._z(state), TM.h_law(data, state))
        return replace(state, family_state=_with(fs, data, fs.theta, r))
    fs = _with(fs, data, fs.theta)
    if fs.method == "windowed":
        fs = TM._fit_tmax(data, fs, TM._z(state), glm._offset_var(state, True))
    return replace(state, family_state=fs)


def cell_posterior(data, state, K=H_NODES):
    """`E_q P(z_i = m | data_i, eta_i)` (n, M) with z summed out, under the fit's offset law
    on its K-node rule (`offset_nodes`): the weights of an EM step on the groups' densities
    (at M = 2 the second column is the two-group `compute_Ez`)."""
    fs = state.family_state
    fx = data.rows_at(fs)
    h_lo, h_hi = _ends(fx, fs.theta)
    has_lo, has_hi = _masks(fx)
    etas, ws = offset_nodes(data, state, K)
    return sum(ws[:, k:k + 1] * _posterior(
        fx.logw, _log_pi(fs.error, h_lo, h_hi, has_lo, has_hi, etas[:, k]))
        for k in range(etas.shape[1]))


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
    return _posterior(data.rows_at(fs).logw, E)


def _collapsed_h_step(data, fs, m, law, floor=1e-8):
    """theta maximizing sum_i E log p(yhat_i | eta_i) (exact under `law`) by L-BFGS-B on
    (theta_0, increments >= floor), from the current theta; kept only if it rises."""
    fx = data.rows_at(fs)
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
        (y, s, c), const = collapsed_rows(data.rows_at(fs), fs.theta)
        return _expect_sum(law, y, s, c, m) + const
    h_lo, h_hi = _ends(data, fs.theta)
    has_lo, has_hi = _masks(data)
    E = pseudo_rows(fs.error, h_lo, h_hi, m, law, has_lo, has_hi)
    logw = data.rows_at(fs).logw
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
    no covariates), made increasing; with weights alone (`from_logw`), of the groups'
    shares under a flat prior."""
    n = noisy.n
    if noisy.yhat is None:
        r = np.asarray(_posterior(jnp.asarray(noisy.logw), 0.0))
        return np.maximum.accumulate(_quantile(error, np.cumsum(r.mean(axis=0))[:-1]))
    p = (np.searchsorted(np.sort(noisy.yhat), noisy.cuts, side="right") + 0.5) / (n + 1.0)
    return np.maximum.accumulate(_quantile(error, p))


def initialize_state(data, error, method="em", L=1, offset_law="mixture",
                     family_state_kwargs=None, prior_variance=1.0, theta=None):
    """Engine state with h (and q(z)) at the no-covariate fit: EM rounds of (h-step, r)
    at eta = 0 from the ECDF start (or from the cuts `theta`), then (collapsed) the
    collapsed h-step from there. With `estimate_h=False` h stays at that start."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}; got {method!r}")
    if method == "collapsed" and error != "logistic":  # (method="windowed" takes any law)
        raise ValueError(
            "method='collapsed' needs the logistic law (its row factors into softplus "
            "terms); the other laws take method='em'")
    if method == "collapsed" and data.fixed.slots is None:
        raise ValueError(
            "method='collapsed' needs every row's weights unimodal across the groups (real "
            "roots); method='windowed' takes any weights")
    if theta is None:
        theta = _theta_start(data.noisy, error)
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (data.noisy.atoms.size - 1,) or np.any(np.diff(theta) < 0):
        raise ValueError(f"theta must be {data.noisy.atoms.size - 1} nondecreasing cuts")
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
        NoisyFamilyState(**kw, theta=jnp.asarray(theta),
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
    return _fit(X, noisy, error, method, L, offset_law, estimate_h, max_iter, prior_variance,
                family_state_kwargs, center, covariates, covariate_blocks)


def _fit(X, noisy, error, method, L, offset_law, estimate_h, max_iter, prior_variance,
         family_state_kwargs, center, covariates, covariate_blocks, theta=None):
    data = prep_data(X, noisy, error, center=center)
    if method is None:  # weights the root form cannot take
        method = "collapsed" if data.fixed.slots is not None else "windowed"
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
                             family_state_kwargs=fsk, prior_variance=prior_variance,
                             theta=theta)
    return fit_ibss(data, state, default_schedule(), max_iter=max_iter)


def fit_latent_ordinal_susie(
    X,
    logw,
    error="logistic",
    method=None,
    theta=None,
    L=5,
    offset_law="mixture",
    estimate_h=True,
    max_iter=50,
    prior_variance=1.0,
    family_state_kwargs=None,
    center=True,
    covariates=None,
    covariate_blocks=(),
):
    """SuSiE on a latent ordered group known through weights: z_i in {0, ..., M - 1},
    P(z_i <= m | x_i) = F(theta_m - x_i b), and `logw` (n, M) holds log p(data_i | z_i = m)
    for any densities (up to a constant per row, -inf allowed). z is summed out, as in
    `fit_noisy_transformation_susie`, whose rows are Gaussian weights on a grid.

    `method` defaults to "collapsed" for the logistic law when every row's weights are
    unimodal across the groups (always at M = 2) and to "windowed" otherwise. `theta` (M -
    1,) starts the cuts, or fixes them with `estimate_h=False`. The cuts are the intercept,
    a point estimate; for an intercept with a prior, fix them and add a ones
    `CovariateBlock` (not both: a block and free cuts are confounded). At M = 2 with `logw
    = (log f0, log f1)`, theta fixed at 0 and a ones block at prior variance 9 this is
    `twogroup.fit_twogroup_susie` at fixed f0 and f1.

    The weights stay fixed. To estimate the densities, run `default_schedule()` with a step
    after the sweep that returns `with_logw(data, state, new_logw)` (`cell_posterior` gives
    the EM weights). The free cuts are unpenalized: with estimated densities a group can
    then empty and its cut run off. Returns the fitted GIBSSState."""
    error = TM._error_name(error)
    if offset_law not in ("point", "gaussian", "mixture"):
        raise ValueError(f"offset_law must be point, gaussian or mixture; got {offset_law!r}")
    if theta is None and not estimate_h:
        raise ValueError("estimate_h=False needs the cuts: pass theta")
    return _fit(X, NoisyResponse.from_logw(logw), error, method, L, offset_law, estimate_h,
                max_iter, prior_variance, family_state_kwargs, center, covariates,
                covariate_blocks, theta)
