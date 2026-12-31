"""Linear transformation-model SuSiE: h(Y) = eta + eps, eta = X b, h a monotone spline.

Model: P(Y_i <= y | x_i) = F(h(y) - eta_i), eps ~ F one of

  * "logistic" (proportional odds),
  * "gumbel_min" (proportional hazards; e^h is the cumulative baseline hazard, and the log
    hazard ratio of x is -b),
  * "gumbel_max" (proportional hazards of -Y: reverse-time proportional hazards),
  * "normal" (censored normal regression on the h scale; probit for binary rows).

Rows are exact, left-, right- or interval-censored (`monotone_spline.CensoredResponse`,
Y_i in (L_i, R_i]). A positive effect moves Y up. There is no intercept: h absorbs it.
h(y) = s(g(y)) with g the rank map of y into [0, 1] and s a monotone B-spline
(`monotone_spline.Transformation`), or h free at each cut (`StepTransformation`, ordinal
data); its coefficients theta are a plug-in, the h-step's maximum of the ELBO.

The logistic and Gumbel rows are linear in eta plus shifted cumulants plus an eta-free
constant, so their effect updates are the existing kernels on per-row aux built from
(h_L, h_R):

  * logistic: `response.SoftplusRows` on the logistic CF kernel (`cf_spectral`),
    y eta - s1 A(eta + c1) - s2 A(eta + c2). An exact row is `(1, 0, -, 2, -h)`.
  * Gumbel: `response.HazardRows` on the Mellin kernel, y eta - s G(eta + c) - e^{eta +
    log w}. Gumbel-min runs in eta~ = -eta on the negated design, eta~ = (-X) b, so the
    effects come out on X unchanged: its rows are Gumbel-max rows at (L, R) -> (-h_R,
    -h_L). When no row has a G term (exact rows plus right-censored ones
    for PH, exact plus left-censored for reverse PH) every row is y eta - e^{eta + log w},
    Poisson regression with offset log w (Aitkin and Clayton), and the effects run on the
    Poisson kernels instead: no Fourier grid at all.
  * normal: `windowed_rows.NormalWindowedRows` on the CF kernel. The normal rows'
    curvature does not decay (log Phi is quadratic in its tail), so they enter through
    their windowed curvature, which agrees with the row wherever eta has mass (the window
    follows eta's reach, `_cover_window`, and Tmax is measured, `_fit_tmax`), with every
    offset law and every design collapse: `route="windowed"`, the normal law's default.
    `route="vi"` keeps the older path: `response.CensoredNormalRows` on the Gaussian-VI
    kernel by GH over the Gaussian offset (no mixture law there).
  * any law on `route="windowed"`: the logistic and Gumbel rows windowed the same way
    (`windowed_rows`), the Gumbel rows' exponential tail as the kernel's exposure term.
    The same model as their default routes, for checks and as the path for rows with no
    closed form.

Approximations, named:

  1. b per feature: Gaussian VI (the spectral kernel's q(b) = N(m, s^2) per feature, or the
     Poisson kernel's), the evidence a lower bound.
  2. Across effects: `offset_law` ("point" gIBSS, "gaussian" gIBSS-GO, "mixture" CAVI in
     Q2, the default), in the effects and the h-step alike.
  3. h: a plug-in (no q(theta)), the coordinate maximum of the expected log-likelihood
     under the fit's offset law after each sweep (`update_h_step`), by projected Newton
     (`monotone_spline.maximize_h`). The rows' expectations are exact under every law:
     E A(c + o) and E G(c + o) by the CF identity on the kernel's grid
     (`CharFnSpectral.sigmoid_law`, `cumulant=`), E e^o by the offset's MGF, the
     windowed normal rows by their curvature against the law's CF (`WindowLaw`).
  4. Convergence (`check_convergence_step`): under the mixture law, the exact ELBO
     (`compute_elbo`, the exact rows' log h' included) moving less than `elbo_tolerance`
     over a sweep; under the approximate laws, the effects and h moving less than
     `skl_tolerance` and `h_tolerance`.
  5. Init: h at the no-covariate MLE.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.experimental.sparse as jsparse
import jax.numpy as jnp
import numpy as np

from . import glm
from . import offset_law as OL
from .cf_spectral import (
    CharFnSpectral,
    Reference,
    _row_bucket,
    ladder_ntau,
    take_matrix_rows,
)
from .covariate_blocks import CovariateBlock
from .engine import (
    GIBSSState,
    Message,
    Schedule,
    add_message_index_step,
    apply_warm_start,
    compute_total_skl,
    covariate_blocks_skl,
    fit_ibss,
    fit_ibss_greedy,
    replace_effect_in_gibss_state,
    subtract_message_index_step,
    to_numpy_state_step,
)
from .linear import LinearData, _empty_effect, update_prior_variance_index_step
from .monotone_spline import (
    CensoredResponse,
    StepTransformation,
    Transformation,
    elementwise_terms,
    maximize_h,
)
from .poisson_offset import PoissonLogNormalOffset, log_kappa_dense, log_kappa_sparse
from .response import (
    GH,
    Bernoulli,
    CensoredNormalRows,
    HazardRows,
    LogNormal,
    Poisson,
    Smoothed,
    SoftplusRows,
    log1mexp,
)
from .windowed_rows import (
    GumbelWindowedRows,
    LogisticWindowedRows,
    NormalWindowedRows,
    Window,
    expectation_weights,
    gaussian_cf,
    windowed_expectation,
)

__all__ = [
    "ERRORS",
    "TransformationData",
    "TransformationFamilyState",
    "compute_elbo",
    "default_schedule",
    "expected_rows",
    "fit_transformation_susie",
    "gumbel_rows",
    "h_law",
    "initialize_state",
    "kernel_rows",
    "logistic_rows",
    "predict_h",
    "prep_data",
    "update_h_step",
    "windowed_params",
    "windowed_rows_expectation",
]

ERRORS = ("logistic", "gumbel_min", "gumbel_max", "normal")
ALIASES = {
    "probit": "normal",
    "proportional_odds": "logistic",
    "proportional_hazards": "gumbel_min",
    "reverse_proportional_hazards": "gumbel_max",
}


def _error_name(error):
    e = ALIASES.get(error, error)
    if e not in ERRORS:
        raise ValueError(f"unknown error {error!r}; one of {ERRORS} or {sorted(ALIASES)}")
    return e


# ---------------------------------------------------------------- rows from h


def logistic_rows(lo, hi, exact, has_lo, has_hi):
    """`((y, s1, c1, s2, c2), const)`: the logistic rows (`SoftplusRows`) at h_L = lo, h_R
    = hi (exact rows read lo), and each row's eta-free constant (the exact rows' log h'
    left out). With A(x) = x + A(-x) every A(h - eta) becomes A(eta - h):

        left      -A(eta - h_R)
        right     eta - h_L - A(eta - h_L)
        interval  eta - h_L - A(eta - h_R) - A(eta - h_L) + log(1 - e^{h_L - h_R})
        exact     eta - h - 2 A(eta - h)
    """
    ex = exact > 0
    iv = (has_lo > 0) & (has_hi > 0) & ~ex
    y = has_lo
    s1 = has_hi * (1.0 - exact)
    s2 = has_lo * (1.0 + exact)
    c1 = jnp.where(has_hi > 0, -hi, 0.0)
    c2 = jnp.where(has_lo > 0, -lo, 0.0)
    gap = log1mexp(jnp.where(iv, hi - lo, 1.0))
    const = jnp.where(has_lo > 0, -lo, 0.0) + jnp.where(iv, gap, 0.0)
    return (y, s1, c1, s2, c2), const


def gumbel_rows(lo, hi, exact, has_lo, has_hi):
    """`((y, s, c, log_w), has_rate, const)`: the Gumbel-max rows (`HazardRows`, F(z) =
    exp(-e^{-z})) at h_L = lo, h_R = hi, with `log_w = -inf` where `has_rate` is 0:

        exact     eta - h - e^{eta - h}                            (1, 0, -, -h)
        right     log(1 - exp(-e^{eta - h_L}))                      (1, 1, -h_L, -)
        left      -e^{eta - h_R}                                   (0, 0, -, -h_R)
        interval  -e^{eta - h_R} + log(1 - exp(-D e^eta)),         (1, 1, log D, -h_R)
                  D = e^{-h_L} - e^{-h_R}

    using log(1 - exp(-e^z)) = z - G(z); the constants are -h, -h_L, 0 and log D."""
    ex = exact > 0
    right = (has_lo > 0) & (has_hi <= 0)
    left = (has_lo <= 0) & (has_hi > 0)
    iv = (has_lo > 0) & (has_hi > 0) & ~ex
    log_d = -lo + log1mexp(jnp.where(iv, hi - lo, 1.0))
    y = (ex | right | iv).astype(lo.dtype)
    s = (right | iv).astype(lo.dtype)
    c = jnp.where(right, -lo, jnp.where(iv, log_d, 0.0))
    has_rate = (ex | left | iv).astype(lo.dtype)
    lw = jnp.where(ex, -lo, jnp.where(left | iv, -hi, 0.0))
    const = jnp.where(ex | right, -lo, jnp.where(iv, log_d, 0.0))
    log_w = jnp.where(has_rate > 0, lw, -jnp.inf)
    return (y, s, c, log_w), has_rate, const


def kernel_rows(error, h_lo, h_hi, exact, has_lo, has_hi):
    """The rows in the kernel's frame: logistic as is; Gumbel-max as is; Gumbel-min in eta~
    = -eta, which maps F_min(h - eta) onto F_max at (-h_R) - eta~ and (-h_L) - eta~, so its
    rows are the Gumbel-max rows at (L, R) -> (-h_R, -h_L), the masks swapped."""
    if error == "logistic":
        return logistic_rows(h_lo, h_hi, exact, has_lo, has_hi)
    if error == "normal":  # `CensoredNormalRows`: the bounds themselves, no constant
        return (h_lo, h_hi, exact, has_lo, has_hi), jnp.zeros_like(h_lo)
    if error == "gumbel_min":
        return gumbel_rows(-h_hi, -h_lo, exact, has_hi, has_lo)
    return gumbel_rows(h_lo, h_hi, exact, has_lo, has_hi)


def _flip(error, design):
    """The (has_lo, has_hi) masks in the kernel's frame: Gumbel-min swaps the ends
    (`kernel_rows`)."""
    if error == "gumbel_min":
        return design.has_hi, design.has_lo
    return design.has_lo, design.has_hi


# ---------------------------------------------------------------- the law over eta


class HLaw(NamedTuple):
    """The offset law the h-step and the ELBO average the rows with: `offset`, a
    `offset_law.OffsetLaw` for the rows' cumulant (GH form with one node at the point law,
    else the CF form on the kernel's grid), or None when no row has a cumulant; and
    `log_kappa` (n,), log E e^{o_i}, for the Gumbel rows' rate term. `rows` (k,) or None:
    the rows `offset` covers (`TransformationData.cf_rows`), None for every row."""

    offset: Any
    log_kappa: Any
    rows: Any = None


class WindowLaw(NamedTuple):
    """The offset law for the windowed rows (`windowed_rows`): the zero-mean CF `phi`
    (n, ntau) of o_i on the grid `(tau, wq)` and its variance `V` (n,), or `phi` None for
    the point law; `centre` (n,), the rows' window centres. The exposure term's log-MGF
    rides in `HLaw.log_kappa`."""

    phi: Any
    V: Any
    tau: Any
    wq: Any
    centre: Any


def _cumulant(error):
    return "logistic" if error == "logistic" else "cloglog"


def _point_law():
    """The plug-in: eta at its mean (one GH node at sd 0)."""
    return OL.OffsetLaw(jnp.zeros(()), jnp.zeros((1, 1)), jnp.ones((1, 1)))


def _gauss_law(var, order):
    """o_i ~ N(0, var_i) by `order`-node GH."""
    nodes, wts = np.polynomial.hermite.hermgauss(order)
    sd = jnp.sqrt(2.0 * jnp.maximum(jnp.asarray(var, dtype=float), 0.0))
    return OL.OffsetLaw(sd, jnp.asarray(nodes)[:, None],
                        jnp.asarray(wts / np.sqrt(np.pi))[:, None])


def _needs_cumulant(error, design):
    """Does any row carry a cumulant term? Always for the logistic; for a Gumbel law only
    when some row is censored on the side that needs G (right for Gumbel-max, left for
    Gumbel-min, interval for both)."""
    if error == "logistic":
        return True
    if error == "normal":  # the windowed rows carry their own law (`WindowLaw`)
        return False
    has_lo, has_hi = _flip(error, design)
    right = (has_lo > 0) & (has_hi <= 0)
    iv = (has_lo > 0) & (has_hi > 0) & ~(design.exact > 0)
    return bool(jnp.any(right | iv))


def h_law(data, state, law_kind=None):
    """The `HLaw` for the rows under `law_kind` (default: the fit's offset law; the ELBO
    passes "mixture"): the effects' offset (and the covariate blocks') around their means,
    with the h-step's cumulant on the matching kernel grid."""
    fs = state.family_state
    kind = fs.offset_law if law_kind is None else law_kind
    n = data.X.shape[0]
    if fs.route == "windowed":
        return _windowed_law(data, state, kind, n)
    if fs.error == "normal":
        return _normal_law(state, kind, n)
    cumulant = _cumulant(fs.error)
    need = _needs_cumulant(fs.error, data.design)
    sm = CharFnSpectral()
    colmean = getattr(data, "column_center", None)
    rows = data.cf_rows
    Xc = data.X if rows is None else data.cf_X  # the rows the CF covers
    k = Xc.shape[0]
    take = (lambda a: a) if rows is None else (lambda a: jnp.asarray(a)[rows])
    if kind == "point":
        return HLaw(offset=_point_law() if need else None, log_kappa=jnp.zeros(n))
    if kind == "gaussian":
        ov = jnp.zeros(n) + jnp.asarray(glm._offset_var(state, True))
        law = None
        if need:
            X0 = jnp.zeros((k, 1))
            law = OL.OffsetLaw(**sm.sigmoid_law(X0, [], sm.design(X0, None),
                                                offset_var=take(ov), cumulant=cumulant))
        return HLaw(offset=law, log_kappa=0.5 * ov, rows=None if rows is None else jnp.asarray(rows))
    effects = [(jnp.asarray(e.alpha), jnp.asarray(e.mu), jnp.asarray(e.var))
               for e in state.single_effects]
    ov = glm._nuisance_var(fs) + glm._blocks_var(fs)
    # the h-step and the ELBO of one sweep read the same effects: build the law once
    key = (data, tuple(a for e in effects for a in e))
    hit = fs.law_memo.get("mixture")
    if (hit is not None and len(hit[0][1]) == len(key[1]) and hit[0][0] is data
            and all(a is b for a, b in zip(hit[0][1], key[1]))
            and np.array_equal(np.asarray(hit[1]), np.asarray(ov))):
        return hit[2]
    law = None
    if need:
        ov_c = take(ov) if jnp.ndim(ov) >= 1 else ov
        law = OL.OffsetLaw(**sm.sigmoid_law(Xc, effects, sm.design(Xc, colmean),
                                            offset_var=ov_c, colmean=colmean,
                                            cumulant=cumulant))
    if isinstance(data.X, jsparse.BCOO):
        logk = log_kappa_sparse(data.X, effects, offset_var=ov, colmean=colmean)
    else:
        logk = log_kappa_dense([(data.X,) + e for e in effects], n, offset_var=ov)
    out = HLaw(offset=law, log_kappa=jnp.zeros(n) + logk,
               rows=None if rows is None else jnp.asarray(rows))
    fs.law_memo["mixture"] = (key, ov, out)
    return out


def _normal_law(state, kind, n):
    """The vi route's normal rows' law: GH over the Gaussian offset N(0, V_i) of every
    effect (the GO law, which the ELBO uses too: that route has no CF form, so its ELBO is
    the GO objective), or one node at the point law."""
    if kind == "point":
        return HLaw(offset=_point_law(), log_kappa=jnp.zeros(n))
    ov = jnp.zeros(n) + jnp.asarray(glm._offset_var(state, True))
    return HLaw(offset=_gauss_law(ov, NORMAL_GH_ORDER), log_kappa=jnp.zeros(n))


def _effects(state):
    return [(jnp.asarray(e.alpha), jnp.asarray(e.mu), jnp.asarray(e.var))
            for e in state.single_effects]


def _row_absmax(data):
    """`max_j |x_ij|` per row (n,) of the design as the kernel reads it (a sparse design's
    column means taken out: its zeros read `-colmean_j`)."""
    X = data.X
    cm = getattr(data, "column_center", None)
    n = X.shape[0]
    if isinstance(X, jsparse.BCOO):
        r, j = X.indices[:, 0], X.indices[:, 1]
        cmj = 0.0 if cm is None else jnp.asarray(cm)[j]
        nz = jax.ops.segment_max(jnp.abs(X.data - cmj), r, num_segments=n)
        zero = 0.0 if cm is None else jnp.max(jnp.abs(jnp.asarray(cm)))
        return jnp.maximum(jnp.where(jnp.isfinite(nz), nz, 0.0), zero)
    Xd = jnp.asarray(X)
    if cm is not None:
        Xd = Xd - jnp.asarray(cm)[None, :]
    return jnp.max(jnp.abs(Xd), axis=1)


def _row_reach(data, state, kappa=8.0):
    """Per row, how far eta_i strays from its mean m_i in any effect update, the h-step
    or the ELBO (n,): `kappa` sd of the whole offset plus the effect being updated at its
    widest, `max_j |x_ij|` times the widest `|mu_lj| + kappa sd_lj` over every effect and
    feature (null features included: their posterior sits near the prior). The windowed
    rows' flat part must cover it about the row's centre (`_cover_window`)."""
    n = data.X.shape[0]
    V = jnp.zeros(n) + jnp.asarray(glm._offset_var(state, True))
    wide = 0.0
    for _, mu, var in _effects(state):
        wide = max(wide, float(jnp.max(jnp.abs(mu) + kappa * jnp.sqrt(jnp.maximum(var, 0.0)))))
    return kappa * jnp.sqrt(V) + _row_absmax(data) * wide


def _windowed_law(data, state, kind, n):
    """The windowed rows' law: the point law (`E g = g(m)`), or the zero-mean CF of the
    moment-matched Gaussian (gaussian) or of the exact mixture (mixture) on a grid with
    the window's Tmax and a period past each row's window and reach (`WindowLaw`); with
    the offset's log-MGF for the exposure term."""
    fs = state.family_state
    centre = fs.centres
    if kind == "point":
        return HLaw(offset=WindowLaw(None, None, None, None, centre), log_kappa=jnp.zeros(n))
    w = fs.response.base.window
    m = _z(state)
    # E g~(m + o): the Fourier sum reads |m - x_g + o| up to |m - x0| + half + reach
    ext = float(jnp.max(jnp.abs(m - centre) + _row_reach(data, state))) + w.half
    ntau = ladder_ntau(math.ceil(2.2 * ext * w.Tmax / (2.0 * math.pi)) + 1)
    tau, wq, _ = Reference("null", cumulant="spectrum", Tmax=w.Tmax).grid(w.Tmax, ntau)
    if kind == "gaussian":
        V = jnp.zeros(n) + jnp.asarray(glm._offset_var(state, True))
        return HLaw(offset=WindowLaw(gaussian_cf(V, tau), V, tau, wq, centre),
                    log_kappa=0.5 * V)
    effects = _effects(state)
    ov = glm._nuisance_var(fs) + glm._blocks_var(fs)
    key = (data, tuple(a for e in effects for a in e), ntau, centre)
    hit = fs.law_memo.get("window")
    if (hit is not None and hit[0][0] is data and hit[0][2] == ntau and hit[0][3] is centre
            and len(hit[0][1]) == len(key[1])
            and all(a is b for a, b in zip(hit[0][1], key[1]))
            and np.array_equal(np.asarray(hit[1]), np.asarray(ov))):
        return hit[2]
    sm = CharFnSpectral()
    colmean = getattr(data, "column_center", None)
    phi, V = sm.mixture_cf(Bernoulli(), jnp.zeros(n), data.X, effects,
                           sm.design(data.X, colmean), tau, wq, jnp.ones_like(tau),
                           offset_var=ov, colmean=colmean)
    if isinstance(data.X, jsparse.BCOO):
        logk = log_kappa_sparse(data.X, effects, offset_var=ov, colmean=colmean)
    else:
        logk = log_kappa_dense([(data.X,) + e for e in effects], n, offset_var=ov)
    out = HLaw(offset=WindowLaw(phi, jnp.zeros(n) + V, tau, wq, centre),
               log_kappa=jnp.zeros(n) + logk)
    fs.law_memo["window"] = (key, ov, out)
    return out


# the fixed covariates' prior variance: diffuse on any reasonable covariate scale
COVARIATE_PRIOR_VARIANCE = 1e6


# GH nodes over the Gaussian offset for the normal rows on the vi route
NORMAL_GH_ORDER = 20

# the windowed rows' starting window (`windowed_rows.Window`): R and Tmax then move with
# the fit (`_cover_window`, `_fit_tmax`)
DEFAULT_WINDOW = Window(R=12.0, sigma=1.0, Tmax=8.0)
# the largest Tmax `_fit_tmax` doubles to
MAX_TMAX = 256.0


# ---------------------------------------------------------------- expected rows


def windowed_params(error, h_lo, h_hi, exact, has_lo, has_hi):
    """The windowed rows' params (`windowed_rows`) at the bounds, in the kernel's frame:
    the bounds themselves (normal), `(y, s1, c1, s2, c2, const)` (logistic) or `(y, s,
    c, log_w, const)` (the Gumbel laws, `log_w = -inf` for no exposure term)."""
    if error == "normal":
        return (h_lo, h_hi, exact, has_lo, has_hi)
    if error == "logistic":
        lin, const = kernel_rows(error, h_lo, h_hi, exact, has_lo, has_hi)
        return tuple(lin) + (const,)
    (y, s, c, log_w), _, const = kernel_rows(error, h_lo, h_hi, exact, has_lo, has_hi)
    return (y, s, c, log_w, const)


@partial(jax.jit, static_argnums=0)
def windowed_rows_expectation(row, params, m, law):
    """`E g~_i(m_i + o_i)` (n,) of the windowed rows `row` at `params` under the `HLaw`
    with a `WindowLaw` offset: the curvature samples against the law's CF (none at the
    point law), the exposure term by the offset's log-MGF. Differentiable in the params."""
    lw = law.offset
    val = row.derivs(params, m)[0]
    if lw.phi is not None:
        c = row.build(params, lw.centre)[1]
        win = row.window
        # the tapered spectrum (`WindowedRows.taper`): the CF correction phi - 1 tapered
        phi = 1.0 + (lw.phi - 1.0) * row.taper(lw.tau)[None, :]
        wts = expectation_weights(phi, lw.V, m, lw.tau, lw.wq, lw.centre - win.half,
                                  win.step, win.size)
        val = windowed_expectation(val, c, wts)
    lr = row.log_rate(params)
    if lr is not None:
        val = val - jnp.exp(m + lr + law.log_kappa)
    return val


def _windowed_row(error, window):
    if error == "normal":
        return NormalWindowedRows(window)
    if error == "logistic":
        return LogisticWindowedRows(window)
    return GumbelWindowedRows(window)


@partial(jax.jit, static_argnums=0, static_argnames="row")
def expected_rows(error, h_lo, h_hi, m, law, exact, has_lo, has_hi, row=None):
    """Per row, `E log P(Y_i in (L_i, R_i] | eta_i)` over eta_i = m_i + o_i under the
    `HLaw` (the exact rows' log h' left out), in the kernel's frame (`m` is eta~'s mean
    for Gumbel-min): the linear term exactly, each cumulant by `offset_law.expect_cumulant`,
    the rate term by the offset's MGF; the normal rows by GH over the offset. Under a
    `WindowLaw`, the windowed rows `row` (`windowed_rows`) of any law, through their
    windowed curvature, and their exposure term by the offset's MGF."""
    if isinstance(law.offset, WindowLaw):
        return windowed_rows_expectation(
            row, windowed_params(error, h_lo, h_hi, exact, has_lo, has_hi), m, law)
    if error == "normal":
        o = law.offset.sd * law.offset.nodes  # (k, n) or (k, 1)
        ll, _, _ = CensoredNormalRows().terms(
            m[None, :] + o, (h_lo[None, :], h_hi[None, :], exact, has_lo, has_hi))
        return jnp.sum(law.offset.wts * ll, axis=0)
    cumulant = _cumulant(error)
    if error == "logistic":
        (y, s1, c1, s2, c2), const = kernel_rows(error, h_lo, h_hi, exact, has_lo, has_hi)
        return (y * m - s1 * OL.expect_cumulant(law.offset, m + c1, cumulant)
                - s2 * OL.expect_cumulant(law.offset, m + c2, cumulant) + const)
    (y, s, c, log_w), has_rate, const = kernel_rows(error, h_lo, h_hi, exact, has_lo, has_hi)
    val = y * m + const
    lw = jnp.where(has_rate > 0, log_w, 0.0)
    val = val - has_rate * jnp.exp(m + lw + law.log_kappa)
    if law.offset is None:
        return val
    if law.rows is None:
        return val - s * OL.expect_cumulant(law.offset, m + c, cumulant)
    r = law.rows  # the cumulant only where some row has one; the rest is closed form
    return val.at[r].add(-s[r] * OL.expect_cumulant(law.offset, (m + c)[r], cumulant))


@partial(jax.jit, static_argnums=0, static_argnames="row")
def _h_terms(error, h_lo, h_hi, m, law, masks, row=None):
    return elementwise_terms(
        lambda u, v: expected_rows(error, u, v, m, law, *masks, row=row), h_lo, h_hi)


def _row_values(error, design, theta, m, law, row=None):
    theta = jnp.asarray(theta)
    h_lo, h_hi = design.ends(theta)
    return expected_rows(error, h_lo, h_hi, m, law, design.exact, design.has_lo,
                         design.has_hi, row=row)


def _rows_of(fs):
    """The windowed rows (`fs.response.base`) on the windowed route, else None."""
    return fs.response.base if fs.route == "windowed" else None


# ---------------------------------------------------------------- data and state


@dataclass(frozen=True)
class TransformationData(LinearData):
    # X (negated for gumbel_min: eta~ = (-X) b, so b needs no flip), column_center, op; `y` is the Poisson
    # route's event indicator (unused on the spectral route, whose leaf is fs.rows).
    response: Any = None  # CensoredResponse
    transformation: Any = None  # monotone_spline.Transformation
    design: Any = None  # monotone_spline.SplineDesign or StepDesign
    # the rows with a cumulant term (padded to a bucketed count with rows that have none)
    # and X at those rows, for the h-step's CF; None when every row has one
    cf_rows: Any = None
    cf_X: Any = None
    # the normal rows (`CensoredNormalRows` aux) the glm kernels read in place of y
    # (`glm._response_aux`); set per update from the family state
    response_rows: Any = None

    def windowed_params(self, error, theta, fs=None):
        """The windowed rows' params at coefficients theta (`windowed_params`); a data
        type with other rows (the noisy response) overrides it, and reads the rows'
        weights off the family state `fs`."""
        del fs
        d = self.design
        return windowed_params(error, *d.ends(jnp.asarray(theta)), d.exact, d.has_lo,
                               d.has_hi)


def prep_data(X, response, error, transformation, center=None):
    """Package (X, censored response) for the engine. Gumbel-min fits on -X."""
    Xk = -X if error == "gumbel_min" else X
    design = transformation.design(response)
    rows = kernel_rows(error, jnp.zeros(response.n), jnp.zeros(response.n), design.exact,
                       design.has_lo, design.has_hi)
    # the eta coefficient: the Poisson route's response (unused by the normal rows)
    y = jnp.zeros(response.n) if error == "normal" else rows[0][0]
    ld = glm.prep_data(Xk, y, center=center)
    cf_rows = cf_X = None
    if error not in ("logistic", "normal"):  # every logistic row has a softplus term
        live = np.asarray(rows[0][1]) != 0.0
        n = response.n
        k = _row_bucket(int(live.sum()))
        if live.any() and k < n:
            cf_rows = np.sort(np.r_[np.flatnonzero(live),
                                    np.flatnonzero(~live)[: k - live.sum()]])
            cf_X = take_matrix_rows(ld.X, cf_rows)
    return TransformationData(
        X=ld.X, y=ld.y, obs_variance=ld.obs_variance, column_center=ld.column_center,
        response=response, transformation=transformation, design=design,
        cf_rows=cf_rows, cf_X=cf_X)


@dataclass(frozen=True, slots=True)
class TransformationFamilyState(glm.GLMFamilyState):
    """glm family state + h. `rows` is the spectral route's kernel aux and `glm_offset`
    the Poisson route's log w, both rebuilt whenever theta moves."""

    error: str = "logistic"
    route: str = "spectral"  # "spectral" | "windowed" | "poisson" | "vi"
    # the windowed route: each row's window centre (n,) (the window itself is on the rows,
    # `response.base.window`), a counter bumped whenever the window moves (the ELBO is then
    # rebased, `check_convergence_step`), and the truncation tolerance for Tmax, in nats
    # over all rows (`_fit_tmax`, well under `elbo_tolerance`), checked against the
    # rigorous bound ("bound") or the measured change from doubling Tmax ("measured")
    centres: Any = None
    window_epoch: int = 0
    window_tol: float = 1e-6
    window_check: str = "bound"
    offset_law: str = "mixture"
    theta: Any = None
    transformation: Any = None  # monotone_spline.Transformation, for predict_h
    rows: Any = None
    estimate_h: bool = True
    penalty: float = 0.0
    elbo_tolerance: float = 1e-4
    elbo_history: list = field(default_factory=list)
    # the approximate laws' stop (`check_convergence_step`): h moves less than this (and
    # the posteriors less than `skl_tolerance`); `track_elbo` records the exact ELBO anyway
    h_tolerance: float = 1e-4
    track_elbo: bool = False
    h_iterations: list = field(default_factory=list)
    # one mixture HLaw per set of effects, shared by the states of a fit (`h_law`)
    law_memo: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self):
        glm.GLMFamilyState.__post_init__(self)
        if self.intercept != "shared" or self.estimate_intercept or self.intercept_value != 0.0:
            raise ValueError(
                "h absorbs the intercept: it stays fixed at 0 (intercept='shared', "
                "estimate_intercept=False, intercept_value=0).")

    @property
    def thresholds(self):
        """h at the cuts on the step basis (the proportional-odds thresholds)."""
        if isinstance(self.transformation, StepTransformation):
            return self.theta
        raise AttributeError("thresholds exist on the step basis only; theta holds the "
                             "spline coefficients")


def _route(error, design):
    if error == "normal":  # the windowed rows on the CF kernel
        return "windowed"
    return "poisson" if not _needs_cumulant(error, design) else "spectral"


def _response_for(error, route, offset_law, window=None):
    """(response, kernel) per route and law. Spectral: the CF kernel on SoftplusRows or
    HazardRows. Poisson: the plug-in (point), the lognormal Gaussian-law smoother, or the
    analytic Q2 CAVI smoother (mixture), as `methods.fit_glm_susie` resolves them. VI
    (normal rows, `route="vi"`): GH over the Gaussian offset on the vi kernel (gIBSS-GO),
    or the plug-in rows on vi_gh (point). The normal rows' default is the spectral route,
    on their windowed curvature (`windowed_rows`)."""
    if route == "vi":
        if offset_law == "mixture":
            raise ValueError(
                "route='vi' integrates the normal rows' other effects as one Gaussian "
                "(offset_law='gaussian', gIBSS-GO) or at their mean ('point'); the exact "
                "mixture law is on the default route (route='windowed').")
        if offset_law == "point":
            return CensoredNormalRows(), "vi_gh"
        return Smoothed(CensoredNormalRows(), GH(order=NORMAL_GH_ORDER)), "vi"
    if route == "windowed":
        return Smoothed(_windowed_row(error, window), CharFnSpectral(offset_law=offset_law)), None
    if route == "spectral":
        base = SoftplusRows() if error == "logistic" else HazardRows()
        return Smoothed(base, CharFnSpectral(offset_law=offset_law)), None
    if offset_law == "point":
        return Poisson(), "quad"
    if offset_law == "gaussian":
        return Smoothed(Poisson(), LogNormal()), "quad"
    return Smoothed(Poisson(), PoissonLogNormalOffset()), "vi_gh"


def _with_h(fs, data, theta):
    """`fs` at coefficients theta: the kernel rows (spectral) or log w (Poisson)."""
    d = data.design
    theta = jnp.asarray(theta)
    rows = kernel_rows(fs.error, *d.ends(theta), d.exact, d.has_lo, d.has_hi)
    if fs.route == "windowed":
        params = data.windowed_params(fs.error, theta, fs)
        return replace(fs, theta=theta, rows=fs.response.base.build(params, fs.centres))
    if fs.route in ("spectral", "vi"):
        return replace(fs, theta=theta, rows=rows[0])
    return replace(fs, theta=theta, glm_offset=rows[0][3])


def _z(state):
    """The posterior-mean predictor (kernel frame), without the rows' shifts: the Poisson
    route's `glm_offset` is log w, part of the rows, so it comes back out of `psi_rest`."""
    fs = state.family_state
    return fs.intercept_value + glm.psi_rest(state) - fs.glm_offset


# ---------------------------------------------------------------- engine steps


def _maximize(data, fs, m, law):
    d = data.design
    masks = (d.exact, d.has_lo, d.has_hi)
    m = jnp.asarray(m)
    row = _rows_of(fs)
    return maximize_h(d, lambda a, b: _h_terms(fs.error, a, b, m, law, masks, row=row),
                      fs.theta, penalty=fs.penalty)


def update_h_step(data, state):
    """theta at the coordinate maximum of `sum_i E log P(Y_i | eta_i) + sum_exact log h'`
    under the fit's offset law, the effects fixed; then the rows rebuilt."""
    state = _cover_window(data, state)
    fs = state.family_state
    if not fs.estimate_h:
        return state
    fit = maximize_h_at(data, state)
    fs = _with_h(fs, data, fit.theta)
    fs = replace(fs, h_iterations=list(fs.h_iterations) + [fit.iterations])
    return replace(state, family_state=_fit_tmax(data, fs))


def _with_window(fs, data, window=None, centres=None):
    """`fs` with the windowed rows on a new window and/or centres, the rows rebuilt and
    the window epoch bumped."""
    base = fs.response.base
    if window is not None:
        base = replace(base, window=window)
    fs = replace(fs, response=replace(fs.response, base=base),
                 centres=fs.centres if centres is None else centres,
                 window_epoch=fs.window_epoch + 1, law_memo={})
    return _with_h(fs, data, fs.theta)


def _cover_window(data, state):
    """Keep every row's reach inside its window's flat part (`windowed_rows`): a row
    whose mean has drifted, `|m_i - x0_i| + reach_i > R` (`_row_reach`), is recentred at
    m_i; if a recentred row still does not fit, R widens to 1.25 times its reach. A no-op
    off the windowed route or when every row fits."""
    fs = state.family_state
    if fs.route != "windowed":
        return state
    w = fs.response.base.window
    m = _z(state)
    reach = _row_reach(data, state)
    bad = jnp.abs(m - fs.centres) + reach > w.R
    if not bool(jnp.any(bad)):
        return state
    centres = jnp.where(bad, m, fs.centres)
    need = float(jnp.max(jnp.abs(m - centres) + reach))
    window = w.with_(R=1.25 * need) if need > w.R else None
    return replace(state, family_state=_with_window(fs, data, window, centres))


# the "measured" Tmax check's floor on the probe law's variance
PROBE_VAR = 1e-3
# ... and the rows it measures on: an evenly spaced subsample of at most this many, the
# error (a sum over rows) scaled up to all n (the check's cost then flat in n)
PROBE_ROWS = 512


def _gauss_expectation(data, fs, row, params, m, V, centres):
    """`sum_i E g~_i(m_i + o_i)` of the windowed rows `row` under o_i ~ N(0, V_i), on the
    grid of `row`'s Tmax."""
    w = row.window
    ext = float(jnp.max(jnp.abs(m - centres) + 8.0 * jnp.sqrt(V))) + w.half
    ntau = ladder_ntau(math.ceil(2.2 * ext * w.Tmax / (2.0 * math.pi)) + 1)
    tau, wq, _ = Reference("null", cumulant="spectrum", Tmax=w.Tmax).grid(w.Tmax, ntau)
    law = HLaw(offset=WindowLaw(gaussian_cf(V, tau), V, tau, wq, centres),
               log_kappa=0.5 * V)
    return float(jnp.sum(windowed_rows_expectation(row, params, m, law)))


def _fit_tmax(data, fs, m=None, V=None):
    """Double the windowed rows' Tmax until their truncation error is below `window_tol`,
    up to `MAX_TMAX`; never lowered (a moving Tmax recompiles the kernel). The error is
    the rigorous bound over every row at the current h (`WindowedRows.tail_bound`,
    `window_check="bound"`), or (`"measured"`) the change in `sum_i E g~_i` from doubling
    Tmax, on at most PROBE_ROWS evenly spaced rows scaled up to n, under N(m_i, max(V_i,
    PROBE_VAR)) (the fit's mean and moment-matched offset;
    default the window centres and PROBE_VAR): far tighter for rows whose spectrum
    cancels across rows and frequencies (the bound adds |psi|), but not a bound. It
    stops, with a warning, where doubling no longer shrinks the error (a roundoff floor).
    A no-op off the windowed route."""
    if fs.route != "windowed":
        return fs
    params = data.windowed_params(fs.error, fs.theta, fs)
    row = fs.response.base

    def double(r):
        return replace(r, window=r.window.with_(Tmax=2.0 * r.window.Tmax))

    if fs.window_check == "measured":
        n = fs.centres.shape[0]
        m = fs.centres if m is None else jnp.asarray(m)
        V = jnp.maximum(jnp.zeros(n) + (0.0 if V is None else jnp.asarray(V)), PROBE_VAR)
        idx = jnp.asarray(np.linspace(0, n - 1, min(n, PROBE_ROWS)).round().astype(int))
        scale = n / idx.shape[0]
        sub = (tuple(jnp.asarray(a)[idx] for a in params), m[idx], V[idx], fs.centres[idx])

        def err_at(r):
            return scale * abs(_gauss_expectation(data, fs, double(r), *sub)
                               - _gauss_expectation(data, fs, r, *sub))
    else:
        def err_at(r):
            return r.tail_bound(params, fs.centres)

    T = row.window.Tmax
    err = err_at(row)
    while T < MAX_TMAX and err > fs.window_tol:
        nxt = double(row)
        e2 = err_at(nxt)
        if e2 > 0.25 * err:
            # no decay past T: a roundoff floor in the rows' curvature, which a longer
            # grid cannot remove (a smooth row's spectrum falls exponentially)
            warnings.warn(
                f"windowed rows: the truncation error stalls at {err:.1e} (> window_tol "
                f"{fs.window_tol:.0e}) past Tmax = {T:g}; the rows' curvature is not smooth "
                "to roundoff", stacklevel=2)
            break
        row, T, err = nxt, 2.0 * T, e2
    if T == fs.response.base.window.Tmax:
        return fs
    return _with_window(fs, data, row.window)


def maximize_h_at(data, state, law_kind=None):
    """The h-step's `monotone_spline.HFit` at the current effects."""
    return _maximize(data, state.family_state, _z(state), h_law(data, state, law_kind))


def update_effect_index_step(data, l, state):
    """The effect's CAVI update: the spectral kernel on the rows, or the Poisson route's
    glm update (event indicators, offset log w); then its prior variance."""
    fs = state.family_state
    if fs.route == "poisson":
        return glm.update_effect_index_step(data, l, state)
    if fs.route == "vi":  # the glm vi kernel on the current rows
        return glm.update_effect_index_step(replace(data, response_rows=fs.rows), l, state)
    effect = state.single_effects[l]
    offset = glm._effect_offset(fs, state)
    profile = glm.profile_spec(fs)
    out = glm._fit_effect_spectral(data, state, l, offset, effect.prior_variance,
                                   y=fs.rows, profile=profile)
    new_effect, profiled = out if profile is not None else (out, False)
    state = replace_effect_in_gibss_state(state, l, new_effect)
    if profiled:
        return state
    return update_prior_variance_index_step(data, l, state)


def update_covariate_blocks_step(data, state):
    """Each covariate block's Gaussian factor given everything else (`glm.
    estimate_covariate_blocks_step`) on the route's current rows: the spectral kernel's
    rows (the windowed normal rows among them), the normal rows on the vi kernel, the
    Poisson route's events with offset log w."""
    fs = state.family_state
    if not fs.covariate_blocks:
        return state
    if fs.route in ("spectral", "windowed"):
        return glm.estimate_covariate_blocks_step(data, state, y=fs.rows)
    if fs.route == "vi":
        return glm.estimate_covariate_blocks_step(replace(data, response_rows=fs.rows), state)
    return glm.estimate_covariate_blocks_step(data, state)


def compute_elbo(data, state):
    """The ELBO at the current h,

        F = sum_i E_q log P(Y_i in (L_i, R_i] | h, eta_i) + sum_{i exact} log h'(y_i)
            - sum_l KL(q_l || g_l) - sum_b KL(q_b || g_b),

    every effect under its exact Gaussian-mixture law whatever law the fit used: a lower
    bound on the log-likelihood of the censored response at h (log h' includes the map's
    log g', so it is the density of y on its own scale)."""
    fs = state.family_state
    law = h_law(data, state, "mixture")
    ll = float(jnp.sum(_row_values(fs.error, data.design, fs.theta, _z(state), law,
                                   row=_rows_of(fs))))
    ll += float(data.design.log_jacobian(jnp.asarray(fs.theta)))
    kl = float(sum(float(e.kl) for e in state.single_effects))
    kl += float(sum(float(b.kl) for b in fs.covariate_blocks))
    return ll - kl


def _exact_law(fs):
    """Does the fit integrate the exact model (the mixture law, CAVI in Q2)? The normal
    rows have it on the windowed route only."""
    return fs.offset_law == "mixture" and fs.route != "vi"


def rebased_history(data, prev_state, state, elbo_fn, rebuild=None):
    """`state`'s family state with the last ELBO rescored under the current window when
    the window moved this sweep (`window_epoch`), so the stop compares two values of one
    objective. `rebuild(fs, data, theta)` rebuilds the rows (default `_with_h`)."""
    fs = state.family_state
    pfs = prev_state.family_state
    if not fs.elbo_history or fs.window_epoch == pfs.window_epoch:
        return fs
    rebuild = _with_h if rebuild is None else rebuild
    pfs = rebuild(replace(pfs, response=fs.response, centres=fs.centres,
                          window_epoch=fs.window_epoch, law_memo={}), data, pfs.theta)
    rebased = elbo_fn(data, replace(prev_state, family_state=pfs))
    return replace(fs, elbo_history=list(fs.elbo_history[:-1]) + [rebased])


def check_convergence_step(data, prev_state, state):
    """The exact model (mixture law): stop when a sweep moves the ELBO (`compute_elbo`,
    which shares the h-step's law) by less than `elbo_tolerance`. The approximate laws
    (gaussian, point; every normal fit) do not ascend one fixed objective, and the exact
    ELBO would cost the mixture CF they avoid: stop when the effects' posteriors (the
    full SKL between the sweep's start and end) move by less than `skl_tolerance` and h
    by less than `h_tolerance`. `track_elbo` records the exact ELBO under those laws too
    (a diagnostic; it builds the mixture law every sweep)."""
    fs = state.family_state
    if _exact_law(fs) or fs.track_elbo:
        fs = rebased_history(data, prev_state, state, compute_elbo)
        fs = replace(fs, elbo_history=list(fs.elbo_history) + [compute_elbo(
            data, replace(state, family_state=fs))])
        state = replace(state, family_state=fs)
    if _exact_law(fs):
        hist = fs.elbo_history
        if len(hist) >= 2 and abs(hist[-1] - hist[-2]) < fs.elbo_tolerance:
            return replace(state, converged=True)
        return state
    skl = float(compute_total_skl(state, prev_state)
                + covariate_blocks_skl(state, prev_state))
    dh = float(np.max(np.abs(np.asarray(fs.theta)
                             - np.asarray(prev_state.family_state.theta))))
    state = replace(state, family_state=replace(fs, skl_history=list(fs.skl_history) + [skl]))
    if skl < fs.skl_tolerance and dh < fs.h_tolerance:
        return replace(state, converged=True)
    return state



def default_schedule() -> Schedule:
    return Schedule(
        effect_update=(
            subtract_message_index_step,
            update_effect_index_step,
            add_message_index_step,
        ),
        after_sweep=(update_covariate_blocks_step, update_h_step),
        check_convergence=check_convergence_step,
        after_fit=(to_numpy_state_step,),
    )


def initialize_state(data, error, L=1, offset_law="mixture", family_state_kwargs=None,
                     prior_variance=1.0, route=None):
    """Engine state with h at the no-covariate MLE (the h-step at eta = 0). `route`
    overrides the kernel choice ("spectral" runs Gumbel rows without a G term on the
    Mellin kernel anyway: the same model, for checks)."""
    p = data.X.shape[1]
    n = data.X.shape[0]
    route = _route(error, data.design) if route is None else route
    fsk = {} if family_state_kwargs is None else dict(family_state_kwargs)
    window = fsk.pop("window", DEFAULT_WINDOW) if route == "windowed" else None
    response, kernel = _response_for(error, route, offset_law, window)
    kw = {
        "response": response,
        "error": error,
        "route": route,
        "offset_law": offset_law,
        **({"centres": jnp.zeros(n)} if route == "windowed" else {}),
        "intercept": "shared",
        "estimate_intercept": False,
        "intercept_value": 0.0,
        "intercept_var": 0.0,
        # the Poisson kernels default to the E[b^2] step, which crawls like 1/k toward a
        # null effect's sigma^2 = 0; the profiled step reaches it at once (the spectral
        # kernel profiles by default)
        **({} if kernel is None else {"kernel": kernel, "prior_variance_method": "profile"}),
        **fsk,
    }
    tr = data.transformation
    theta0 = jnp.asarray(tr.ramp(-2.0, 2.0))  # h from -2 to 2 across the range
    if error == "gumbel_min":  # eta~ = -eta: the blocks fit on -Z, as the effects on -X
        kw["covariate_blocks"] = tuple(replace(b, Z=-jnp.asarray(b.Z, dtype=jnp.float64))
                                       for b in kw.get("covariate_blocks", ()))
    fs = glm._init_covariate_blocks(
        TransformationFamilyState(**kw, theta=theta0, transformation=tr), n)
    state = GIBSSState(
        single_effects=[_empty_effect(p, prior_variance) for _ in range(L)],
        total_message=Message(jnp.zeros(n), jnp.zeros(n)),
        family_state=fs,
    )
    if route == "windowed":
        fs = _fit_tmax(data, _with_h(fs, data, theta0))  # the grid before anything compiles
        null = HLaw(offset=WindowLaw(None, None, None, None, fs.centres),
                    log_kappa=jnp.zeros(n))
    else:
        point = error == "normal" or _needs_cumulant(error, data.design)
        null = HLaw(offset=_point_law() if point else None, log_kappa=jnp.zeros(n))
    fit = _maximize(data, fs, jnp.zeros(n), null)
    fs = _with_h(fs, data, fit.theta)
    return replace(state, family_state=replace(_fit_tmax(data, fs), window_epoch=0))


def predict_h(state, y):
    """h(y) at the fitted coefficients: any y on the spline basis (the map and spline
    extend linearly), a right-continuous step on the step basis (exact at the cuts)."""
    fs = state.family_state
    return fs.transformation.evaluate(np.asarray(fs.theta), np.asarray(y, dtype=float))


def fit_transformation_susie(
    X,
    lower,
    upper=None,
    error="logistic",
    L=5,  # int, or "auto" for greedy forward selection (grows to max_L)
    degree=6,
    n_interior=0,
    basis="spline",
    penalty=0.0,
    offset_law=None,
    estimate_h=True,
    max_iter=50,
    prior_variance=1.0,
    family_state_kwargs=None,
    center=True,
    max_L=None,
    tol_L=1.0,
    stride=1,
    initial_state=None,
    route=None,
    covariates=None,
    covariate_blocks=(),
):
    """One-call transformation-model SuSiE: P(Y <= y | x) = F(h(y) - x b).

    Each row is Y_i in (lower_i, upper_i]: `lower == upper` exact, `lower = -inf`
    left-censored, `upper = +inf` right-censored; `upper=None` makes every row exact.
    `error` is "logistic" (proportional odds), "gumbel_min" (proportional hazards, log
    hazard ratio -b), "gumbel_max" (reverse-time proportional hazards) or "normal" (the
    censored normal: Tobit / interval regression on h(Y), probit on two bins), or the
    aliases "proportional_odds", "proportional_hazards", "reverse_proportional_hazards",
    "probit". A positive effect moves Y up under every law.

    h = s(g(y)): the rank map g into [0, 1] (the fit depends on y through its ranks only),
    then a monotone B-spline of `degree` with `n_interior` quantile knots (0: Bernstein) and an optional
    second-difference `penalty`. `offset_law` is how the other effects enter each update
    and the h-step ("mixture" CAVI in Q2, the default; "gaussian" gIBSS-GO; "point"
    gIBSS); None picks "mixture", or "gaussian" for the normal rows on `route="vi"`,
    which has no mixture law. `estimate_h=False` keeps h at the
    no-covariate fit.

    `covariates` (n, k), or (n,): fixed covariates, always in the model, as one Gaussian
    factor under a diffuse prior (a covariate block with prior variance
    `COVARIATE_PRIOR_VARIANCE`); no constant column (h absorbs the intercept).
    `covariate_blocks` adds `gibss.covariate_blocks.CovariateBlock`s with their own
    (optionally estimated) priors. Their coefficients are on X's scale under every law
    (`state.family_state.covariate_blocks[i].mean`).

    Convergence: a mixture-law fit is the exact model and stops on its exact ELBO
    (`state.family_state.elbo_history`); the gaussian and point laws stop when the effects
    and h stop moving (`skl_history`), without building the mixture law;
    `family_state_kwargs={"track_elbo": True}` records the exact ELBO under them too.

    `basis="step"` makes h free at each distinct finite endpoint instead (censored rows
    only): the saturated h of grouped data. On ordinal levels
    (`CensoredResponse.from_ordinal`) it is cumulative-link regression, proportional odds
    under the logistic law:

        r = CensoredResponse.from_ordinal(levels)
        fit_transformation_susie(X, r.lower, r.upper, error="logistic", basis="step")

    The Gumbel laws run on the Poisson kernels when no row needs the cumulant G (exact
    plus right-censored rows for "gumbel_min", exact plus left-censored for
    "gumbel_max"), else on the Mellin kernel; `route="spectral"` forces the latter. The
    normal rows run on the CF kernel by their windowed curvature (`windowed_rows`,
    `route="windowed"`); `route="vi"` runs them by GH on the Gaussian-VI kernel instead.
    `route="windowed"` runs any law on its windowed rows.

    Returns the fitted GIBSSState: PIPs in `state.single_effects[l].alpha`, effects on
    X; `state.family_state.theta` and `.transformation` give h (`predict_h`)."""
    error = _error_name(error)
    if offset_law is None:
        offset_law = "gaussian" if (error == "normal" and route == "vi") else "mixture"
    if offset_law not in ("point", "gaussian", "mixture"):
        raise ValueError(f"offset_law must be point, gaussian or mixture; got {offset_law!r}")
    response = CensoredResponse.from_bounds(lower, upper)
    if basis == "step":
        tr = StepTransformation.from_response(response)
    elif basis == "spline":
        tr = Transformation.from_response(response, degree=degree, n_interior=n_interior)
    else:
        raise ValueError(f"basis must be 'spline' or 'step'; got {basis!r}")
    greedy = L == "auto"
    L_alloc = (min(20, X.shape[1]) if max_L is None else int(max_L)) if greedy else int(L)
    data = prep_data(X, response, error, tr, center=center)
    blocks = tuple(covariate_blocks)
    if covariates is not None:
        Z = np.asarray(covariates, dtype=float)
        Z = Z[:, None] if Z.ndim == 1 else Z
        blocks = (CovariateBlock(Z, name="covariates",
                                 prior_variance=COVARIATE_PRIOR_VARIANCE),) + blocks
    fsk = {"estimate_h": estimate_h, "penalty": float(penalty),
           **({"covariate_blocks": blocks} if blocks else {}),
           **(family_state_kwargs or {})}
    state = initialize_state(data, error, L=L_alloc, offset_law=offset_law,
                             family_state_kwargs=fsk, prior_variance=prior_variance,
                             route=route)
    fixed = fsk.get("estimate_prior_variance", True) is False
    state = apply_warm_start(state, initial_state, data, greedy=greedy,
                             fixed_prior_variance=prior_variance if fixed else None)
    if greedy:
        state = fit_ibss_greedy(data, state, default_schedule(), tol_L=tol_L, stride=stride,
                                max_L=L_alloc, max_iter=max_iter)
    else:
        state = fit_ibss(data, state, default_schedule(), max_iter=max_iter)
    return state
