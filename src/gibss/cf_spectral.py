r"""Spectral CAVI-in-Q2 effect update: Newton in (m, s) on a fixed-grid Fourier surrogate.

`CharFnOffset` + `glm_vi_gh_ser` reach the Q2 CAVI update in three discretizations: the
CF quadrature in t builds a Chebyshev table of the offset-integrated cumulant in z, and a
GH rule integrates the effect `b ~ N(m, s^2)` against that table inside every Newton
step. This module drops the last two. The effect's own law is Gaussian, so it enters the
characteristic function in closed form; the whole expectation is one Fourier sum on a
fixed frequency grid, and that trapezoid sum IS the objective: a fixed smooth surrogate
of the Q2 ELBO whose (m, s)-gradient and Hessian are the same sums with the integrand
multiplied by powers of `i t`. Newton with a backtracking line search converges to the
surrogate's exact stationary point. (A GH rule's nodes move with (m, s), so its error
is iterate-dependent noise that a Newton near the optimum has to chase.)

The identity
------------
For laws P, Q of a shift with characteristic functions phi_P, phi_Q and a cumulant A
whose second derivative has Fourier transform `psi` (logistic: `psi(t) = pi t / sinh(pi
t)`; the probit mixture: `psihat(t) = sum_k pi_k e^{-t^2 / 2 s_k^2}`),

    E_P A(z + X) - E_Q A(z + Y)
        = -(1/pi) INT_0^inf psi(t) Re[(phi_P - phi_Q)(t) e^{itz}] / t^2 dt + (mu_P - mu_Q)/2.

`A''` fixes `A` only up to an affine term; the tail slopes are 0 and 1, so the term is
the mean difference times 1/2. The half-line integrand stays bounded at t = 0 even when
the means differ: it tends to `-(s_P^2 - s_Q^2)/2 - (mu_P - mu_Q) z`, `s^2` the second
moments.

Two cumulants have this form (`CUMULANTS`, picked by the rows' `spectral_cumulant`): the
logistic softplus, and the complementary log-log cumulant `G(z) = z - log(1 - exp(-e^z))`
of proportional-hazards rows, whose kernel comes from a Mellin transform, `psi(t) = -t^2
Gamma(-it) zeta(1 - it)` (`mellin`). That kernel is complex (`G''` is skewed), so the sums
read `Re[psi (...)]`; it shares `psi(0) = 1`, the zero linear term at 0 and the tail slopes 0
and 1, so the t = 0 limit and the affine term are the same. A row may also carry a rate term
`- w e^eta` (a survival exposure, the y = 0 cloglog row), integrated in closed form by the
offset's log-MGF next to the Fourier sum (`Exposure`).

Rows with their own spectrum
----------------------------
The identity needs only the Fourier transform of the row's curved part, not a closed form:
a row `y eta - g_i(eta) - w_i e^eta` whose `g_i` has tail slopes 0 (left) and `s_i`
(right) and an integrable `g_i''` reads `psi -> ghat_i(t) = INT g_i''(x) e^{-itx} dx`, its
own spectrum. The shifted components are the special case `ghat_i = psi(t) sum_r s_r
e^{itc_r}`, which is why the kernel already folds a per-row multiplier into the row
weights before the sums over rows: a spectrum row hands the kernel that multiplier itself
(cumulant "spectrum", `psi = 1`), and the collapse over rows, the Newton loop and the grid
ladder run unchanged. The row's class supplies `spectral_rows(y, tau) -> (ghat, s, mu)`
on the kernel's grid, with the moments `s_i = ghat_i(0)` and `mu_i = -INT x g_i''` (the
t = 0 limit's `sum_r s_r c_r`), and `spectral_derivs(y, z)`, `spectral_scale(y)` and
`spectral_extent(y, offset)`. The point values `g_i, g_i', g_i''` stand in for the
cumulant's closed form at rest (`row_terms`, `spectral_null_loglik`); the plug-in and
Gaussian references, whose closed forms are per component, are not offered. The row's
class sets the frequency cutoff (`spectral_Tmax`), since the spectrum's decay is its own
(the analytic strip of `g_i`).

The SER update of effect j on a column with design value `u_ij` takes P = `o'_i + u_ij
b`: the other effects' offset (CF `phi_i`, mean carried in `eta_i`) plus the effect,
`phi_P = phi_i h_ij`, `h_ij(t) = exp(i t u_ij m_j - t^2 u_ij^2 s_j^2 / 2)`.

References
----------
Q is a REFERENCE law whose cumulant expectation is cheap; the Fourier sum carries only
the residual `phi_P - phi_Q`. The reference is the module's one free choice
(`Reference`):

  null      Q = o' (b = 0). phi_Q = phi_i, and E_Q A is the null the log BF is measured
            against, so it never has to be evaluated: the Fourier sum IS the evidence.
            Residual `phi_i (h_ij - 1)`, of size O(|u m|).
  plugin    Q = the point mass at the effect's plug-in shift. E_Q A = A(eta_i + a_ij m),
            closed form; residual `phi_i h_ij - e^{i t a_ij m}`, of size O((V_i + u^2
            s^2) A''/2), the gIBSS plug-in error.
  gaussian  Q = N(a_ij m, V_i + b_ij s^2) under the probit-mixture cumulant, whose
            Gaussian expectation is closed form (`response.ProbitMixture`). Residual
            `(phi_i - gamma_i) h_ij`, the offset's non-Gaussian part only, and the
            kernel's Gaussian tail shortens `Tmax`.

Each reference is anchored at a per-column level `ell_j`: `a_ij = u_ij - ell_j`, `b_ij =
u_ij^2 - ell_j^2`. On a two-level design `ell = lo`, so off the support set (`u = lo`)
the reference is the offset at rest and its cumulant a constant that cancels in the
null-relative objective: the closed-form reference sum runs over the support set only,
O(nnz) per Newton evaluation. On a dense design `ell = 0`.

A smaller residual tolerates a coarser grid, since the aliasing error scales with the
residual profile's size. That is the point of a non-null reference: the grid ladder
below measures the aliasing, and the reference decides how far down the ladder a fit
sits. All three references share one kernel and one fixed point.

Collapse over rows
------------------
On a two-level design each column takes the value `hi_j` on its support set `B_j` and
`lo_j` elsewhere (0/1: hi = 1, lo = 0; centered 0/1: hi = 1 - c_j, lo = -c_j). `h_ij`
and the reference factor depend on the row only through membership in `B_j`, so

    sum_i [W_ik h_ij - Z_ik q_ij] = sum_{levels u} [h_j(u) S_uj(t_k) - q_j(u) Z_uj(t_k)],
    W_ik = s_i phi_i(t_k) e^{i t_k eta_i},   Z_ik = s_i zeta_i(t_k) e^{i t_k eta_i},

`zeta` the reference's own row factor (phi, 1 or gamma), `S, Z` the group sums over `B_j`
and its complement from ONE `M^T B` (Sp)MM per effect update. Each Newton step on `(m,
s)` is then O(p ntau), with no `n` in it. A design whose columns take a FEW values (a
dosage matrix in 0/1/2, a categorical code) collapses the same way over its K levels
(`LevelDesign`): one `M^T B_k` product per nonzero level `k` -- O(nnz ntau) in all on a
BCOO, exactly -- with the baseline level (each column's most common value; the implicit
zero of a BCOO) as the complement and the reference's anchor. A dense continuous design
collapses after interpolating `h` in x at Chebyshev nodes of each column's range
(`ChebDesign`), or runs per entry (`DenseDesign`, O(n p ntau) per step). A sparse
continuous design collapses the same way (`SparseChebDesign`): every off-support entry
of a column sits at one baseline value, so the Chebyshev moments split into a row total
and a correction over the stored entries, O(N nnz) per update; its exact kernel runs per
stored entry (`SparseDesign`, O(nnz ntau) per step).

The grid ladder
---------------
The only discretization is the trapezoid in t, and its error is aliasing: the sum
periodizes the residual's z-profile with period `2 pi / dt`, so the period must clear
the farthest row, `max_i |eta_i| + max |u m| + kappa sd`. Grids live on the dyadic
ladder `ntau = 2^k + 1` on `[0, Tmax]`, so every grid contains the one below: dropping
every other node is a free second estimate of the same sums, and the difference at the
solved `(m, s)` measures the coarser grid's aliasing (`grid_error`). The engine starts
at the reach heuristic, solves, and climbs one rung while the measured error exceeds
`alias_tol`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse
from jax.ops import segment_sum

from ._numerics import _ndtr
from .cf_offset import (
    CharFnOffset,
    _binary_matmul,
    _effect_cf,
    _FactorCache,
    _frequency_grid,
    _mixture_tail_Tmax,
    _psi_tail_Tmax,
    _reference_grid,
    _sparse_effect_moments,
    effect_moments,
    offset_cf,
    offset_cf_sparse,
)
from .mellin import cloglog_cumulant, cloglog_frequency_grid, cloglog_tail_Tmax
from .operators import BCOOOperator
from .poisson_offset import log_kappa_dense, log_kappa_sparse
from .response import _PROBIT_MIXTURES, Bernoulli

__all__ = [
    "CUMULANTS",
    "MAX_LEVELS",
    "CharFnSpectral",
    "ChebDesign",
    "DenseDesign",
    "Exposure",
    "LevelDesign",
    "Reference",
    "RowSplit",
    "SparseChebDesign",
    "SparseDesign",
    "SpectralAux",
    "TwoLevelDesign",
    "cheb_design",
    "cheb_error",
    "cheb_factor",
    "cheb_factor_tail",
    "cumulant_of",
    "dense_design",
    "glm_spectral_ser",
    "glm_spectral_ser_grid",
    "glm_spectral_ser_profiled",
    "grid_error",
    "ladder_ntau",
    "level_design",
    "level_factor",
    "ones_design",
    "prior_variance_grid",
    "ser_profile_value",
    "sparse_design",
    "spectral_ntau",
    "spectral_null_loglik",
    "two_level_design",
]


# ----------------------------------------------------------------------------------------
# references
# ----------------------------------------------------------------------------------------


# The cumulants the kernel integrates (`ResponseModel.spectral_cumulant`): the row is `y eta
# - sum_r s_r A(eta + c_r)` with A = softplus ("logistic") or the complementary log-log
# cumulant G(z) = z - log(1 - exp(-e^z)) ("cloglog", `mellin`). Both have tail slopes 0 and 1
# and a kernel psi with psi(0) = 1 and no linear term at 0, so the identity's t = 0 limit
# and affine term are the same for both; the cloglog kernel is complex. "spectrum": the row
# supplies its own spectrum (module docstring), the kernel is psi = 1.
CUMULANTS = ("logistic", "cloglog", "spectrum")


def _is_spectrum(base) -> bool:
    """Does `base` supply its own row spectra (cumulant "spectrum", module docstring)?"""
    return cumulant_of(base) == "spectrum"


def cumulant_of(base) -> str:
    """The cumulant of a response's rows (`ResponseModel.spectral_cumulant`)."""
    return getattr(base, "spectral_cumulant", "logistic")


@dataclass(frozen=True)
class Reference:
    """The reference law Q of the Fourier residual (module docstring, "References").
    `kind` is "null", "plugin" or "gaussian"; `order` is the probit-mixture order the
    gaussian reference's cumulant uses (ignored otherwise); `cumulant` is the rows'
    cumulant (`CUMULANTS`), which fixes the kernel `psi` and the plug-in reference's closed
    form. The gaussian reference exists for the logistic cumulant only (its closed form is
    the probit mixture's). Hashable, so it is a static argument of the jitted kernels."""

    kind: str = "null"
    order: int = 8
    cumulant: str = "logistic"
    # the frequency cutoff of spectrum rows (their class's `spectral_Tmax`); unused otherwise
    Tmax: float = 0.0

    def __post_init__(self):
        if self.kind not in ("null", "plugin", "gaussian"):
            raise ValueError(
                f"Reference: kind must be 'null', 'plugin' or 'gaussian'; got {self.kind!r}."
            )
        if self.cumulant not in CUMULANTS:
            raise ValueError(
                f"Reference: cumulant must be one of {CUMULANTS}; got {self.cumulant!r}."
            )
        if self.kind == "gaussian" and self.cumulant != "logistic":
            raise ValueError(
                "Reference: the gaussian reference's closed form is the probit mixture of "
                f"the logistic cumulant; use 'null' or 'plugin' for {self.cumulant!r} rows."
            )
        if self.cumulant == "spectrum" and self.kind != "null":
            raise ValueError(
                "Reference: spectrum rows have no per-component closed form, so they take "
                f"the null reference; got {self.kind!r}.")
        if self.cumulant == "spectrum" and not self.Tmax > 0:
            raise ValueError(
                f"Reference: spectrum rows need their cutoff Tmax > 0; got {self.Tmax!r}.")
        if self.kind == "gaussian" and self.order not in _PROBIT_MIXTURES:
            raise ValueError(
                f"Reference: no probit mixture of order {self.order}; have "
                f"{sorted(_PROBIT_MIXTURES)}."
            )

    @property
    def gaussian(self) -> bool:
        """Is the reference the moment-matched Gaussian (else a point mass at rest)?"""
        return self.kind == "gaussian"

    def tail_Tmax(self, tol: float) -> float:
        """Frequency cutoff of the kernel: the `psi` tail of the cumulant, or the probit
        mixture's under the gaussian reference."""
        if self.gaussian:
            return _mixture_tail_Tmax(self.order, tol)
        if self.cumulant == "cloglog":
            return cloglog_tail_Tmax(float(tol))
        if self.cumulant == "spectrum":
            return float(self.Tmax)
        return _psi_tail_Tmax(tol)

    def grid(self, Tmax: float, ntau: int):
        """`(tau, wq, kernel)` on `[0, Tmax]`."""
        if self.gaussian:
            return _reference_grid(self.order, Tmax, ntau)
        if self.cumulant == "cloglog":
            return cloglog_frequency_grid(Tmax, ntau)
        tau, wq, psi = _frequency_grid(Tmax, ntau)
        if self.cumulant == "spectrum":
            return tau, wq, jnp.ones_like(tau)
        return tau, wq, psi

    def pad(self, tol: float) -> float:
        """Margin the grid's period must clear beyond the reach (`spectral_ntau`): an
        image of the residual profile at distance d contributes ~ amplitude x e^{-d}. The
        null residual does not decay (its profile tends to +-(u m)/2), hence the extra
        margin; the plug-in and Gaussian residuals are localized and smaller."""
        base = math.log(1.0 / tol)
        return base + 10.0 if self.kind == "null" else base


def _factor_ab(ref: Reference, u, ell):
    """`(a, b)` of the reference CF factor `q = exp(i t a m - t^2 b s^2 / 2)` at design
    level `u`, anchored at `ell` (module docstring). The Gaussian reference's `b = u^2 -
    ell^2` is floored at 0: a level closer to 0 than the anchor (a centered 0/1 column
    present in more than half the rows, a dosage level below its baseline) would give the
    reference law a negative variance `V + b s^2` -- not a law, its CF grows in t and the
    closed form breaks down (NaN past `1 + s_k^2 w = 0`). `b = 0` keeps Q a Gaussian, so
    the identity stays exact; only the residual is a little larger there."""
    if ref.kind == "null":
        return jnp.zeros_like(u), jnp.zeros_like(u)
    if ref.kind == "plugin":
        return u - ell, jnp.zeros_like(u)
    return u - ell, jnp.maximum(u * u - ell * ell, 0.0)


def _zeta(ref: Reference, aux):
    """The reference's row factor `zeta_i(t)` (n, ntau), or None when it is `phi` itself
    (the null reference, whose `Z` sums are the `S` sums)."""
    if ref.kind == "null":
        return None
    if ref.kind == "plugin":
        return jnp.ones_like(aux.phi)
    return jnp.exp(-0.5 * aux.V[:, None] * aux.tau[None, :] ** 2).astype(aux.phi.dtype)


# ----------------------------------------------------------------------------------------
# aux, designs
# ----------------------------------------------------------------------------------------


class SpectralAux(NamedTuple):
    """Per-update data for `glm_spectral_ser`: the observation leaf `y` (`y`, or `(y,
    n_trials)`), the zero-mean offset CF `phi` (n, ntau) of the OTHER effects (and any
    homogeneous Gaussian offset), its per-row variance `V` (n,), and the frequency grid
    `(tau, wq, psi)` (`psi` the kernel: logistic, cloglog (complex) or the probit
    mixture's).

    `log_exposure` (n,) or None: rows with a rate term `- w_i e^{eta_i}`
    (`ResponseModel.exposure`) carry `log w_i + log E e^{o_i}`, the zero-mean offset's
    log-MGF under the same law as `phi` folded in, so the rate's expectation at any
    predictor `eta` is `exp(eta + log_exposure)` (`-inf` for no rate).

    `rows` (k,) or None: on a `RowSplit` design, the rows with a cumulant term. `phi` and
    `V` are then over those rows only, while `y` and `log_exposure` stay over all n rows
    (the linear and rate terms need no grid); `_fourier_aux` gives the restricted view."""

    y: Any
    phi: Any
    V: Any
    tau: Any
    wq: Any
    psi: Any
    log_exposure: Any = None
    rows: Any = None


def _take_rows(tree, rows):
    """Every per-row leaf of `tree` (ndim >= 1) at `rows`; scalars stay."""
    return jax.tree_util.tree_map(lambda a: a[rows] if jnp.ndim(a) >= 1 else a, tree)


def _fourier_aux(aux):
    """The rows the Fourier sums run over, as a plain `SpectralAux` (`rows` None): `aux`
    itself, or on a `RowSplit` its `y` restricted to `aux.rows` and no rate term."""
    if aux.rows is None:
        return aux
    return aux._replace(y=_take_rows(aux.y, aux.rows), log_exposure=None, rows=None)


class TwoLevelDesign(NamedTuple):
    """`x_ij = lo_j + (hi_j - lo_j) B_ij` with `B` 0/1 (dense or BCOO, (n, p)); `rows,
    cols` index the support set (the nonzeros of `B`), for the reference's closed-form
    sums."""

    B: Any
    lo: Any
    hi: Any
    rows: Any
    cols: Any


def two_level_design(X, colmean=None):
    """The two-level split of a design, or None if some column takes three or more values.

    BCOO: every column must store a single nonzero value `v_j` (set membership, or a
    membership scaled per column); `B` is the sparsity pattern with ones, and `colmean`
    (p,) shifts the two levels to `(-c, v - c)` (the implicit centering of the sparse
    path). An empty column takes `v_j = 1`. Dense: each column must take at most two
    distinct values (a 0/1 column, centered or not); `B` marks the upper one."""
    if isinstance(X, jsparse.BCOO):
        p = X.shape[1]
        rows, cols = X.indices[:, 0], X.indices[:, 1]
        hi = jax.ops.segment_max(X.data, cols, num_segments=p)
        lo = jax.ops.segment_min(X.data, cols, num_segments=p)
        if not bool(jnp.all((X.data == hi[cols]) & (X.data != 0.0))):
            return None
        v = jnp.where(lo == hi, hi, 1.0)  # empty columns: segment max/min give -inf/inf
        c = jnp.zeros(p) if colmean is None else jnp.asarray(colmean)
        B = jsparse.BCOO((jnp.ones_like(X.data), X.indices), shape=X.shape)
        return TwoLevelDesign(B, -c, v - c, rows, cols)
    X = jnp.asarray(X)
    lo = jnp.min(X, axis=0)
    hi = jnp.max(X, axis=0)
    if not bool(jnp.all((X == lo[None, :]) | (X == hi[None, :]))):
        return None
    mask = (X == hi[None, :]) & (hi > lo)[None, :]
    rows, cols = jnp.nonzero(mask)
    return TwoLevelDesign(mask.astype(X.dtype), lo, hi, rows, cols)


def ones_design(n: int):
    """The intercept's design: one column of ones (`lo = 0, hi = 1`, every row in the
    support set), so the collapse is the plain row total."""
    return TwoLevelDesign(
        jnp.ones((n, 1)), jnp.zeros(1), jnp.ones(1), jnp.arange(n), jnp.zeros(n, dtype=int)
    )


MAX_LEVELS = 16  # most distinct values per column a design may take and still collapse


class LevelDesign(NamedTuple):
    """A design whose columns take at most `MAX_LEVELS` distinct values, collapsed over
    them: `levels` (K, p) are the values column j takes, level 0 its BASELINE (the most
    common value; the implicit zero of a BCOO, `-c_j` centered) and the reference's anchor,
    levels 1..K-1 its other values ascending (`active` (K, p) marks the ones a column
    actually has; the rest repeat the baseline with empty groups). Group membership:
    dense, `idx` (n, p) int8 holds each entry's level index; BCOO, `parts` holds one 0/1
    BCOO (n, p) per nonzero level (their nnz sum to the design's). `rows, cols, lvl` index
    the support set (every entry off its baseline) for the reference's closed-form sums;
    `lo, hi` (p,) are the extreme values present (the grid's reach). The two-level case is
    `TwoLevelDesign`, the same collapse without the level axis."""

    idx: Any
    parts: Any
    levels: Any
    active: Any
    rows: Any
    cols: Any
    lvl: Any
    lo: Any
    hi: Any

    @property
    def K(self) -> int:
        return self.levels.shape[0]


def level_design(X, colmean=None, max_levels=MAX_LEVELS):
    """The level collapse of a design (`LevelDesign`), or None if a column takes more than
    `max_levels` distinct values. Dense: every column's values as they are (centered or
    not), baseline = its mode. BCOO: the stored values (a dosage's 1/2, a code), baseline =
    the implicit zero; `colmean` (p,) shifts every level by `-c_j` (the sparse path's
    implicit centering). Built once per fit with NumPy (the data are concrete)."""
    if isinstance(X, jsparse.BCOO):
        return _level_design_bcoo(X, colmean, max_levels)
    return _level_design_dense(np.asarray(X), max_levels)


def _level_design_bcoo(X, colmean, max_levels):
    n, p = X.shape
    data = np.asarray(X.data)
    idx = np.asarray(X.indices)
    keep = data != 0.0  # an explicitly stored zero is the baseline
    data, idx = data[keep], idx[keep]
    vals = np.unique(data)
    if vals.shape[0] > max_levels - 1:
        return None
    K = vals.shape[0] + 1
    c = np.zeros(p) if colmean is None else np.asarray(colmean, dtype=float)
    levels = np.empty((K, p))
    levels[0] = -c
    levels[1:] = vals[:, None] - c[None, :]
    lvl = np.searchsorted(vals, data) + 1  # level index of every stored entry
    counts = np.zeros((K, p))
    np.add.at(counts, (lvl, idx[:, 1]), 1.0)
    counts[0] = n - counts[1:].sum(0)
    active = counts > 0
    parts = tuple(
        jsparse.BCOO(
            (jnp.ones(int(np.sum(lvl == k))), jnp.asarray(idx[lvl == k])), shape=(n, p)
        )
        for k in range(1, K)
    )
    return _finish_level_design(None, parts, levels, active, idx[:, 0], idx[:, 1], lvl)


def _level_design_dense(X, max_levels):
    n, p = X.shape
    shift = X.min(axis=0)
    rel = X - shift[None, :]  # column values relative to the column minimum
    vals = np.unique(rel)
    if vals.shape[0] > max_levels:
        return None
    # global index of each entry's relative value, and per-column counts
    gidx = np.zeros((n, p), dtype=np.int64)
    counts = np.zeros((vals.shape[0], p))
    for g, v in enumerate(vals):
        hit = rel == v
        gidx[hit] = g
        counts[g] = hit.sum(0)
    if int((counts > 0).sum(0).max()) > max_levels:
        return None
    base = np.argmax(counts, axis=0)  # the mode: the baseline level of each column
    # per-column order: baseline first, then the column's other values ascending
    key = np.where(np.arange(vals.shape[0])[:, None] == base[None, :], -1, counts * 0 + np.arange(vals.shape[0])[:, None])
    key = np.where(counts > 0, key, np.inf)  # absent values sort last
    order = np.argsort(key, axis=0, kind="stable")  # (G, p): global index at each slot
    K = int((counts > 0).sum(0).max())
    order = order[:K]
    levels = np.take_along_axis(vals[:, None] + shift[None, :], order, axis=0)  # (K, p)
    active = np.take_along_axis(counts, order, axis=0) > 0
    levels = np.where(active, levels, levels[0][None, :])  # absent slots repeat the base
    slot_of = np.full((vals.shape[0], p), 0, dtype=np.int64)
    np.put_along_axis(slot_of, order, np.arange(K)[:, None] + np.zeros((K, p), dtype=np.int64), axis=0)
    idx = np.take_along_axis(slot_of, gidx, axis=0).astype(np.int8)  # (n, p) level index
    rows, cols = np.nonzero(idx != 0)
    return _finish_level_design(idx, None, levels, active, rows, cols, idx[rows, cols].astype(np.int64))


def _finish_level_design(idx, parts, levels, active, rows, cols, lvl):
    present = np.where(active, levels, np.nan)
    lo = np.nanmin(present, axis=0)
    hi = np.nanmax(present, axis=0)
    return LevelDesign(
        None if idx is None else jnp.asarray(idx),
        parts,
        jnp.asarray(levels),
        jnp.asarray(active.astype(float)),
        jnp.asarray(np.asarray(rows)),
        jnp.asarray(np.asarray(cols)),
        jnp.asarray(np.asarray(lvl)),
        jnp.asarray(lo),
        jnp.asarray(hi),
    )


def _level_members(design, k):
    """The 0/1 membership matrix of nonzero level `k` (dense (n, p) float, or the BCOO
    part): the `B` of the `M^T B` product."""
    if design.parts is not None:
        return design.parts[k - 1]
    return (design.idx == k).astype(jnp.float64) * design.active[k][None, :]


class DenseDesign(NamedTuple):
    """A general dense design, blocked both ways: `Xb` (nb, n, pb) is `X` zero-padded to
    `nb * pb` columns (the reductions over rows: the kernel), `Xr` (nbr, nr, p) zero-padded
    to `nbr * nr` rows (the reductions over columns: the offset CF factors); `lo`, `hi`
    (p,) are the column ranges."""

    Xb: Any
    Xr: Any
    lo: Any
    hi: Any


class ChebDesign(NamedTuple):
    """A dense design under the Chebyshev-in-x collapse: `h` is interpolated in x at the
    `N = theta.shape[0]` Chebyshev nodes `x = mid + half cos(theta_q)` of each column's
    range, which turns the row sum into N levels per column (`_cheb_prepare`)."""

    dense: DenseDesign
    theta: Any

    @property
    def lo(self):
        return self.dense.lo

    @property
    def hi(self):
        return self.dense.hi


class SparseDesign(NamedTuple):
    """A sparse (BCOO) design with general values: column j takes `base_j` off its
    support (0, or `-c_j` under the sparse path's implicit centering) and `vals[e]` at
    stored entry `e` (`rows[e]`, `cols[e]`); `lo, hi` (p,) are the column ranges, the
    baseline included. The exact kernel runs per stored entry against the baseline
    (`_entry_prepare`, O(nnz ntau) per step); `SparseChebDesign` collapses it."""

    rows: Any
    cols: Any
    vals: Any
    base: Any
    lo: Any
    hi: Any


class SparseChebDesign(NamedTuple):
    """A `SparseDesign` under the Chebyshev-in-x collapse (`_cheb_prepare_sparse`): the
    dense collapse's N levels per column, with the moments split into the baseline (one
    row total per column) and a correction over the stored entries."""

    sparse: SparseDesign
    theta: Any

    @property
    def lo(self):
        return self.sparse.lo

    @property
    def hi(self):
        return self.sparse.hi


class RowSplit(NamedTuple):
    """A design split by the rows' cumulant weight. Rows with no cumulant term (every
    `s_ir = 0`: a cloglog row with only a rate term, such as a `y = 0` cloglog row or an
    exact or right-censored proportional-hazards row) add nothing to the Fourier sums.
    The kernel therefore runs those sums on `fourier`, the kernel design of `X[rows]`, and
    the linear term `sum_i y_i x_ij` and the rate term on `full`, the design of all of
    `X`. Per Newton step that is O(k p ntau) + O(n p) instead of O(n p ntau). `X` is
    `X[rows]` (dense or BCOO), for the offset CF on those rows. Built once per fit by
    `CharFnSpectral.row_split`."""

    rows: Any
    X: Any
    fourier: Any
    full: Any


def _fourier_design(design):
    """The design the Fourier sums run on: `design.fourier` on a `RowSplit`."""
    return design.fourier if isinstance(design, RowSplit) else design


def _row_bucket(k):
    """`k` rounded up to 8 steps per doubling (at most 12.5% padding), at least 8."""
    k = max(int(k), 8)
    q = 1 << max(0, k.bit_length() - 4)
    return -(-k // q) * q


def take_matrix_rows(X, rows):
    """`X[rows]` for a dense array or a BCOO matrix (`rows` sorted, NumPy)."""
    if not isinstance(X, jsparse.BCOO):
        return jnp.asarray(X)[jnp.asarray(rows)]
    n, p = X.shape
    pos = np.full(n, -1)
    pos[rows] = np.arange(rows.size)
    idx = np.asarray(X.indices)
    keep = pos[idx[:, 0]] >= 0
    new = np.stack([pos[idx[keep, 0]], idx[keep, 1]], axis=1)
    return jsparse.BCOO((jnp.asarray(np.asarray(X.data)[keep]), jnp.asarray(new)),
                        shape=(int(rows.size), p))


def sparse_design(X, colmean=None):
    """The `SparseDesign` of a BCOO `X` (duplicates summed, stored zeros dropped);
    `colmean` (p,) centers it implicitly. Built once per fit with NumPy."""
    X = jsparse.bcoo_sum_duplicates(X)
    n, p = X.shape
    data = np.asarray(X.data, dtype=float)
    idx = np.asarray(X.indices)
    keep = data != 0.0
    data, idx = data[keep], idx[keep]
    rows, cols = idx[:, 0], idx[:, 1]
    c = np.zeros(p) if colmean is None else np.asarray(colmean, dtype=float)
    base = -c
    vals = data - c[cols]
    lo, hi = base.copy(), base.copy()
    np.minimum.at(lo, cols, vals)
    np.maximum.at(hi, cols, vals)
    return SparseDesign(
        jnp.asarray(rows), jnp.asarray(cols), jnp.asarray(vals), jnp.asarray(base),
        jnp.asarray(lo), jnp.asarray(hi),
    )


def dense_design(X, block_elems=1 << 18):
    """Block a dense `X` (n, p) so each block holds about `block_elems` entries. The
    kernel's working set is a few complex arrays of one block's size; 2^18 entries (4 MB
    per complex array) ran 2.5x faster than 2^21 at n = 5000 (cache-bound)."""
    X = jnp.asarray(X)
    n, p = X.shape
    nb = max(1, -(-(n * p) // block_elems))
    pb = -(-p // nb)  # balanced blocks: < nb padded columns in all
    Xb = jnp.pad(X, ((0, 0), (0, nb * pb - p))).reshape(n, nb, pb).transpose(1, 0, 2)
    nbr = max(1, -(-(n * p) // block_elems))
    nr = -(-n // nbr)
    Xr = jnp.pad(X, ((0, nbr * nr - n), (0, 0))).reshape(nbr, nr, p)
    return DenseDesign(Xb, Xr, jnp.min(X, axis=0), jnp.max(X, axis=0))


def cheb_design(design, N):
    """The N-node Chebyshev collapse (Chebyshev-Gauss nodes) of a `DenseDesign` or a
    `SparseDesign`."""
    theta = jnp.pi * (jnp.arange(N) + 0.5) / N
    if isinstance(design, SparseDesign):
        return SparseChebDesign(design, theta)
    return ChebDesign(design, theta)


def _cheb_matrix(theta):
    """`C` (N, N) mapping values at the Chebyshev-Gauss nodes to the coefficients of the
    degree N - 1 interpolant: `c_r = sum_q C_rq f(x_q)`. Column q holds the coefficients
    of the Lagrange polynomial of node q."""
    N = theta.shape[0]
    C = (2.0 / N) * jnp.cos(jnp.arange(N)[:, None] * theta[None, :])
    return C.at[0].multiply(0.5)


def _mid_half(design):
    lo, hi = design.lo, design.hi
    return 0.5 * (hi + lo), jnp.where(hi > lo, 0.5 * (hi - lo), 1.0)


def _umax(design):
    return jnp.maximum(jnp.abs(design.lo), jnp.abs(design.hi))


def _dense_of(design):
    return design.dense if isinstance(design, ChebDesign) else design


# ----------------------------------------------------------------------------------------
# grid sizing
# ----------------------------------------------------------------------------------------


def _reach(extent, design, m, v, V, kappa):
    """Half-width of the z-range the Fourier sum must represent without aliasing: the
    farthest row `extent = max |eta + c|` (`_offset_extent`), plus the largest effect
    shift `|xt m|`, plus `kappa` sd of the combined offset + effect spread."""
    u = _umax(design)
    shift = float(jnp.max(u * jnp.abs(m)))
    spread = float(jnp.max(V)) + float(jnp.max(u**2 * v))
    return float(extent) + shift + kappa * math.sqrt(max(spread, 0.0))


def spectral_ntau(reach, Tmax, pad, safety=1.3, max_ntau=1 << 14):
    """Smallest trapezoid grid on `[0, Tmax]` whose period `2 pi (ntau - 1) / Tmax` covers
    `safety * reach + pad` (`pad` from `Reference.pad`)."""
    period = safety * reach + pad
    ntau = math.ceil(period * Tmax / (2.0 * math.pi)) + 1
    if ntau > max_ntau:
        raise ValueError(
            f"cf_spectral: required ntau={ntau} exceeds max_ntau={max_ntau} (reach "
            f"{reach:.1f}); the linear predictor or an effect is too large for the grid."
        )
    return ntau


def ladder_ntau(ntau: int, min_ntau: int = 33) -> int:
    """The rung `2^k + 1 >= ntau` of the dyadic grid ladder (every rung's nodes contain
    the rung below's, so `grid_error` can drop every other node)."""
    need = max(int(ntau), int(min_ntau)) - 1
    return (1 << max(0, (need - 1).bit_length())) + 1


def _period(tau):
    return 2.0 * math.pi / float(tau[1] - tau[0])


# ----------------------------------------------------------------------------------------
# the Fourier sums
# ----------------------------------------------------------------------------------------


def _components(base, y, n):
    """`(y, comps)`: the row as `y eta - sum_r s_r A(eta + c_r)` (`ResponseModel.
    softplus_terms`), each `s_r, c_r` broadcast to (n,), `c_r` None for no shift. A
    Bernoulli / Binomial row is one unshifted component of weight 1 / n_trials; the
    two-group marginal is `(+1, 0)` and `(-1, llr)`. Everything the kernel builds from the
    rows is linear in the components, so a row's weights fold into one complex multiplier
    `sum_r s_r e^{i t c_r}` and its moments into `sum_r s_r (eta + c_r)` etc."""
    yy, comps = base.softplus_terms(y)
    yy = jnp.broadcast_to(jnp.asarray(yy, dtype=jnp.float64), (n,))
    out = tuple(
        (jnp.broadcast_to(jnp.asarray(sr, dtype=yy.dtype), (n,)),
         None if cr is None else jnp.broadcast_to(jnp.asarray(cr, dtype=yy.dtype), (n,)))
        for sr, cr in comps
    )
    return yy, out


def _scale_abs(base, y, n):
    """`sum_r |s_r|` per row (n,): the row's total cumulant weight, for roundoff floors and
    error weights (the signed total cancels for the two-group marginal). Spectrum rows:
    their `spectral_scale`, `INT |g''|`."""
    if _is_spectrum(base):
        return jnp.broadcast_to(jnp.asarray(base.spectral_scale(y), dtype=jnp.float64), (n,))
    _, comps = _components(base, y, n)
    return _abs_total(tuple(sr for sr, _ in comps))


@jax.jit
def _abs_total(weights):
    """`sum_r |s_r|` over a tuple of (n,) weights, one fused call (a collapsed noisy row has
    ~2M of them: summed op by op, the dispatches cost more than the arithmetic)."""
    return sum(jnp.abs(sr) for sr in weights)


def _offset_extent(base, y, offset):
    """`max_{i, r} |eta_i + c_ir|` over the components with nonzero weight: the farthest
    point the Fourier sum must represent at rest. Spectrum rows: their `spectral_extent`,
    the farthest the support of `g_i''` sits from `eta_i`."""
    offset = jnp.asarray(offset)
    if _is_spectrum(base):
        return float(base.spectral_extent(y, offset))
    _, comps = _components(base, y, offset.shape[0])
    ext = 0.0
    for sr, cr in comps:
        z = offset if cr is None else offset + cr
        ext = max(ext, float(jnp.max(jnp.where(sr != 0.0, jnp.abs(z), 0.0))))
    return ext


def _weights(tau, wq, psi):
    """Trapezoid x kernel weights for the value (`/t^2`), first-derivative (`/t`) and
    higher channels; the t = 0 node is excluded here and handled by its analytic limit.
    Complex when `psi` is (the cloglog kernel): every sum then reads `Re` / `Im` of the
    weight times the integrand (`_channels`, `_re_dot`)."""
    pos = tau > 0
    ts = jnp.where(pos, tau, 1.0)
    base = wq * psi
    return (
        jnp.where(pos, base / ts**2, 0.0),
        jnp.where(pos, base / ts, 0.0),
        jnp.where(pos, base, 0.0),
    )


def _channels(a, b, s, t, X, cv, c1, c2, axis):
    """The six (m, s)-channels `(val, d_m, d_s, d_mm, d_ms, d_ss)` of a Fourier sum
    `sum_k w_k Re[psi_k F S] / t_k^2` for a factor `F = exp(i t a m - t^2 b s^2 / 2)`,
    `X = F S`: each m-derivative multiplies the integrand by `i t a`, each s-derivative by
    `-t^2 b s` (plus the product rule), so every channel is `Re` or `Im` of the same
    `psi X` under a different real weight. `axis` is the axis reduced (the grid, or the
    rows). A real kernel takes `(Re, Im) X` once; a complex one (cloglog) multiplies
    first, once per weight."""
    if jnp.iscomplexobj(cv):
        r0, i1, r2, i2 = (jnp.real(cv * X), jnp.imag(c1 * X), jnp.real(c2 * X),
                          jnp.imag(c2 * X))
        w0 = w1 = w2 = 1.0
    else:
        re, im = jnp.real(X), jnp.imag(X)
        r0, i1, r2, i2 = re, im, re, im
        w0, w1, w2 = cv, c1, c2
    return jnp.stack(
        [
            jnp.sum(w0 * r0, axis=axis),
            jnp.sum(w1 * (-a * i1), axis=axis),
            jnp.sum(w2 * (-b * s * r2), axis=axis),
            jnp.sum(w2 * (-a * a * r2), axis=axis),
            jnp.sum(w2 * (t * a * b * s * i2), axis=axis),
            jnp.sum(w2 * ((-b + t * t * b * b * s * s) * r2), axis=axis),
        ]
    )


def _re_dot(X, w):
    """`Re[X @ w]` for a real or complex weight vector `w` (real: `Re X @ w`, one real
    product)."""
    return jnp.real(X @ w) if jnp.iscomplexobj(w) else jnp.real(X) @ w


def _im_dot(X, w):
    """`Im[X @ w]`, as `_re_dot`."""
    return jnp.imag(X @ w) if jnp.iscomplexobj(w) else jnp.imag(X) @ w


def _edge(ref: Reference, M0, M1, M2, E0, E1, V0, ell, m, s):
    """The t = 0 node's analytic limit `lim` and the affine term `aff` of the Fourier
    identity, in the six channels, from the weighted design moments over the rows they
    cover: `M_k = sum s_i u^k`, `E_k = sum s_i u^k eta_i`, `V0 = sum s_i V_i`.

    With `Dmu = mu_P - mu_Q` and `Ds2 = s_P^2 - s_Q^2` per row (module docstring), the
    limit is `sum_i s_i [-Ds2_i/2 - Dmu_i eta_i]` and the affine term `sum_i s_i Dmu_i /
    2`. Per reference, `Dmu = (u - a) m` and `Ds2 = (V - V_zeta) + (u^2 - a^2) m^2 + (u^2
    - b) s^2`, which reduce to the moment combinations below. For the per-entry dense
    kernel (`ell = 0`, the only caller): `b = u^2` holds there, never floored."""
    if ref.kind == "null":  # a = b = 0, V_zeta = V
        dmu_eta, dmu, dq_m, dq_s, dV = E1, M1, M2, M2, 0.0
    elif ref.kind == "plugin":  # a = u - ell, b = 0, V_zeta = 0
        dmu_eta, dmu = ell * E0, ell * M0
        dq_m, dq_s, dV = 2.0 * ell * M1 - ell**2 * M0, M2, V0
    else:  # a = u - ell, b = u^2 - ell^2, V_zeta = V
        dmu_eta, dmu = ell * E0, ell * M0
        dq_m, dq_s, dV = 2.0 * ell * M1 - ell**2 * M0, ell**2 * M0, 0.0
    return _edge_assemble(dmu_eta, dmu, dq_m, dq_s, dV, m, s)


def _edge_level(ref: Reference, u, a, b, ng, eg, vg, m, s):
    """`_edge` for one level of a collapsed design: every row in the group sits at the
    same `u` with the reference's `(a, b)` (`_factor_ab`, so the Gaussian floor on `b` is
    honored), and the group moments are `ng = sum s`, `eg = sum s eta`, `vg = sum s V`.
    `Dmu = (u - a) m`, `Ds2 = (V - V_zeta) + (u^2 - a^2) m^2 + (u^2 - b) s^2`."""
    dmu_eta, dmu = (u - a) * eg, (u - a) * ng
    dq_m, dq_s = (u * u - a * a) * ng, (u * u - b) * ng
    dV = vg if ref.kind == "plugin" else 0.0  # V_zeta = 0 under the plug-in, else V
    return _edge_assemble(dmu_eta, dmu, dq_m, dq_s, dV, m, s)


def _edge_assemble(dmu_eta, dmu, dq_m, dq_s, dV, m, s):
    zero = jnp.zeros_like(m)
    lim = jnp.stack(
        [
            -0.5 * (dV + m * m * dq_m + s * s * dq_s) - m * dmu_eta,
            -m * dq_m - dmu_eta,
            -s * dq_s,
            -dq_m + zero,
            zero,
            -dq_s + zero,
        ]
    )
    aff = jnp.stack([0.5 * m * dmu, 0.5 * dmu + zero, zero, zero, zero, zero])
    return lim, aff


def _finish(trap, lim, aff, wq0):
    """Assemble `-(1/pi) [trapezoid + t=0 node] + affine`."""
    return -(trap + wq0 * lim) / jnp.pi + aff


class RowMoments(NamedTuple):
    """The rows' component-summed weights: `s = sum_r s_r`, `se = sum_r s_r (eta + c_r)`
    (each (n,)), and the components themselves for the closed-form reference sums."""

    s: Any
    se: Any
    comps: Any


def _row_weights(aux, offset, base):
    """`W_ik = c_i(t_k) phi_i(t_k) e^{i t_k eta_i}` (n, ntau), `c_i(t) = sum_r s_r e^{i t
    c_r}` the row's component multiplier (just `s_i` for an unshifted row), with `y`, the
    `RowMoments` and `c` itself (for the reference weights)."""
    n = aux.phi.shape[0]
    y, comps = _components(base, aux.y, n)
    t = aux.tau[None, :]
    if _is_spectrum(base):  # the row's own spectrum is the multiplier (psi = 1)
        mult, s_tot, mu = base.spectral_rows(aux.y, aux.tau)
        phase = jnp.exp(1j * t * offset[:, None])
        return (mult * aux.phi * phase, y, RowMoments(s_tot, s_tot * offset + mu, ()),
                mult)
    mult = 0.0
    s_tot = jnp.zeros(n)
    se = jnp.zeros(n)
    for sr, cr in comps:
        mult = mult + (sr[:, None] if cr is None else sr[:, None] * jnp.exp(1j * t * cr[:, None]))
        s_tot = s_tot + sr
        se = se + sr * (offset if cr is None else offset + cr)
    phase = jnp.exp(1j * t * offset[:, None])
    return mult * aux.phi * phase, y, RowMoments(s_tot, se, comps), mult


def _ref_weights(ref, aux, offset, mult):
    """`Z_ik = c_i(t_k) zeta_i(t_k) e^{i t_k eta_i}` (n, ntau), or None for the null
    reference."""
    zeta = _zeta(ref, aux)
    if zeta is None:
        return None
    return mult * zeta * jnp.exp(1j * aux.tau[None, :] * offset[:, None])


# --- closed-form reference sums --------------------------------------------------------


class SupportClosed(NamedTuple):
    """The reference's closed-form sum over a collapsed design's support set: entry `e`
    (row `rows[e]`, column `cols[e]`) has row weight `sw`, offset `eta`, offset variance
    `V`, and its anchored `(a, b)` from `_factor_ab` (two-level: at `hi` anchored at `lo`;
    K-level: at its level anchored at the baseline)."""

    cols: Any
    sw: Any
    eta: Any
    V: Any
    a: Any
    b: Any


class EntryClosed(NamedTuple):
    """The reference's closed-form sum over every entry of a dense design (`a = x`, `b =
    x^2`; anchored at 0). `sw`, `eta` are tuples over the row components."""

    Xb: Any
    sw: Any
    eta: Any
    V: Any


def _closed_prepare(ref, design, aux, offset, rows):
    """The reference's closed-form data. Each row component `(s_r, c_r)` is its own
    entry set at offset `eta + c_r` (one copy per component, concatenated)."""
    if ref.kind == "null":
        return None
    shifted = [
        (sr, offset if cr is None else offset + cr) for sr, cr in rows.comps
    ]
    if isinstance(design, (TwoLevelDesign, LevelDesign)):
        r, c = design.rows, design.cols
        if isinstance(design, TwoLevelDesign):
            a, b = _factor_ab(ref, design.hi, design.lo)
            a, b = a[c], b[c]
        else:
            a, b = _factor_ab(ref, design.levels[design.lvl, c], design.levels[0][c])
        k = len(shifted)
        return SupportClosed(
            jnp.tile(c, k), jnp.concatenate([sr[r] for sr, _ in shifted]),
            jnp.concatenate([z[r] for _, z in shifted]), jnp.tile(aux.V[r], k),
            jnp.tile(a, k), jnp.tile(b, k),
        )
    if isinstance(design, (SparseDesign, SparseChebDesign)):
        sd = design.sparse if isinstance(design, SparseChebDesign) else design
        r, c = sd.rows, sd.cols
        a, b = _factor_ab(ref, sd.vals, sd.base[c])
        k = len(shifted)
        return SupportClosed(
            jnp.tile(c, k), jnp.concatenate([sr[r] for sr, _ in shifted]),
            jnp.concatenate([z[r] for _, z in shifted]), jnp.tile(aux.V[r], k),
            jnp.tile(a, k), jnp.tile(b, k),
        )
    d = _dense_of(design)
    return EntryClosed(
        d.Xb, tuple(sr for sr, _ in shifted), tuple(z for _, z in shifted), aux.V
    )


def _cumulant_derivs(cumulant, z):
    """`(A, A', A'')` at `z` for the rows' cumulant (`CUMULANTS`)."""
    if cumulant == "cloglog":
        return cloglog_cumulant(z)
    sig = jax.nn.sigmoid(z)
    return jax.nn.softplus(z), sig, sig * (1.0 - sig)


def _plugin_channels(cumulant, z, a, sw):
    """`sum sw A(z)` with `z = eta + a m` under the rows' cumulant: the value and its
    m-derivatives; no s-dependence."""
    A0, A1, A2 = _cumulant_derivs(cumulant, z)
    zero = jnp.zeros_like(z)
    return jnp.stack([sw * A0, sw * a * A1, zero, sw * a * a * A2, zero, zero])


def _gauss_channels(order, z, w, a, b, s, sw):
    """`sum sw E_{N(z, w)} A_K` with `z = eta + a m`, `w = V + b s^2`, `A_K` the order-K
    probit mixture, and its (m, s)-derivatives: with `G_k = d^k/dz^k E_{N(z, w)} A_K`
    (closed form, `response.ProbitMixture.integrated_terms`) and `dG/dw = G_2 / 2`,

        d_m = a G_1,  d_s = b s G_2,  d_mm = a^2 G_2,  d_ms = a b s G_3,
        d_ss = b G_2 + b^2 s^2 G_4."""
    sk, pik, _ = _PROBIT_MIXTURES[order]
    lead = (-1,) + (1,) * jnp.ndim(z)
    sk = jnp.asarray(sk).reshape(lead)
    pik = jnp.asarray(pik).reshape(lead)
    r = jnp.sqrt(1.0 + sk**2 * w[None, ...])
    zh = sk * z[None, ...] / r
    q = sk / r
    cdf = _ndtr(zh)
    pdf = jnp.exp(-0.5 * zh * zh) / jnp.sqrt(2.0 * jnp.pi)
    G0 = jnp.sum(pik * (zh * cdf + pdf) / q, 0)
    G1 = jnp.sum(pik * cdf, 0)
    G2 = jnp.sum(pik * q * pdf, 0)
    G3 = -jnp.sum(pik * q**2 * zh * pdf, 0)
    G4 = jnp.sum(pik * q**3 * (zh * zh - 1.0) * pdf, 0)
    return jnp.stack(
        [sw * G0, sw * a * G1, sw * b * s * G2, sw * a * a * G2, sw * a * b * s * G3,
         sw * (b * G2 + b * b * s * s * G4)]
    )


def _closed_terms(ref, closed, m, s):
    """The reference's closed-form `sum_i s_i E_Q A` per column, six channels (6, p);
    zeros for the null reference."""
    p = m.shape[0]
    if closed is None:
        return jnp.zeros((6, p))
    if isinstance(closed, SupportClosed):
        c = closed.cols
        a, b = closed.a, closed.b
        z = closed.eta + a * m[c]
        if ref.kind == "plugin":
            ch = _plugin_channels(ref.cumulant, z, a, closed.sw)
        else:
            ch = _gauss_channels(ref.order, z, closed.V + b * s[c] ** 2, a, b, s[c], closed.sw)
        return segment_sum(ch.T, c, num_segments=p).T
    nb, _, pb = closed.Xb.shape
    pad = nb * pb - p
    mb = jnp.pad(m, (0, pad)).reshape(nb, pb)
    sb = jnp.pad(s, (0, pad)).reshape(nb, pb)

    def block(args):
        x, mj, sj = args
        acc = 0.0
        for sw, eta in zip(closed.sw, closed.eta):
            z = eta[:, None] + x * mj[None, :]
            sw = sw[:, None]
            if ref.kind == "plugin":
                ch = _plugin_channels(ref.cumulant, z, x, sw)
            else:
                w = closed.V[:, None] + x * x * sj[None, :] ** 2
                ch = _gauss_channels(ref.order, z, w, x, x * x, sj[None, :], sw)
            acc = acc + jnp.sum(ch, axis=1)
        return acc  # (6, pb)

    out = jax.lax.map(block, (closed.Xb, mb, sb))  # (nb, 6, pb)
    return out.transpose(1, 0, 2).reshape(6, nb * pb)[:, :p]


# --- the rate term --------------------------------------------------------------------
#
# A row's rate term `- w_i e^{eta_i}` integrates in closed form: at `b ~ N(m, s^2)` on a
# column with value `u_ij`, `E w_i e^{eta_i + o_i + u_ij b} = r_i exp(u_ij m + u_ij^2 s^2
# / 2)`, `r_i = exp(eta_i + log_exposure_i)` (`SpectralAux.log_exposure` holds the offset's
# log-MGF). No grid, so no aliasing: the rate rides next to the Fourier sum, collapsed the
# way the design collapses (exact on every design, the Chebyshev ones included: their
# interpolation is of the CF factor only).


class Exposure(NamedTuple):
    """The rate term's per-update data. Collapsed designs: `u` (K, p) the levels and `r`
    (K, p) the rates summed over each level's rows. Dense: `u` None, `r` (n,) per row.
    Sparse: `u` None, `r` (n,) per row, the baseline taking the row total. `total` is `sum_i
    r_i`, the term's size at rest (the solve's roundoff floor)."""

    u: Any
    r: Any
    total: Any


def _exposure_prepare(design, aux, offset):
    """`Exposure` for this update, or None when no row has a rate term."""
    if aux.log_exposure is None:
        return None
    r = jnp.exp(offset + aux.log_exposure)
    tot = jnp.sum(r)
    if isinstance(design, TwoLevelDesign):
        r1 = (r[None, :] @ design.B)[0]
        return Exposure(jnp.stack([design.hi, design.lo]),
                        jnp.stack([r1, jnp.maximum(tot - r1, 0.0)]), tot)
    if isinstance(design, LevelDesign):
        R = [(r[None, :] @ _level_members(design, k))[0] for k in range(1, design.K)]
        r0 = jnp.maximum(tot - sum(R), 0.0) if R else jnp.full(design.levels.shape[1], tot)
        return Exposure(design.levels, jnp.stack([r0] + R), tot)
    return Exposure(None, r, tot)


def _rate_channels(u, r, m, s):
    """The six channels of `r exp(u m + u^2 s^2 / 2)` (elementwise; `r = 0` entries are 0
    even where the exponential overflows)."""
    u2 = u * u
    g = jnp.where(r > 0.0, r * jnp.exp(u * m + 0.5 * u2 * s * s), 0.0)
    return jnp.stack([g, u * g, u2 * s * g, u2 * g, u2 * u * s * g, (u2 + u2 * u2 * s * s) * g])


def _exposure_terms(design, ex, m, s):
    """`sum_i E w_i e^{eta_i + o_i + u_ij b}` per column at `b ~ N(m, s^2)` and its (m,
    s)-derivatives, (6, p)."""
    if ex.u is not None:  # collapsed: one term per level
        return jnp.sum(_rate_channels(ex.u, ex.r, m[None, :], s[None, :]), axis=1)
    if isinstance(design, (SparseDesign, SparseChebDesign)):
        sd = design.sparse if isinstance(design, SparseChebDesign) else design
        p = m.shape[0]
        c = sd.cols
        base = _rate_channels(sd.base, ex.total + 0.0 * m, m, s)
        rr = ex.r[sd.rows]
        jump = (_rate_channels(sd.vals, rr, m[c], s[c])
                - _rate_channels(sd.base[c], rr, m[c], s[c]))
        return base + segment_sum(jump.T, c, num_segments=p).T
    d = _dense_of(design)
    p = m.shape[0]
    mb, sb = _blocked(d, m, 0.0), _blocked(d, s, 0.0)

    def block(args):
        x, mj, sj = args
        return jnp.sum(_rate_channels(x, ex.r[:, None], mj[None, :], sj[None, :]), axis=1)

    out = jax.lax.map(block, (d.Xb, mb, sb))  # (nb, 6, pb)
    nb, _, pb = d.Xb.shape
    return out.transpose(1, 0, 2).reshape(6, nb * pb)[:, :p]


# --- the per-update data of the kernel --------------------------------------------------


class LevelPre(NamedTuple):
    """A collapsed design's per-update data: K levels `u` (K, p) with their group sums
    `S`, `Z` (K, p, ntau) of the row weights `W`, `Z` and the weighted moments `ng, eg,
    vg = sum s, sum s eta, sum s V` over each group (K, p); the anchor `ell` (p,); the
    reference's closed-form data."""

    u: Any
    S: Any
    Z: Any
    ng: Any
    eg: Any
    vg: Any
    ell: Any
    closed: Any
    expo: Any = None  # the rate term (`Exposure`), or None


class EntryPre(NamedTuple):
    """A dense design's per-entry data: the row weights transposed for the scan over the
    grid, `WT` (ntau, n) and `ZT` (ntau, n) or None, the column-free `sum_i Re W_ik`, the
    moments `(M0, E0, V0)` (scalars) and `(M1, M2, E1)` (p,), the closed-form data."""

    WT: Any
    ZT: Any
    sum_re: Any
    mom: Any
    closed: Any
    expo: Any = None


def _collapse(ref, design, aux, offset, base):
    """Two-level collapse: the group sums over the support set and its complement from ONE
    `M^T B` product, `M = [Re W, Im W, (Re Z, Im Z), s, s eta, s V, y]`."""
    ntau = aux.phi.shape[1]
    W, y, rows, mult = _row_weights(aux, offset, base)
    Z = _ref_weights(ref, aux, offset, mult)
    cols = [jnp.real(W), jnp.imag(W)]
    if Z is not None:
        cols += [jnp.real(Z), jnp.imag(Z)]
    cols.append(jnp.stack([rows.s, rows.se, rows.s * aux.V, y], axis=1))
    M = jnp.concatenate(cols, axis=1)
    R = M.T @ design.B  # (c, p); dense @ BCOO keeps the u @ X form
    tot = jnp.sum(M, axis=0)
    S1 = (R[:ntau] + 1j * R[ntau : 2 * ntau]).T
    S_all = (tot[:ntau] + 1j * tot[ntau : 2 * ntau])[None, :]
    off = 2 * ntau
    S = jnp.stack([S1, S_all - S1])
    if Z is not None:
        Z1 = (R[off : off + ntau] + 1j * R[off + ntau : off + 2 * ntau]).T
        Z_all = (tot[off : off + ntau] + 1j * tot[off + ntau : off + 2 * ntau])[None, :]
        Zs = jnp.stack([Z1, Z_all - Z1])
        off += 2 * ntau
    else:
        Zs = S
    n1, e1, v1, y1 = R[off], R[off + 1], R[off + 2], R[off + 3]
    n0, e0, v0, y0 = (tot[off + k] - R[off + k] for k in range(4))
    hi, lo = design.hi, design.lo
    ytil = hi * y1 + lo * y0  # sum_i y_i xt_ij
    pre = LevelPre(
        jnp.stack([hi, lo]), S, Zs, jnp.stack([n1, n0]), jnp.stack([e1, e0]),
        jnp.stack([v1, v0]), lo, _closed_prepare(ref, design, aux, offset, rows),
    )
    return pre, ytil


def _collapse_levels(ref, design, aux, offset, base):
    """K-level collapse (`LevelDesign`): the group sums of every nonzero level from one
    `M^T B_k` product each (`M` as in `_collapse`), the baseline's as the remainder of
    the row totals. Exact: the levels ARE the column values."""
    ntau = aux.phi.shape[1]
    W, y, rows, mult = _row_weights(aux, offset, base)
    Z = _ref_weights(ref, aux, offset, mult)
    cols = [jnp.real(W), jnp.imag(W)]
    if Z is not None:
        cols += [jnp.real(Z), jnp.imag(Z)]
    cols.append(jnp.stack([rows.s, rows.se, rows.s * aux.V, y], axis=1))
    M = jnp.concatenate(cols, axis=1)
    tot = jnp.sum(M, axis=0)
    K = design.K
    R = [M.T @ _level_members(design, k) for k in range(1, K)]  # (c, p) each
    R0 = tot[:, None] - sum(R)
    R = jnp.stack([R0] + R)  # (K, c, p)
    S = (R[:, :ntau] + 1j * R[:, ntau : 2 * ntau]).transpose(0, 2, 1)  # (K, p, ntau)
    off = 2 * ntau
    if Z is not None:
        Zs = (R[:, off : off + ntau] + 1j * R[:, off + ntau : off + 2 * ntau]).transpose(0, 2, 1)
        off += 2 * ntau
    else:
        Zs = S
    ng, eg, vg, yg = R[:, off], R[:, off + 1], R[:, off + 2], R[:, off + 3]
    u = design.levels
    ytil = jnp.sum(u * yg, axis=0)  # sum_i y_i xt_ij
    pre = LevelPre(u, S, Zs, ng, eg, vg, u[0], _closed_prepare(ref, design, aux, offset, rows))
    return pre, ytil


def _blocked(design, a, fill):
    nb, _, pb = design.Xb.shape
    p = a.shape[0]
    return jnp.pad(a, (0, nb * pb - p), constant_values=fill).reshape(nb, pb)


def _dense_moments(design, y, s, se):
    """`(ytil, M1, M2, E1)` = `sum_i y x`, `sum_i s x`, `sum_i s x^2`, `sum_i se x`
    (p,) over the column blocks (`se = sum_r s_r (eta + c_r)`, `RowMoments`)."""
    p = design.lo.shape[0]
    nb, _, pb = design.Xb.shape

    def colsum(w, X):  # sum_i w_i X_ij over the blocks -> (p,)
        out = jax.lax.map(lambda x: w @ x, X)
        return out.reshape(nb * pb)[:p]

    X2 = design.Xb * design.Xb
    return colsum(y, design.Xb), colsum(s, design.Xb), colsum(s, X2), colsum(se, design.Xb)


def _design_ytil(design, y):
    """`sum_i y_i xt_ij` (p,) on any uncollapsed kernel design (two-level, level, dense,
    sparse): the linear term of a `RowSplit`, which runs over every row."""
    if isinstance(design, TwoLevelDesign):
        y1 = (y[None, :] @ design.B)[0]
        return design.hi * y1 + design.lo * (jnp.sum(y) - y1)
    if isinstance(design, LevelDesign):
        Y = [(y[None, :] @ _level_members(design, k))[0] for k in range(1, design.K)]
        y0 = jnp.sum(y) - sum(Y) if Y else jnp.full(design.levels.shape[1], jnp.sum(y))
        return jnp.sum(design.levels * jnp.stack([y0] + Y), axis=0)
    if isinstance(design, (SparseDesign, SparseChebDesign)):
        return _sparse_ytil(design.sparse if isinstance(design, SparseChebDesign) else design, y)
    d = _dense_of(design)
    return _dense_moments(d, y, y, y)[0]


def _dense_prepare(ref, design, aux, offset, base):
    W, y, rows, mult = _row_weights(aux, offset, base)
    Z = _ref_weights(ref, aux, offset, mult)
    ytil, M1, M2, E1 = _dense_moments(design, y, rows.s, rows.se)
    mom = (jnp.sum(rows.s), jnp.sum(rows.se), jnp.sum(rows.s * aux.V), M1, M2, E1)
    # the null's "- 1" term reads Re[psi sum_i W]: the real part suffices for a real kernel
    sum_w = jnp.sum(W, axis=0) if jnp.iscomplexobj(aux.psi) else jnp.sum(jnp.real(W), axis=0)
    pre = EntryPre(
        W.T, None if Z is None else Z.T, sum_w, mom,
        _closed_prepare(ref, design, aux, offset, rows),
    )
    return pre, ytil


def _cheb_prepare(ref, design, aux, offset, base):
    """The Chebyshev-in-x collapse. With `h` interpolated at the nodes `u_q` of each
    column's range, `h(x) ~ sum_q l_q(x) h(u_q)` (`l_q` the Lagrange polynomials), so

        sum_i W_ik h(x_ij) ~ sum_q h(u_qj) N_qjk,    N_qjk = sum_i W_ik l_q(xhat_ij),

    a sum over N levels like the two-level collapse, with exact level sums `sum_q N_q =
    sum_i W` (constants interpolate exactly, and so do the quadratic design moments the
    edge terms need). `N = C^T M` from the Chebyshev moments `M_r = T_r(Xhat)^T [W, Z,
    s, s eta, s V]`: one GEMM per degree, the `T_r` by their recurrence, block by block
    over the columns."""
    d = design.dense
    ntau = aux.phi.shape[1]
    N = design.theta.shape[0]
    p = d.lo.shape[0]
    W, y, rows, mult = _row_weights(aux, offset, base)
    Z = _ref_weights(ref, aux, offset, mult)
    cols = [jnp.real(W), jnp.imag(W)]
    if Z is not None:
        cols += [jnp.real(Z), jnp.imag(Z)]
    cols.append(jnp.stack([rows.s, rows.se, rows.s * aux.V], axis=1))
    Wri = jnp.concatenate(cols, axis=1)  # (n, c)
    C = _cheb_matrix(design.theta)
    mid, half = _mid_half(d)

    def block(args):
        x, mj, hj = args
        xh = (x - mj[None, :]) / hj[None, :]
        T0, T1 = jnp.ones_like(xh), xh

        def step(c, _):
            a, b = c
            nxt = 2.0 * xh * b - a
            return (b, nxt), nxt.T @ Wri

        _, Ms = jax.lax.scan(step, (T0, T1), None, length=max(N - 2, 0))
        M = jnp.concatenate([(T0.T @ Wri)[None], (T1.T @ Wri)[None], Ms])[:N]
        return jnp.einsum("rq,rjk->qjk", C, M)  # (N, pb, c)

    nb, _, pb = d.Xb.shape
    Nq = jax.lax.map(block, (d.Xb, _blocked(d, mid, 0.0), _blocked(d, half, 1.0)))
    Nq = Nq.transpose(1, 0, 2, 3).reshape(N, nb * pb, -1)[:, :p]
    S = Nq[..., :ntau] + 1j * Nq[..., ntau : 2 * ntau]
    off = 2 * ntau
    if Z is not None:
        Zs = Nq[..., off : off + ntau] + 1j * Nq[..., off + ntau : off + 2 * ntau]
        off += 2 * ntau
    else:
        Zs = S
    ng, eg, vg = Nq[..., off], Nq[..., off + 1], Nq[..., off + 2]
    u = mid[None, :] + half[None, :] * jnp.cos(design.theta)[:, None]  # (N, p)
    ytil = _dense_moments(d, y, rows.s, rows.se)[0]
    pre = LevelPre(u, S, Zs, ng, eg, vg, jnp.zeros(p), _closed_prepare(ref, design, aux, offset, rows))
    return pre, ytil


def _row_matrix(ref, aux, offset, base):
    """`(Wri, W, Z, y, rows)`: the real row matrix `[Re W, Im W, (Re Z, Im Z), s, s eta,
    s V]` (n, c) the collapses reduce, and its pieces."""
    W, y, rows, mult = _row_weights(aux, offset, base)
    Z = _ref_weights(ref, aux, offset, mult)
    cols = [jnp.real(W), jnp.imag(W)]
    if Z is not None:
        cols += [jnp.real(Z), jnp.imag(Z)]
    cols.append(jnp.stack([rows.s, rows.se, rows.s * aux.V], axis=1))
    return jnp.concatenate(cols, axis=1), W, Z, y, rows


def _split_channels(Nq, ntau, has_z):
    """`(S, Zs, ng, eg, vg)` from the reduced row matrix (..., c)."""
    S = Nq[..., :ntau] + 1j * Nq[..., ntau : 2 * ntau]
    off = 2 * ntau
    if has_z:
        Zs = Nq[..., off : off + ntau] + 1j * Nq[..., off + ntau : off + 2 * ntau]
        off += 2 * ntau
    else:
        Zs = S
    return S, Zs, Nq[..., off], Nq[..., off + 1], Nq[..., off + 2]


def _sparse_ytil(sd, y):
    """`sum_i y_i xt_ij` on a `SparseDesign`: the baseline times `sum y` plus the stored
    entries' jumps."""
    p = sd.lo.shape[0]
    jump = segment_sum(y[sd.rows] * (sd.vals - sd.base[sd.cols]), sd.cols, num_segments=p)
    return sd.base * jnp.sum(y) + jump


def _cheb_prepare_sparse(ref, design, aux, offset, base):
    """The Chebyshev-in-x collapse of a `SparseDesign`. As `_cheb_prepare`, `N = C^T M`
    with `M_r = T_r(Xhat)^T Wri`, but every off-support entry of column j sits at the
    baseline `xhat_j(base_j)`, so

        M_r,j = T_r(xb_j) sum_i Wri_i + sum_{e in supp j} [T_r(xhat_e) - T_r(xb_j)] Wri_{r_e},

    one row total and one SpMM over the stored entries per degree: O(N nnz c), no dense
    fill. The reference is anchored at the baseline (`ell = base`), so its closed form runs
    over the stored entries only (`SupportClosed`), as on a `LevelDesign`."""
    sd = design.sparse
    ntau = aux.phi.shape[1]
    n = aux.phi.shape[0]
    N = design.theta.shape[0]
    p = sd.lo.shape[0]
    Wri, _, Z, y, rows = _row_matrix(ref, aux, offset, base)
    tot = jnp.sum(Wri, axis=0)  # (c,)
    mid, half = _mid_half(sd)
    xe = (sd.vals - mid[sd.cols]) / half[sd.cols]
    xb = (sd.base - mid) / half
    idx = jnp.stack([sd.rows, sd.cols], axis=1)

    def moment(Te, Tb):  # (p, c)
        D = jsparse.BCOO((Te - Tb[sd.cols], idx), shape=(n, p))
        return Tb[:, None] * tot[None, :] + (Wri.T @ D).T

    def step(c, _):
        e0, e1, b0, b1 = c
        e2, b2 = 2.0 * xe * e1 - e0, 2.0 * xb * b1 - b0
        return (e1, e2, b1, b2), moment(e2, b2)

    one_e, one_b = jnp.ones_like(xe), jnp.ones_like(xb)
    M0 = moment(one_e, one_b)
    M1 = moment(xe, xb)
    _, Ms = jax.lax.scan(step, (one_e, xe, one_b, xb), None, length=max(N - 2, 0))
    M = jnp.concatenate([M0[None], M1[None], Ms])[:N]  # (N, p, c)
    Nq = jnp.einsum("rq,rjc->qjc", _cheb_matrix(design.theta), M)
    S, Zs, ng, eg, vg = _split_channels(Nq, ntau, Z is not None)
    u = mid[None, :] + half[None, :] * jnp.cos(design.theta)[:, None]  # (N, p)
    pre = LevelPre(u, S, Zs, ng, eg, vg, sd.base,
                   _closed_prepare(ref, design, aux, offset, rows))
    return pre, _sparse_ytil(sd, y)


class SparseEntryPre(NamedTuple):
    """A `SparseDesign`'s per-update data for the exact kernel: the baseline as a
    one-level `LevelPre` over EVERY row (column j at `base_j`), the row weights `W`, `Z`
    (n, ntau; `Z` None for the null reference) and moments `(s, s eta, s V)` (n,) the
    stored entries gather, and the reference's closed form over the stored entries."""

    level: Any
    W: Any
    Z: Any
    mom: Any
    expo: Any = None


def _entry_prepare(ref, design, aux, offset, base):
    """The exact kernel on a `SparseDesign`: every row at the baseline (one level, the
    row totals), plus, per stored entry, its row moved from the baseline to its value
    (`_entry_sums`)."""
    ntau = aux.phi.shape[1]
    p = design.lo.shape[0]
    Wri, W, Z, y, rows = _row_matrix(ref, aux, offset, base)
    tot = jnp.broadcast_to(jnp.sum(Wri, axis=0), (1, p, Wri.shape[1]))
    S, Zs, ng, eg, vg = _split_channels(tot, ntau, Z is not None)
    level = LevelPre(design.base[None, :], S, Zs, ng, eg, vg, design.base,
                     _closed_prepare(ref, design, aux, offset, rows))
    mom = (rows.s, rows.se, rows.s * aux.V)
    return SparseEntryPre(level, W, Z, mom), _sparse_ytil(design, y)


def _entry_sums(ref, design, pre, aux, m, s, chunk_elems=1 << 20):
    """The trapezoid sums of a `SparseDesign`, exactly: the baseline level over every row
    (`_level_sums`), plus per stored entry `f(x_e) - f(base_j)`, `f(u)` one row's level
    term at `u` (its trapezoid channels, reference factor and t = 0 edge), summed into
    its column. Chunked over the entries (`chunk_elems` entries x nodes per chunk)."""
    trap, lim, aff = _level_sums(ref, pre.level, aux, m, s)
    cv, c1, c2 = _weights(aux.tau, aux.wq, aux.psi)
    t = aux.tau[None, :]
    ntau = aux.tau.shape[0]
    p = m.shape[0]
    nnz = design.rows.shape[0]
    size = max(1, min(nnz, chunk_elems // ntau))
    nch = -(-nnz // size)
    pad = nch * size - nnz
    r = jnp.pad(design.rows, (0, pad)).reshape(nch, size)
    c = jnp.pad(design.cols, (0, pad)).reshape(nch, size)
    u = jnp.pad(design.vals, (0, pad)).reshape(nch, size)
    live = jnp.pad(jnp.ones(nnz), (0, pad)).reshape(nch, size)
    s_r, se_r, sv_r = pre.mom

    def level_term(uu, ell, W, Z, mm, ss, ng, eg, vg):
        u1 = uu[:, None]
        P = jnp.exp(1j * t * u1 * mm[:, None] - 0.5 * t**2 * u1**2 * ss[:, None] ** 2)
        PW = P * W
        tr = _channels(u1, u1 * u1, ss[:, None], t, PW, cv, c1, c2, 1)
        a, b = _factor_ab(ref, u1, ell[:, None])
        Zr = W if Z is None else Z
        Q = jnp.exp(1j * t * a * mm[:, None] - 0.5 * t**2 * b * ss[:, None] ** 2)
        QZ = Q * Zr
        tr = tr - _channels(a, b, ss[:, None], t, QZ, cv, c1, c2, 1)
        li, af = _edge_level(ref, uu, a[:, 0], b[:, 0], ng, eg, vg, mm, ss)
        return tr, li, af

    def body(acc, xs):
        rr, cc, ue, lv = xs
        W = pre.W[rr]
        Z = None if pre.Z is None else pre.Z[rr]
        mm, ss, ub, ell = m[cc], s[cc], design.base[cc], design.base[cc]
        ng, eg, vg = s_r[rr] * lv, se_r[rr] * lv, sv_r[rr] * lv
        ue = jnp.where(lv > 0, ue, ub)  # padding sits at the baseline: no contribution
        hi = level_term(ue, ell, W, Z, mm, ss, ng, eg, vg)
        lo = level_term(ub, ell, W, Z, mm, ss, ng, eg, vg)
        out = tuple(
            a_ + segment_sum((h - l_).T, cc, num_segments=p).T
            for a_, h, l_ in zip(acc, hi, lo)
        )
        return out, None

    (trap, lim, aff), _ = jax.lax.scan(body, (trap, lim, aff), (r, c, u, live))
    return trap, lim, aff


def _check_cumulant(ref, base):
    if ref.cumulant != cumulant_of(base):
        raise ValueError(
            f"cf_spectral: the reference integrates the {ref.cumulant!r} cumulant but "
            f"{type(base).__name__} rows are {cumulant_of(base)!r} "
            "(build it with CharFnSpectral.ref_for(base))."
        )


@partial(jax.jit, static_argnames=("ref", "base"))
def _prepare(ref, design, aux, offset, base):
    """Everything the kernel's Newton loop reads that does not depend on `(m, s)`:
    `(pre, ytil)` with `ytil = sum_i y_i xt_ij`. On a `RowSplit` the Fourier data come
    from the rows with a cumulant term and `ytil` and the rate term from every row."""
    _check_cumulant(ref, base)
    if not isinstance(design, RowSplit):
        pre, ytil = _prepare_rows(ref, design, aux, offset, base)
        return pre._replace(expo=_exposure_prepare(design, aux, offset)), ytil
    pre, _ = _prepare_rows(ref, design.fourier, _fourier_aux(aux), offset[aux.rows], base)
    y, _ = _components(base, aux.y, offset.shape[0])
    return (pre._replace(expo=_exposure_prepare(design.full, aux, offset)),
            _design_ytil(design.full, y))


def _prepare_rows(ref, design, aux, offset, base):
    """`_prepare` on one design over the rows of `aux`, without the rate term."""
    if isinstance(design, DenseDesign):
        pre, ytil = _dense_prepare(ref, design, aux, offset, base)
    elif isinstance(design, ChebDesign):
        pre, ytil = _cheb_prepare(ref, design, aux, offset, base)
    elif isinstance(design, SparseChebDesign):
        pre, ytil = _cheb_prepare_sparse(ref, design, aux, offset, base)
    elif isinstance(design, SparseDesign):
        pre, ytil = _entry_prepare(ref, design, aux, offset, base)
    elif isinstance(design, LevelDesign):
        pre, ytil = _collapse_levels(ref, design, aux, offset, base)
    else:
        pre, ytil = _collapse(ref, design, aux, offset, base)
    return pre, ytil


def _level_sums(ref, pre, aux, m, s):
    """The trapezoid sums of a collapsed design: column j takes the values `pre.u[:, j]`
    (K, p) with group sums `pre.S, pre.Z` (K, p, ntau); one term per level, scanned so the
    working set is one (p, ntau) slab. Returns `(trap, lim, aff)`, each (6, p)."""
    cv, c1, c2 = _weights(aux.tau, aux.wq, aux.psi)
    t = aux.tau[None, :]
    mm, ss = m[:, None], s[:, None]
    ell = pre.ell

    def step(carry, level):
        trap, lim, aff = carry
        u, S, Z, ng, eg, vg = level
        uu = u[:, None]
        P = jnp.exp(1j * t * uu * mm - 0.5 * t**2 * uu**2 * ss**2)
        PS = P * S
        trap = trap + _channels(uu, uu * uu, ss, t, PS, cv, c1, c2, 1)
        a, b = _factor_ab(ref, uu, ell[:, None])
        Q = jnp.exp(1j * t * a * mm - 0.5 * t**2 * b * ss**2)
        QZ = Q * Z
        trap = trap - _channels(a, b, ss, t, QZ, cv, c1, c2, 1)
        lim_u, aff_u = _edge_level(ref, u, a[:, 0], b[:, 0], ng, eg, vg, m, s)
        return (trap, lim + lim_u, aff + aff_u), None

    zero = jnp.zeros((6, m.shape[0]))
    (trap, lim, aff), _ = jax.lax.scan(
        step, (zero, zero, zero), (pre.u, pre.S, pre.Z, pre.ng, pre.eg, pre.vg)
    )
    return trap, lim, aff


def _dense_sums(ref, design, aux, pre, m, s):
    """The trapezoid sums of a dense design, per entry: over column blocks (`lax.map`)
    and, inside each, over the grid (`lax.scan`), with the effect factor `h` and the
    reference phase `e^{i t x m}` by their recurrences on the uniform grid (`h_{k+1} =
    h_k r g^{2k+1}`, `r = e^{i dt x m}`, `g = e^{-dt^2 x^2 s^2 / 2}`): one complex
    multiply per entry and node, not an exponential."""
    cv, c1, c2 = _weights(aux.tau, aux.wq, aux.psi)
    tau = aux.tau
    dt = tau[1] - tau[0]
    nb, n, pb = design.Xb.shape
    p = m.shape[0]
    mb, sb = _blocked(design, m, 0.0), _blocked(design, s, 0.0)
    ZT = pre.WT if pre.ZT is None else pre.ZT  # null: unused (handled by sum_re)
    kind = ref.kind

    def block(args):
        x, mj, sj = args
        x2 = x * x
        sj_ = sj[None, :]
        r = jnp.exp(1j * dt * x * mj[None, :])
        g = jnp.exp(-0.5 * dt**2 * x2 * sj_**2)
        g2 = g * g

        def step(carry, inp):
            h, e, gk, acc = carry  # h = h_k, e = r^k, gk = g^{2k+1}
            w, z, a0, a1, a2, t = inp
            if kind == "gaussian":
                PW = h * (w - z)[:, None]  # P (W - Z): the reference factor is h itself
            else:
                PW = h * w[:, None]
            acc = acc + _channels(x, x2, sj_, t, PW, a0, a1, a2, 0)
            if kind == "plugin":
                QZ = e * z[:, None]
                acc = acc - _channels(x, 0.0, sj_, t, QZ, a0, a1, a2, 0)
            return (h * r * gk, e * r, gk * g2, acc), None

        ones = jnp.ones((n, pb), pre.WT.dtype)
        init = (ones, ones, g, jnp.zeros((6, pb)))
        (_, _, _, acc), _ = jax.lax.scan(step, init, (pre.WT, ZT, cv, c1, c2, tau))
        return acc

    out = jax.lax.map(block, (design.Xb, mb, sb))  # (nb, 6, pb)
    trap = out.transpose(1, 0, 2).reshape(6, nb * pb)[:, :p]
    if kind == "null":
        # the "- 1" of (h - 1): every row's weight, the same for every column
        trap = trap.at[0].add(-_re_dot(pre.sum_re, cv))
    M0, E0, V0, M1, M2, E1 = pre.mom
    lim, aff = _edge(ref, M0, M1, M2, E0, E1, V0, jnp.zeros_like(m), m, s)
    return trap, lim, aff


def _spectral_terms(ref, design, aux, pre, m, s, rate=True):
    """`sum_i s_i E A(eta_i + xt_ij b + o'_i)` for each column at `b ~ N(m, s^2)` up to a
    per-column constant, with its (m, s)-derivatives: `(val, d_m, d_s, d_mm, d_ms,
    d_ss)`, (6, p), plus the rows' rate term `sum_i E w_i e^{eta_i + ...}` when there is
    one (and `rate`). The constant is the reference's off-support contribution and cancels
    against `terms(0, 0)`, the null. `pre` is `_prepare`'s first output for the same
    reference and design."""
    full = design.full if isinstance(design, RowSplit) else design
    design = _fourier_design(design)
    if isinstance(pre, EntryPre):
        trap, lim, aff = _dense_sums(ref, design, aux, pre, m, s)
        closed = pre.closed
    elif isinstance(pre, SparseEntryPre):
        trap, lim, aff = _entry_sums(ref, design, pre, aux, m, s)
        closed = pre.level.closed
    else:
        trap, lim, aff = _level_sums(ref, pre, aux, m, s)
        closed = pre.closed
    T = _finish(trap, lim, aff, aux.wq[0]) + _closed_terms(ref, closed, m, s)
    if rate and pre.expo is not None:
        T = T + _exposure_terms(full, pre.expo, m, s)
    return T


def _coarsen(aux, pre):
    """The same sums on the ladder rung below: every other node (`ntau = 2^k + 1`, so
    both endpoints stay), trapezoid weights doubled."""
    aux_c = aux._replace(
        phi=aux.phi[:, ::2], tau=aux.tau[::2], wq=2.0 * aux.wq[::2], psi=aux.psi[::2]
    )
    if isinstance(pre, EntryPre):
        pre_c = pre._replace(
            WT=pre.WT[::2], ZT=None if pre.ZT is None else pre.ZT[::2], sum_re=pre.sum_re[::2]
        )
    elif isinstance(pre, SparseEntryPre):
        lv = pre.level
        pre_c = pre._replace(
            level=lv._replace(S=lv.S[..., ::2], Z=lv.Z[..., ::2]), W=pre.W[:, ::2],
            Z=None if pre.Z is None else pre.Z[:, ::2],
        )
    else:
        pre_c = pre._replace(S=pre.S[..., ::2], Z=pre.Z[..., ::2])
    return aux_c, pre_c


def _grid_error(ref, design, aux, pre, m, s):
    """Estimated aliasing of this rung's sums at `(m, s)`, six channels (6, p), from the
    two rungs below (free: every other node, then every fourth). With `d1 = |T_k -
    T_{k-1}|` (the rung below's error) and `d2 = |T_{k-1} - T_{k-2}|`, the aliasing of a
    trapezoid sum decays exponentially in the node count once the period clears the
    reach, so doubling the grid squares the error and `err_k ~ d1 (d1/d2)^2`. The
    estimate takes one factor of the ratio, `d1 min(1, d1/d2)`: conservative, and it
    falls back to `d1` itself where the rungs are not yet converging (`d1 >= d2`)."""
    aux_1, pre_1 = _coarsen(aux, pre)
    aux_2, pre_2 = _coarsen(aux_1, pre_1)
    # the rate term has no grid: it would only add its roundoff to the rung differences
    fine = _spectral_terms(ref, design, aux, pre, m, s, rate=False)
    T1 = _spectral_terms(ref, design, aux_1, pre_1, m, s, rate=False)
    T2 = _spectral_terms(ref, design, aux_2, pre_2, m, s, rate=False)
    d1 = jnp.abs(fine - T1)
    d2 = jnp.abs(T1 - T2)
    ratio = jnp.where(d2 > 0.0, jnp.minimum(d1 / jnp.where(d2 > 0.0, d2, 1.0), 1.0), 1.0)
    return d1 * ratio


@partial(jax.jit, static_argnames=("ref", "base"))
def grid_error(ref, design, aux, offset, base, m, s):
    """`_grid_error` from scratch (builds the per-update data); the kernel returns the
    same quantity at its solution without the rebuild."""
    pre, _ = _prepare(ref, design, aux, offset, base)
    return _grid_error(ref, design, aux, pre, m, s)


def _within(err, s, tol):
    """Is a channel error within `tol` where it matters: the value (the log BF) and the
    score / s-gradient channels as the shifts they cause in the fixed point (`dm ~ err_m
    v`, `ds ~ err_s s^2 / 2`, from the curvature `~1/v` of the ELBO in m and `~2/s^2` in
    s)? The second-derivative channels only steer Newton."""
    return (
        (jnp.max(err[0]) <= tol)
        & (jnp.max(err[1] * s * s) <= tol)
        & (jnp.max(0.5 * err[2] * s * s) <= tol)
    )


# ----------------------------------------------------------------------------------------
# the kernel: Newton in (m, s)
# ----------------------------------------------------------------------------------------


def _newton_step(T, ytil, inv_pv, m, s):
    """One Newton step on the surrogate ELBO `F(m, s) = m ytil - T(m, s) - KL(m, s)`,
    `KL = [lambda0 (m^2 + s^2) - 1 - log(lambda0 s^2)] / 2`:

        grad F = [ytil - T_m - lambda0 m,  -T_s - lambda0 s + 1/s]
        hess F = [[-T_mm - lambda0, -T_ms], [-T_ms, -T_ss - lambda0 - 1/s^2]]

    For a concave log-likelihood `F` is strongly concave in `(m, s)` (Challis & Barber
    2013), so the Hessian is negative definite and the step ascends; the surrogate
    inherits this up to its aliasing error, so the Hessian is shifted to keep its largest
    eigenvalue below `-eps` where that fails. The s-step is scaled so `s` keeps at least a
    quarter of its value (the line search then backtracks from there)."""
    g1 = ytil - T[1] - inv_pv * m
    g2 = -T[2] - inv_pv * s + 1.0 / s
    h11 = -T[3] - inv_pv
    h12 = -T[4]
    h22 = -T[5] - inv_pv - 1.0 / (s * s)
    half = 0.5 * (h11 + h22)
    disc = jnp.sqrt(jnp.square(0.5 * (h11 - h22)) + h12 * h12)
    eps = 1e-10 * (jnp.abs(h11) + jnp.abs(h22))
    shift = jnp.maximum(half + disc + eps, 0.0)
    h11, h22 = h11 - shift, h22 - shift
    det = h11 * h22 - h12 * h12
    dm = -(h22 * g1 - h12 * g2) / det
    ds = -(-h12 * g1 + h11 * g2) / det
    scale = jnp.where(ds < -0.75 * s, 0.75 * s / jnp.maximum(-ds, 1e-300), 1.0)
    return dm * scale, ds * scale


def _newton_solve(ref, design, aux, pre, ytil, base, prior_variance, m0, s0, n_iter, tol):
    """The per-column Newton ascent of `glm_spectral_ser` from `(m0, s0)` at one prior
    variance, on prepared data `pre`. Returns `(m, v, elbo_rel, kl, s)` (`s = sqrt(v)`,
    for the aliasing estimate)."""
    inv_pv = 1.0 / prior_variance
    p = ytil.shape[0]
    # The ELBO is a difference of row sums, so it carries roundoff ~ eps * sum_i s_i. Near
    # the optimum a Newton step gains less than that; the line search must not read noise
    # as a decrease (each rejected trial is a full evaluation, a pass over X when dense).
    # The 2-cycle it guards against loses O(1) nats per step, far above this floor.
    fa = _fourier_aux(aux)
    noise = 1e-12 * (1.0 + jnp.sum(_scale_abs(base, fa.y, fa.phi.shape[0])))
    if pre.expo is not None:
        noise = noise + 1e-12 * pre.expo.total

    def terms(m, s):
        return _spectral_terms(ref, design, aux, pre, m, s)

    T_null = terms(jnp.zeros(p), jnp.zeros(p))
    T00 = T_null[0]  # the null (b = 0), per column
    # Never start wider than the Laplace posterior at the null curvature: a cold start at
    # s = sqrt(prior variance) can sit where the Gaussian factor damps every frequency, the
    # surrogate is nearly flat and Newton crawls (the profiled search's large trials on an
    # effect switched off, `init` with v = 0, ran to n_iter on cloglog rows).
    s0 = jnp.minimum(s0, 1.0 / jnp.sqrt(inv_pv + jnp.maximum(T_null[3], 0.0)))

    def elbo(m, s, val):
        kl = 0.5 * (inv_pv * (m * m + s * s) - 1.0 - jnp.log(inv_pv * s * s))
        return m * ytil - (val - T00) - kl

    def body(state):
        # Newton proposal, then a per-column backtracking line search in (m, s) on the
        # surrogate ELBO. Without it the Newton map 2-cycles on (near-)separated columns
        # at large prior variance. Candidates get every channel, so the accepted one's
        # derivatives feed the next proposal (one evaluation per accepted step).
        m, s, f, T, _, it = state
        dm, ds = _newton_step(T, ytil, inv_pv, m, s)

        def shrink(ls):
            a, done, mb, sb, fb, Tb, k = ls
            mc, sc = m + a * dm, s + a * ds
            Tc = terms(mc, sc)
            fc = elbo(mc, sc, Tc[0])
            take = (~done) & (sc > 0.0) & jnp.isfinite(fc) & (fc >= f - noise * (1.0 + jnp.abs(f)))
            return (
                jnp.where(take | done, a, 0.5 * a),
                done | take,
                jnp.where(take, mc, mb),
                jnp.where(take, sc, sb),
                jnp.where(take, fc, fb),
                jnp.where(take[None, :], Tc, Tb),
                k + 1,
            )

        one = jnp.ones_like(m)
        _, _, m_new, s_new, f_new, T_new, _ = jax.lax.while_loop(
            lambda ls: (ls[6] < 30) & ~jnp.all(ls[1]),
            shrink,
            (one, jnp.zeros_like(m, dtype=bool), m, s, f, T, 0),
        )
        resid = jnp.maximum(jnp.max(jnp.abs(m_new - m)), jnp.max(jnp.abs(s_new - s) / s))
        return m_new, s_new, f_new, T_new, resid, it + 1

    T0 = terms(m0, s0)
    m, s, _, T, _, _ = jax.lax.while_loop(
        lambda st: (st[5] < n_iter) & (st[4] > tol),
        body,
        (m0, s0, elbo(m0, s0, T0[0]), T0, jnp.inf, 0),
    )
    ok = jnp.isfinite(m) & jnp.isfinite(s) & (s > 0)
    m = jnp.where(ok, m, 0.0)
    s = jnp.where(ok, s, jnp.sqrt(prior_variance))
    v = s * s
    kl = 0.5 * (jnp.log(prior_variance / v) + (v + m**2) / prior_variance - 1.0)
    elbo_rel = jnp.where(ok, m * ytil - (T[0] - T00) - kl, 0.0)
    return m, v, elbo_rel, kl, s


def _start(init, prior_variance, p):
    """The solve's starting point: `init = (m, v)` where `v > 0` and finite (a warm
    start), else `(0, prior_variance)` (the vi_gh convention)."""
    if init is None:
        return jnp.zeros(p), jnp.full(p, jnp.sqrt(prior_variance))
    m0 = jnp.broadcast_to(jnp.asarray(init[0], dtype=jnp.float64), (p,))
    v0 = jnp.broadcast_to(jnp.asarray(init[1], dtype=jnp.float64), (p,))
    warm = jnp.isfinite(m0) & jnp.isfinite(v0) & (v0 > 0)
    return jnp.where(warm, m0, 0.0), jnp.sqrt(jnp.where(warm, v0, prior_variance))


@partial(jax.jit, static_argnames=("base", "ref", "n_iter"))
def glm_spectral_ser(design, aux, offset, prior_variance, base=Bernoulli(), ref=Reference(),
                     n_iter=100, tol=1e-8, init=None):
    """Gaussian-VI SER (CAVI in Q2) by Newton in `(m, s)` on the spectral surrogate:
    collapsed on a `TwoLevelDesign`, `LevelDesign` or `ChebDesign`, per entry on a
    `DenseDesign`, under the reference `ref`.

    `init = (m, v)` warm-starts the solve (default `(0, prior_variance)`, the vi_gh
    convention; columns with `v <= 0` start there too). Each Newton proposal is accepted
    only if it raises the column's surrogate ELBO, halving the step until it does, so
    the solve is monotone. Returns `(m, v, elbo_rel, coefficient_kl, err)`: `v = s^2`;
    `elbo_rel` against the `b = 0` null at `offset` (the `build_ser_state` contract);
    `err` the grid's aliasing estimate at the solution (`grid_error`, (6, p)) for the
    engine's ladder."""
    offset = jnp.asarray(offset)
    pre, ytil = _prepare(ref, design, aux, offset, base)
    m0, s0 = _start(init, prior_variance, ytil.shape[0])
    m, v, elbo_rel, kl, s = _newton_solve(ref, design, aux, pre, ytil, base, prior_variance,
                                          m0, s0, n_iter, tol)
    return m, v, elbo_rel, kl, _grid_error(ref, design, aux, pre, m, s)


def ser_profile_value(elbo_rel, prior_variance, scale=None):
    """The SER's ELBO against `b = 0` at its optimal q, `F(sigma^2) = log sum_j pi_j
    exp(elbo_rel_j(sigma^2))` (uniform pi), minus the half-normal penalty `sigma^2 /
    scale^2` when `scale` is set (the objective whose E[b^2] fixed point is
    `linear.estimate_prior_variance`'s MAP). `F(0) = 0`."""
    p = elbo_rel.shape[-1]
    F = jax.nn.logsumexp(elbo_rel, axis=-1) - jnp.log(float(p))
    return F if scale is None else F - prior_variance / scale**2


@partial(jax.jit, static_argnames=("base", "ref", "n_coarse", "n_refine", "n_iter", "n_golden"))
def glm_spectral_ser_profiled(design, aux, offset, current, init, lo, hi, scale=None,
                              base=Bernoulli(), ref=Reference(), n_coarse=9, n_refine=8,
                              xtol=1e-2, n_iter=100, tol=1e-8, n_golden=16):
    """`glm_spectral_ser` with the prior variance chosen in the same update:
    `sigma^2* = argmax F(sigma^2)` over `{0} U [lo, hi]` (`ser_profile_value`), each
    trial solving every feature's q at that sigma^2. This is the ELBO profiled over q
    at fixed sigma^2, so the update never lowers the ELBO, and sigma^2 reaches its
    conditional optimum at once where the E[b^2] step (`linear.estimate_prior_variance`)
    only moves part of the way, crawling like 1/k toward a small or zero optimum.

    Search, in x = log sigma^2 on the data prepared ONCE:
      1. three trials at `current / 8, current, 8 current`, solved batched (`vmap`
         over sigma^2 leaves the sigma^2-free preparation unbatched); when they do not
         bracket the maximum (a big move, or an effect switching on or off), a log
         grid of `n_coarse` points on `[lo, hi]` plus `current` locates it;
      2. up to `n_refine` Illinois steps on the envelope derivative `g(x) = sigma^2
         dF/dsigma^2 = (S - sigma^2) / (2 sigma^2)` (minus `sigma^2 / scale^2` under the
         half-normal), `S = sum_j alpha_j (m_j^2 + v_j)` at the solved q (no derivative
         of q needed: q is optimal), until the bracket is `xtol` wide. `g = 0` is the
         E[b^2] fixed point (`xtol = 1e-2`: sigma^2 to 1%, finer than the sweep-to-sweep
         motion of everything else); root-finding alone cannot start from the boundary, where
         `sigma^2 = 0` is always one, so the grid picks the bracket.
    The bracket trials warm-start at `init` where its variance is positive, each
    refinement step at the best solve so far. The best F seen
    wins (the current value is a trial), so the result is never worse than the plain
    solve at `current`.

    The boundary `F(0) = 0` is the effect switched off: when no trial beats it, the
    result is `sigma^2 = 0` with `m = v = elbo_rel = kl = 0`. Returns `(m, v, elbo_rel,
    kl, err, sigma^2)`, `err` as in `glm_spectral_ser` (zero at the boundary)."""
    offset = jnp.asarray(offset)
    pre, ytil = _prepare(ref, design, aux, offset, base)
    p = ytil.shape[0]

    def solve(x, start=init):
        pv = jnp.exp(x)
        m0, s0 = _start(start, pv, p)
        m, v, er, kl, _ = _newton_solve(ref, design, aux, pre, ytil, base, pv, m0, s0,
                                        n_iter, tol)
        F = ser_profile_value(er, pv, scale)
        alpha = jax.nn.softmax(er)
        g = 0.5 * (jnp.sum(alpha * (m * m + v)) - pv) / pv
        if scale is not None:
            g = g - pv / scale**2
        return (m, v, er, kl), F, g

    xlo, xhi = jnp.log(lo), jnp.log(hi)
    xc = jnp.clip(jnp.log(jnp.maximum(current, lo)), xlo, xhi)

    def scan(xs):
        """Solve the trial points `xs` (batched); the best, the bracket around it where
        g changes sign (g > 0 left of the maximum, < 0 right of it; at an edge of the
        range there may be none), and the best one's neighbours with the interior flag
        (the F bracket, for the golden fallback)."""
        sols, F, g = jax.vmap(solve)(xs)
        k = jnp.argmax(F)
        best = (F[k], xs[k]) + tuple(t[k] for t in sols)
        left = g[k] < 0.0
        i = jnp.where(left, jnp.maximum(k - 1, 0), k)
        j = jnp.where(left, k, jnp.minimum(k + 1, xs.shape[0] - 1))
        km, kp = jnp.maximum(k - 1, 0), jnp.minimum(k + 1, xs.shape[0] - 1)
        triple = (xs[km], xs[k], xs[kp], (k > 0) & (k < xs.shape[0] - 1))
        return best, (xs[i], xs[j], g[i], g[j]), triple

    # the local bracket first (most updates move sigma^2 little: three trials); the
    # full grid only when that does not bracket the maximum or loses to the boundary
    step = jnp.log(8.0)
    best, br, tri = scan(jnp.clip(xc + step * jnp.array([-1.0, 0.0, 1.0]), xlo, xhi))
    local_ok = (br[2] > 0.0) & (br[3] < 0.0) & (best[0] > 0.0)
    best, (xa, xb, ga, gb), tri = jax.lax.cond(
        local_ok, lambda: (best, br, tri),
        lambda: scan(jnp.sort(jnp.concatenate([jnp.linspace(xlo, xhi, n_coarse),
                                               jnp.reshape(xc, (1,))]))))
    bracketed = (ga > 0.0) & (gb < 0.0)

    def cond(st):
        it, xa, xb, *_ = st
        return bracketed & (it < n_refine) & (xb - xa > xtol)

    def body(st):
        it, xa, xb, ga, gb, side, best = st
        x = (xa * gb - xb * ga) / (gb - ga)  # regula falsi on g
        x = jnp.clip(x, xa + 0.05 * (xb - xa), xb - 0.05 * (xb - xa))
        sol, Fx, gx = solve(x, (best[2], best[3]))  # warm from the best solve so far
        cand = (Fx, x) + sol
        best = jax.tree_util.tree_map(lambda c, o: jnp.where(Fx > best[0], c, o), cand, best)
        pos = gx > 0.0
        # Illinois: halve the stale end's g when the same end is kept twice
        ga_new = jnp.where(pos, gx, jnp.where(side == -1, 0.5 * ga, ga))
        gb_new = jnp.where(pos, jnp.where(side == 1, 0.5 * gb, gb), gx)
        return (it + 1, jnp.where(pos, x, xa), jnp.where(pos, xb, x), ga_new, gb_new,
                jnp.where(pos, 1, -1), best)

    *_, best = jax.lax.while_loop(cond, body, (0, xa, xb, ga, gb, 0, best))

    # F need not be unimodal (a negligible bump near 0, a dip, then the peak): when g
    # does not bracket the best trial, golden section on F over its neighbours, which
    # bracket a maximum (the middle one has the larger F)
    def gcond(st):
        it, a, c, b, _ = st
        return (~bracketed) & tri[3] & (it < n_golden) & (b - a > xtol)

    def gbody(st):
        it, a, c, b, best = st
        right = b - c > c - a
        x = jnp.where(right, c + 0.381966 * (b - c), c - 0.381966 * (c - a))
        sol, Fx, _ = solve(x, (best[2], best[3]))
        up = Fx > best[0]  # best's x is c throughout: F(c) is the best F seen
        cand = (Fx, x) + sol
        best = jax.tree_util.tree_map(lambda n_, o: jnp.where(up, n_, o), cand, best)
        a_new = jnp.where(up, jnp.where(right, c, a), jnp.where(right, a, x))
        b_new = jnp.where(up, jnp.where(right, b, c), jnp.where(right, x, b))
        return it + 1, a_new, jnp.where(up, x, c), b_new, best

    *_, best = jax.lax.while_loop(gcond, gbody, (0, tri[0], tri[1], tri[2], best))
    Fb, xb_, m, v, er, kl = best
    on = Fb > 0.0
    err = _grid_error(ref, design, aux, pre, m, jnp.sqrt(v))
    z = jnp.zeros(p)
    return (jnp.where(on, m, z), jnp.where(on, v, z), jnp.where(on, er, z),
            jnp.where(on, kl, z), jnp.where(on, err, 0.0), jnp.where(on, jnp.exp(xb_), 0.0))


def prior_variance_grid(lo=1e-6, hi=1e2, per_doubling=4):
    """The fixed log grid of `glm_spectral_ser_grid`: `per_doubling` points per factor 2
    from `hi` down to at most `lo` (ascending, `hi` always on it). At 4 per doubling, the
    spacing h = log(2) / 4 in log sigma^2 costs at most ~h^2 / 16 = 2e-3 nats per effect
    against the continuous optimum (the profiled F has curvature <= 1/2 in log sigma^2)."""
    k = int(np.ceil(per_doubling * np.log2(hi / lo)))
    return jnp.asarray(hi * 2.0 ** (-np.arange(k, -1, -1) / per_doubling))


@partial(jax.jit, static_argnames=("base", "ref", "width", "stride", "n_iter"))
def glm_spectral_ser_grid(design, aux, offset, current, init, grid, scale=None,
                          base=Bernoulli(), ref=Reference(), width=2, stride=8,
                          n_iter=100, tol=1e-8):
    """`glm_spectral_ser` with the prior variance chosen on a FIXED grid (ascending,
    `prior_variance_grid`): `sigma^2* = argmax F` over `{0} U grid`, F as in
    `glm_spectral_ser_profiled` (each trial re-solves every feature's q).

    Search, on the data prepared ONCE, each window solved batched (`vmap`):
      1. the window `c - width .. c + width` around the grid point `c` nearest
         `current` (an effect that is off, `current = 0`, starts from the best point of
         a coarse scan, every `stride`-th grid point, and stays off without a window
         when no coarse point beats `F(0) = 0`);
      2. while the best point sits on the window's edge (not the grid's), the window
         re-centres there and is solved again.
    The returned grid point is the next update's centre. `current` is on the grid after
    the first update, so it is always a trial and the update never lowers the ELBO; the
    fixed point is a grid point, so a converged fit stops moving exactly.

    `F(0) = 0` is the effect switched off: when no trial beats it, the result is
    `sigma^2 = 0` with `m = v = elbo_rel = kl = 0`. Returns `(m, v, elbo_rel, kl, err,
    sigma^2)`, `err` as in `glm_spectral_ser` (zero at the boundary)."""
    offset = jnp.asarray(offset)
    pre, ytil = _prepare(ref, design, aux, offset, base)
    p = ytil.shape[0]
    K = grid.shape[0]
    xg = jnp.log(grid)

    def solve(x):
        pv = jnp.exp(x)
        m0, s0 = _start(init, pv, p)
        m, v, er, kl, _ = _newton_solve(ref, design, aux, pre, ytil, base, pv, m0, s0,
                                        n_iter, tol)
        return (m, v, er, kl), ser_profile_value(er, pv, scale)

    def scan(idx):
        sols, F = jax.vmap(solve)(xg[idx])
        k = jnp.argmax(F)
        return F[k], idx[k], tuple(t[k] for t in sols)

    coarse = jnp.asarray(np.unique(np.r_[np.arange(0, K, stride), K - 1]))
    near = jnp.argmin(jnp.abs(xg - jnp.log(jnp.maximum(current, 1e-300))))
    zero = (jnp.zeros(p), jnp.zeros(p), jnp.zeros(p), jnp.zeros(p))
    # an off effect: the coarse scan; it stays off (no window) when nothing beats F(0) = 0
    Fc, c0, solc = jax.lax.cond(current > 0.0, lambda: (jnp.inf, near, zero),
                                lambda: scan(coarse))

    offs = jnp.arange(-width, width + 1)
    cap = K // (2 * width) + 2  # a slide moves `width` points: the grid's length bounds it

    def window(c):
        idx = jnp.clip(c + offs, 0, K - 1)
        F, k, sol = scan(idx)
        edge = ((k == idx[0]) & (k > 0)) | ((k == idx[-1]) & (k < K - 1))
        return F, k, sol, edge

    def cond(st):
        it, _, _, _, edge = st
        return edge & (it < cap)

    def body(st):
        it, _, k, _, _ = st
        F, k, sol, edge = window(k)
        return it + 1, F, k, sol, edge

    F, k, sol, edge = jax.lax.cond(Fc > 0.0, lambda: window(c0),
                                   lambda: (Fc, c0, solc, jnp.asarray(False)))
    _, F, k, (m, v, er, kl), _ = jax.lax.while_loop(cond, body, (1, F, k, sol, edge))
    on = F > 0.0
    err = _grid_error(ref, design, aux, pre, m, jnp.sqrt(v))
    z = jnp.zeros(p)
    return (jnp.where(on, m, z), jnp.where(on, v, z), jnp.where(on, er, z),
            jnp.where(on, kl, z), jnp.where(on, err, 0.0), jnp.where(on, grid[k], 0.0))


# ----------------------------------------------------------------------------------------
# K-level collapse: the per-effect CF factor
# ----------------------------------------------------------------------------------------


@jax.jit
def level_factor(design, alpha, mu, var, tau):
    """One effect's CF factor `phi_l,i(t) = sum_c alpha_c exp(i t x_ic mu_c - t^2 x_ic^2
    var_c / 2)` on a `LevelDesign`, exactly, by the baseline + support split of
    `cf_offset._binary_terms` per level: with `g_kc` the phase at level `u_kc`,

        phi_l,i = sum_c alpha_c g_0c + sum_{k >= 1} sum_c B_k,ic alpha_c (g_kc - g_0c),

    one `B_k @ D_k` (Sp)MM per nonzero level and no per-entry transcendental. Returns
    (n, ntau) complex."""
    t = tau[None, :]
    lev = design.levels[..., None]  # (K, p, 1)
    g = jnp.exp(1j * t * lev * mu[None, :, None] - 0.5 * t**2 * lev**2 * var[None, :, None])
    a = alpha[None, :, None]
    base = jnp.sum(a[0] * g[0], axis=0)  # (ntau,)
    D = a * (g[1:] - g[0][None])  # (K - 1, p, ntau)
    n = design.idx.shape[0] if design.parts is None else design.parts[0].shape[0]
    phi = jnp.zeros((n, tau.shape[0]), jnp.complex128) + base[None, :]
    for k in range(1, design.K):
        phi = phi + _binary_matmul(_level_members(design, k), jnp.zeros_like(base), D[k - 1])
    return phi


def _level_factor_fn(design):
    """The `factor` builder of `offset_cf` / `offset_cf_sparse` on a `LevelDesign`."""
    return lambda x, alpha, mu, var, tau: level_factor(design, alpha, mu, var, tau)


# ----------------------------------------------------------------------------------------
# Chebyshev-in-x collapse: error estimates
# ----------------------------------------------------------------------------------------


_RESOLVED = 1e-3  # trailing / leading coefficient ratio below which a series counts as
#                   converging (its tail then bounds the error); above it, the worst case


def _sampled(N, t, mean, var, mid, half):
    """Can N Chebyshev nodes resolve `exp(i t x mean - t^2 x^2 var / 2)` on `mid +- half`?
    Its content on the reference interval is the phase `t |mean| half` plus the Gaussian's
    width `~ 2 t sqrt(var) (|mid| + half)`; below that many nodes the interpolant aliases,
    and its coefficients can look converged anyway (they are fitted to the samples)."""
    omega = t * (jnp.abs(mean) * half + 2.0 * jnp.sqrt(var) * (jnp.abs(mid) + half))
    return N >= 1.1 * omega + 4.0


def _tail_bound(c, sampled, axis=0):
    """Error bound of a Chebyshev interpolant from its coefficients `c` (N along `axis`),
    for a function bounded by 1 on the range: the last three coefficients when the series
    is resolved (`sampled`, and the trailing coefficients small next to the largest: the
    decaying regime), else `1 + sum |c|` (`|f| <= 1`, `|interpolant| <= sum |c|`)."""
    a = jnp.abs(c)
    tail = jnp.sum(jnp.take(a, jnp.arange(-3, 0), axis=axis), axis=axis)
    resolved = sampled & (tail <= _RESOLVED * jnp.max(a, axis=axis))
    return jnp.where(resolved, tail, 1.0 + jnp.sum(a, axis=axis))


@jax.jit
def cheb_error(design, aux, wabs, m, s):
    """Estimated error of the Chebyshev collapse at `(m, s)`, per column, six channels
    (6, p): for each channel's factor `x^q h` (q = 0..4) the interpolant's `_tail_bound`
    at each frequency under the channel's weight, weighted by `wabs_k = sum_i (|W_ik| +
    |Z_ik|)` and summed over the grid. The reference phase `e^{i t x m}` has the same
    content as `h` without the Gaussian factor, so `h`'s tails cover it. Cost O(N p
    ntau), no n. The weights enter by magnitude (a complex kernel's included)."""
    cv, c1, c2 = (jnp.abs(w) for w in _weights(aux.tau, aux.wq, aux.psi))
    C = _cheb_matrix(design.theta)
    N = design.theta.shape[0]
    mid, half = _mid_half(design)
    u = mid[None, :] + half[None, :] * jnp.cos(design.theta)[:, None]  # (N, p)
    v = s * s

    def step(err, k):
        t = aux.tau[k]
        h = jnp.exp(1j * t * u * m[None, :] - 0.5 * t**2 * u**2 * v[None, :])
        umax = jnp.max(jnp.abs(u), axis=0)
        ok = _sampled(N, t, m, v, mid, half)
        tails = jnp.stack(  # the bound is for |f| <= 1: scale x^q h by umax^q
            [umax**q * _tail_bound(C @ (h * (u / umax) ** q), ok) for q in range(5)]
        )  # (5, p)
        ch = jnp.stack([
            cv[k] * tails[0],
            c1[k] * tails[1],
            c2[k] * s * tails[2],
            c2[k] * tails[2],
            c2[k] * t * s * tails[3],
            c2[k] * (tails[2] + t * t * s * s * tails[4]),
        ])
        return err + wabs[k] * ch, None

    err, _ = jax.lax.scan(step, jnp.zeros((6, m.shape[0])), jnp.arange(aux.tau.shape[0]))
    return err / jnp.pi


def _factor_coeffs(design, alpha, mu, var, tau):
    """`A_r` (N, p, ntau): the Chebyshev coefficients in x of each feature's phase `g_c(x,
    t) = exp(i t x mu_c - t^2 x^2 var_c / 2)` on its column range (unweighted)."""
    mid, half = _mid_half(design)
    u = mid[None, :] + half[None, :] * jnp.cos(design.theta)[:, None]  # (N, p)
    t = tau[None, None, :]
    g = jnp.exp(1j * t * (u * mu[None, :])[..., None]
                - 0.5 * t**2 * (u**2 * var[None, :])[..., None])
    return jnp.einsum("rq,qck->rck", _cheb_matrix(design.theta), g)


@jax.jit
def cheb_factor_tail(design, alpha, mu, var, tau):
    """Per-frequency bound on any row's interpolation error in the effect's CF factor
    (|T_r| <= 1): `sum_c alpha_c` x each feature's `_tail_bound`. (ntau,)"""
    a = _factor_coeffs(design, alpha, mu, var, tau)
    mid, half = _mid_half(design)
    ok = _sampled(design.theta.shape[0], tau[None, :], mu[:, None], var[:, None],
                  mid[:, None], half[:, None])
    return alpha @ _tail_bound(a, ok)


@jax.jit
def cheb_factor(design, alpha, mu, var, tau):
    """One effect's offset CF factor `phi_l,i(t) = sum_c alpha_c g_c(x_ic, t)` (n, ntau)
    by the Chebyshev collapse over the features: `sum_r T_r(Xhat) A_r`, N GEMMs over row
    blocks (inner dimension p), the `T_r` by their recurrence."""
    d = design.dense
    n = d.Xb.shape[1]
    ntau = tau.shape[0]
    a = _factor_coeffs(design, alpha, mu, var, tau) * alpha[None, :, None]
    A = jnp.concatenate([jnp.real(a), jnp.imag(a)], axis=2)  # (N, p, 2 ntau)
    mid, half = _mid_half(d)

    def rowblock(x):
        xh = (x - mid[None, :]) / half[None, :]
        T0, T1 = jnp.ones_like(xh), xh
        acc = T0 @ A[0] + T1 @ A[1]

        def step(c, Ar):
            a0, a1, acc = c
            nxt = 2.0 * xh * a1 - a0
            return (a1, nxt, acc + nxt @ Ar), None

        (_, _, acc), _ = jax.lax.scan(step, (T0, T1, acc), A[2:])
        return acc

    out = jax.lax.map(rowblock, d.Xr).reshape(-1, 2 * ntau)[:n]
    return out[:, :ntau] + 1j * out[:, ntau:]


def _cheb_within(err, s, tol):
    return bool(_within(err, s, tol))


# ----------------------------------------------------------------------------------------
# the null
# ----------------------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("base", "ref", "rate"))
def row_terms(ref, aux, eta, v, base=Bernoulli(), rate=True):
    """Per-row `(E ll, E grad, E curvature)` (each (n,)) at linear predictor
    `eta_i + u_i + o_i`, with `u_i ~ N(0, v_i)` a Gaussian factor's own spread and `o_i`
    the zero-mean offset whose CF is `aux.phi` (any law: point, Gaussian, the effects'
    mixture). One Fourier identity for every Gaussian factor outside the single effects
    (intercept, covariates, covariate blocks): the factor's spread multiplies the CF by
    `exp(-t^2 v_i / 2)`, and the eta-derivatives multiply the integrand by `i t`.

    Against the reference's closed form at rest, as in `spectral_null_loglik`: the point
    mass at eta under the rows' cumulant (null and plug-in references; the value's
    t = 0 limit is `-V/2`, the derivatives' is 0) or `N(eta, V)` under the probit mixture
    (gaussian reference; no limit term). A rate term `- w e^eta` adds its closed form
    `exp(eta + v/2 + log_exposure)` to all three (unless `rate` is False)."""
    _check_cumulant(ref, base)
    eta = jnp.asarray(eta)
    n = aux.phi.shape[0]
    y, comps = _components(base, aux.y, n)
    t2 = aux.tau[None, :] ** 2
    Vt = aux.V + v
    Phi = aux.phi * jnp.exp(-0.5 * v[:, None] * t2)
    cv, c1, c2 = _weights(aux.tau, aux.wq, aux.psi)
    ll, grad, curv = y * eta, y, jnp.zeros_like(eta)
    if _is_spectrum(base):  # y eta - g(eta): g at rest plus the row's own Fourier residual
        mult, s_tot, _ = base.spectral_rows(aux.y, aux.tau)
        g0, g1, g2 = base.spectral_derivs(aux.y, eta)
        R = (Phi - 1.0) * jnp.exp(1j * aux.tau[None, :] * eta[:, None]) * mult
        ll = ll - (g0 - (_re_dot(R, cv) + aux.wq[0] * (-0.5 * Vt) * s_tot) / jnp.pi)
        grad = grad - (g1 - (-_im_dot(R, c1)) / jnp.pi)
        curv = curv + (g2 - (-_re_dot(R, c2)) / jnp.pi)
        comps = ()
    for s, c in comps:  # the row is y eta - sum_r s_r A(eta + c_r)
        z = eta if c is None else eta + c
        phase = jnp.exp(1j * aux.tau[None, :] * z[:, None])
        if not ref.gaussian:
            A0, A1, A2 = _cumulant_derivs(ref.cumulant, z)
            R = (Phi - 1.0) * phase
            lim0 = -0.5 * Vt
        else:
            zero = jnp.zeros_like(z)
            G = _gauss_channels(ref.order, z, Vt, 1.0 + zero, zero, zero, 1.0 + zero)
            A0, A1, A2 = G[0], G[1], G[3]
            R = (Phi - jnp.exp(-0.5 * Vt[:, None] * t2)) * phase
            lim0 = 0.0
        ll = ll - s * (A0 - (_re_dot(R, cv) + aux.wq[0] * lim0) / jnp.pi)
        grad = grad - s * (A1 - (-_im_dot(R, c1)) / jnp.pi)
        curv = curv + s * (A2 - (-_re_dot(R, c2)) / jnp.pi)
    if rate and aux.log_exposure is not None:
        ex = jnp.exp(eta + 0.5 * v + aux.log_exposure)
        ll, grad, curv = ll - ex, grad - ex, curv + ex
    return ll, grad, curv


def row_terms_error(ref, aux, eta, v, base=Bernoulli()):
    """Estimated aliasing of `row_terms` on this rung (3, n), from the two rungs below:
    `d1 min(1, d1 / d2)`, as `_grid_error` estimates the effect kernel's."""
    def coarse(a):
        return a._replace(phi=a.phi[:, ::2], tau=a.tau[::2], wq=2.0 * a.wq[::2],
                          psi=a.psi[::2])

    a1 = coarse(aux)
    a2 = coarse(a1)
    # the rate term has no grid (and would only add its roundoff to the differences)
    T0 = jnp.stack(row_terms(ref, aux, eta, v, base, rate=False))
    T1 = jnp.stack(row_terms(ref, a1, eta, v, base, rate=False))
    T2 = jnp.stack(row_terms(ref, a2, eta, v, base, rate=False))
    d1, d2 = jnp.abs(T0 - T1), jnp.abs(T1 - T2)
    ratio = jnp.where(d2 > 0.0, jnp.minimum(d1 / jnp.where(d2 > 0.0, d2, 1.0), 1.0), 1.0)
    return d1 * ratio


def spectral_null_loglik(aux, offset, base=Bernoulli(), ref=Reference()):
    """`sum_i [y_i eta_i - s_i E A(eta_i + o'_i)]` at b = 0 (the null the kernel's log BF
    is measured against), by the Fourier identity against a closed-form reference at
    rest: the point mass at the mean under the rows' cumulant (null and plug-in
    references; the limit at t = 0 is `-V/2`), or `N(eta, V)` under the probit mixture
    (gaussian reference; the residual is O(t^3) at 0). A rate term adds `- sum_i
    exp(eta_i + log_exposure_i)`."""
    _check_cumulant(ref, base)
    offset = jnp.asarray(offset)
    y, _ = _components(base, aux.y, offset.shape[0])
    total = jnp.sum(y * offset)  # the linear term, over every row
    rate = None if aux.log_exposure is None else jnp.sum(jnp.exp(offset + aux.log_exposure))
    if aux.rows is not None:  # a `RowSplit`: the cumulant terms over their rows only
        offset = offset[aux.rows]
        aux = _fourier_aux(aux)
    _, comps = _components(base, aux.y, offset.shape[0])
    cv, _, _ = _weights(aux.tau, aux.wq, aux.psi)
    if _is_spectrum(base):
        mult, s_tot, _ = base.spectral_rows(aux.y, aux.tau)
        resid = (aux.phi - 1.0) * jnp.exp(1j * aux.tau[None, :] * offset[:, None]) * mult
        corr = (_re_dot(resid, cv) + aux.wq[0] * (-0.5 * aux.V) * s_tot) / jnp.pi
        total = total - jnp.sum(base.spectral_derivs(aux.y, offset)[0] - corr)
    for s, c in comps:
        z = offset if c is None else offset + c
        phase = jnp.exp(1j * aux.tau[None, :] * z[:, None])
        if not ref.gaussian:
            resid = (aux.phi - 1.0) * phase
            corr = (_re_dot(resid, cv) + aux.wq[0] * (-0.5 * aux.V)) / jnp.pi  # A - E A
            ref_val = _cumulant_derivs(ref.cumulant, z)[0]
        else:
            gamma = jnp.exp(-0.5 * aux.V[:, None] * aux.tau[None, :] ** 2)
            resid = (aux.phi - gamma) * phase
            corr = _re_dot(resid, cv) / jnp.pi
            ref_val = _gauss_channels(
                ref.order, z, aux.V, jnp.zeros_like(z), jnp.zeros_like(z),
                jnp.zeros_like(z), jnp.ones_like(z),
            )[0]
        total = total - jnp.sum(s * (ref_val - corr))
    if rate is not None:
        total = total - rate
    return total


# ----------------------------------------------------------------------------------------
# the smoother
# ----------------------------------------------------------------------------------------


CHEB_LADDER = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)



def cheb_ladder(n, min_gain):
    """The ladder rungs worth trying on an n-row design: N <= n / min_gain (every rung
    when `min_gain` is 0). See `CharFnSpectral.cheb_min_gain`."""
    return tuple(N for N in CHEB_LADDER if N * min_gain <= n)


class _ReachMark:
    """Monotone high-water mark of the effect-shift part of the reach, `max |xt m|` (+ its
    spread), across a fit: once one update needed a wide grid, later updates start there
    instead of discovering it again by a refit."""

    __slots__ = ("value",)

    def __init__(self, value: float = 0.0):
        self.value = float(value)


class _RowsMemo:
    """The per-effect factor memo for a `RowSplit`'s rows, kept apart from the full-row
    memo (the shared-intercept factor runs over every row with the same effect slots).
    Reset when the split's rows change."""

    __slots__ = ("cache", "rows")

    def __init__(self):
        self.rows = None
        self.cache = None


@dataclass(frozen=True)
class CharFnSpectral(CharFnOffset):
    """CAVI in Q2 by the spectral effect update (module docstring): Newton in (m, s) on
    the fixed-grid Fourier surrogate, collapsed on a two-level design (0/1, possibly
    centered), on the levels of a few-valued design (`LevelDesign`: a 0/1/2 dosage, a
    code; dense or BCOO, exact) or by a Chebyshev-in-x collapse of a dense continuous
    design, per entry otherwise.

    `reference` picks the Fourier residual's reference law: "null" (the sum is the
    evidence itself), "plugin" (point mass at the plug-in shift, logistic cumulant) or
    "gaussian" (moment-matched Gaussian under the order-`mixture_order` probit mixture
    cumulant). All three share the kernel and the fixed point; a smaller residual lets the
    grid ladder stop at a coarser rung. `alias_tol` is the measured aliasing (nats, on the
    log BF and the fixed point) a rung must meet.

    The effect updates and the shared intercept both run through `glm_spectral_ser`
    (`glm._spectral_solve`), on the dyadic grid ladder. Rows of the logistic cumulant
    (Bernoulli / Binomial and the shifted-softplus families) or the cloglog one (`Cloglog`,
    `HazardRows`; null or plug-in reference); shared or null intercept.

    `offset_law` is the law of the other effects' offset the Fourier sum integrates, the
    three Q2 methods of the paper in one kernel, differing only in `phi`:
      "mixture"   the exact Gaussian-mixture law (CAVI in Q2): the CF product of the
                  per-effect factors;
      "gaussian"  its moment-matched Gaussian `N(0, V_i)`, `phi_i = exp(-t^2 V_i / 2)`
                  (the Gaussian-offset approximation, gIBSS-GO), no per-effect factors;
      "point"     the point mass at the offset mean, `phi_i = 1` (the plug-in, gIBSS-Q2):
                  no factors, no offset variance at all, the intercept's included, which
                  is what the plain-base Gaussian-VI kernel (`gibss_gaussian`) computes.
    Every Gaussian factor outside the effects (the shared intercept, fixed covariates,
    covariate blocks) is fit by `glm._spectral_factor` under the same law."""

    max_refits: int = 6
    offset_law: str = "mixture"  # "mixture" (exact CAVI in Q2) | "gaussian" | "point"
    reference: str = "null"  # "null" | "plugin" | "gaussian"
    mixture_order: int = 8  # probit-mixture order of the gaussian reference's cumulant
    alias_tol: float = 1e-8
    # X that does not collapse (continuous values; dense or BCOO): "chebyshev"
    # (interpolate h in x at N nodes per column, N from CHEB_LADDER by `cheb_tol`; past
    # the ladder, the exact kernel) | "exact" (per entry: O(n p ntau) per Newton step
    # dense, O(nnz ntau) sparse)
    dense_kernel: str = "chebyshev"
    cheb_tol: float = 1e-8
    # The collapse replaces a column's n rows by N Chebyshev nodes, so it pays only while
    # N is well below n; its error estimate alone costs O(N^2 p ntau), more than the exact
    # O(n p ntau) kernel once N nears n. Rungs past n / cheb_min_gain are skipped (the
    # exact kernel, which the collapse approximates, runs instead); 0 tries every rung.
    # (A two-group fit at n = 400 climbed to N = 256 on every update for its causal
    # column: 13 of its 14 s in error estimates.)
    cheb_min_gain: float = 4.0
    # Run the Fourier sums only over rows with a cumulant term (`RowSplit`), the linear
    # and rate terms over every row. Only cloglog-type rows have none (`Cloglog` y = 0,
    # `HazardRows` with s = 0); a logistic-cumulant fit never splits.
    split_rows: bool = True
    _mark: _ReachMark = field(
        default_factory=_ReachMark, compare=False, repr=False, hash=False
    )
    _rows_memo: _RowsMemo = field(
        default_factory=_RowsMemo, compare=False, repr=False, hash=False
    )
    _designs: dict = field(default_factory=dict, compare=False, repr=False, hash=False)

    def __post_init__(self):
        super().__post_init__()
        if self.offset_law not in ("mixture", "gaussian", "point"):
            raise ValueError(
                f"CharFnSpectral: offset_law must be 'mixture', 'gaussian' or 'point'; got "
                f"{self.offset_law!r}."
            )
        if not self.cheb_min_gain >= 0:
            raise ValueError(
                f"CharFnSpectral: cheb_min_gain must be >= 0; got {self.cheb_min_gain!r}.")
        if self.dense_kernel not in ("chebyshev", "exact"):
            raise ValueError(
                f"CharFnSpectral: dense_kernel must be 'chebyshev' or 'exact'; got "
                f"{self.dense_kernel!r}."
            )
        Reference(self.reference, self.mixture_order)  # validates

    def validate(self, base):
        # the kernel integrates any row of the form y eta - sum_r s_r A(eta + c_r)
        # - w e^eta (`ResponseModel.softplus_terms`, `exposure`), A the logistic
        # cumulant (Bernoulli, the two-group marginal, the proportional-odds row) or the
        # cloglog one (`mellin`: cloglog binary rows, censored hazards rows)
        if not base.softplus_rows:
            raise TypeError(
                "CharFnSpectral supports responses whose rows are shifted logistic or "
                "cloglog cumulants (`softplus_rows`: Bernoulli / Binomial / "
                "NegativeBinomial, TwoGroupMarginal, SoftplusRows, Cloglog, "
                f"HazardRows); got {type(base).__name__}."
            )
        self.ref_for(base)  # validates the reference against the rows' cumulant

    @property
    def ref(self) -> Reference:
        """The reference under the logistic cumulant; `ref_for(base)` for any rows."""
        return Reference(self.reference, self.mixture_order)

    def ref_for(self, base) -> Reference:
        """The reference for `base`'s rows: the configured kind under their cumulant."""
        if _is_spectrum(base):
            return Reference(self.reference, self.mixture_order, "spectrum",
                             Tmax=float(base.spectral_Tmax))
        return Reference(self.reference, self.mixture_order, cumulant_of(base))

    def log_exposure(self, base, y, X, effects, V0, offset_var=0.0, colmean=None):
        """`SpectralAux.log_exposure` (n,) for the rows' rate term, or None: `log w_i`
        (`ResponseModel.exposure`) plus the zero-mean offset's log-MGF under the law the
        CF uses (0 at the point law, `V_i / 2` at the Gaussian one, the effects' exact
        mixture MGF times `exp(offset_var / 2)` at the mixture law)."""
        lw = base.exposure(y)
        if lw is None:
            return None
        lw = jnp.asarray(lw, dtype=jnp.float64)
        if self.offset_law == "point":
            return lw
        if self.offset_law == "gaussian":
            return lw + 0.5 * V0
        n = X.shape[0]
        if isinstance(X, jsparse.BCOO):
            logk = log_kappa_sparse(X, [tuple(e) for e in effects], offset_var=offset_var,
                                    colmean=colmean)
        else:
            logk = log_kappa_dense([(X,) + tuple(e) for e in effects], n,
                                   offset_var=offset_var)
        return lw + logk

    def design(self, X, colmean=None):
        """Cached kernel design for `X`: the two-level split when every column takes at
        most two values, the level collapse when at most `MAX_LEVELS` (both exact, the
        collapsed kernel), else the per-entry `DenseDesign` (dense) or `SparseDesign`
        (BCOO); `kernel_design` picks their Chebyshev collapse per update."""
        key = (id(X), None if colmean is None else id(colmean))
        hit = self._designs.get(key)
        if hit is not None and hit[0] is X:
            return hit[1]
        d = two_level_design(X, colmean)
        if d is None:
            d = level_design(X, colmean)
        if d is None:
            d = sparse_design(X, colmean) if isinstance(X, jsparse.BCOO) else dense_design(X)
        self._designs[key] = (X, d)
        return d

    def row_split(self, design, X, colmean, base, y):
        """`design` (the kernel design of `X`) as a `RowSplit` when some rows carry no
        cumulant term (`_scale_abs` zero: every `s_ir = 0`), else `design` itself. Cached
        per `(X, colmean, rows)`: the rows are fixed by the response (the censoring
        pattern, the zeros of a binary outcome), so a fit builds `X[rows]` and its design
        once."""
        if not self.split_rows or isinstance(design, RowSplit):
            return design
        n = X.shape[0]
        live = np.asarray(_scale_abs(base, y, n)) != 0.0
        k = _row_bucket(int(live.sum()))
        if k >= n:
            return design
        # pad with zero-weight rows (they add nothing to the Fourier sums) to a bucketed
        # count, so refits on data of the same size reuse the compiled kernels
        rows = np.sort(np.r_[np.flatnonzero(live), np.flatnonzero(~live)[: k - live.sum()]])
        key = ("split", id(X), None if colmean is None else id(colmean), rows.size,
               hash(rows.tobytes()))
        hit = self._designs.get(key)
        if hit is not None and hit[0] is X:
            return hit[1]
        XR = take_matrix_rows(X, rows)
        split = RowSplit(jnp.asarray(rows), XR, self.design(XR, colmean), design)
        self._designs[key] = (X, split)
        return split

    def _split_memo(self, split):
        """The factor memo for `split`'s rows (None when memoization is off)."""
        if self.factor_cache_bytes <= 0:
            return None
        rm = self._rows_memo
        if rm.rows is not split.rows:
            rm.rows, rm.cache = split.rows, _FactorCache(self.factor_cache_bytes)
        return rm.cache

    def build_spectral_aux(self, base, y, X, effects, offset, design, law, offset_var=0.0,
                           colmean=None, keys=None, ntau=None):
        """The `SpectralAux` for one effect update. `effects` are the OTHER effects as
        `(alpha, mu, var)` over the shared design `X`; `law = (m, v)` is the updated
        effect's current (or trial) posterior, used only to size the grid. `ntau` pins a
        rung of the ladder (the engine's refit); None sizes it from the reach. On a
        `RowSplit` the CF and the offset variance cover the split's rows (`aux.rows`) and
        the rate term every row."""
        split = design if isinstance(design, RowSplit) else None
        design = _fourier_design(design)
        ref = self.ref_for(base)
        Tmax = ref.tail_Tmax(self.tol)
        n = X.shape[0]
        memo = self._memo()
        keys = [None] * len(effects) if keys is None else list(keys)
        V0 = jnp.zeros(n) + jnp.asarray(offset_var)
        sparse = isinstance(X, jsparse.BCOO)
        op = BCOOOperator(X) if sparse else None
        c_arr = None if colmean is None else jnp.asarray(colmean)
        if self.offset_law == "point":
            V0 = jnp.zeros(n)  # no offset variance under the plug-in, the intercept's included
        for (alpha, mu, var), slot in zip(effects if self.offset_law != "point" else [], keys):
            refs = (jnp.asarray(alpha), jnp.asarray(mu), jnp.asarray(var))
            if sparse:
                mom = lambda r=refs: _sparse_effect_moments(op, *r, c_arr)  # noqa: E731
            else:
                mom = lambda r=refs: effect_moments((jnp.asarray(X),) + r)  # noqa: E731
            V0 = V0 + (mom() if memo is None else memo.moments(slot, refs, mom))[1]
        if ntau is None:
            m, v = law
            ext = _offset_extent(base, y, offset)
            reach = max(_reach(ext, design, m, v, V0, self.kappa), ext + self._mark.value)
            ntau = spectral_ntau(reach, Tmax, ref.pad(self.tol), self.safety)
        ntau = self._ratchet.apply(ladder_ntau(ntau), 1 << 14)
        tau, wq, psi = ref.grid(Tmax, ntau)
        lex = self.log_exposure(base, y, X, effects, V0, offset_var, colmean)
        rows = None
        y_cf, X_cf, memo_cf, ov_cf = y, X, memo, offset_var
        if split is not None:
            rows = split.rows
            V0 = V0[rows]
            y_cf, X_cf, memo_cf = _take_rows(y, rows), split.X, self._split_memo(split)
            if jnp.ndim(offset_var) >= 1:  # a per-row variance (covariate blocks)
                ov_cf = jnp.asarray(offset_var)[rows]
        k = V0.shape[0]
        if self.offset_law == "gaussian":
            phi = jnp.exp(-0.5 * V0[:, None] * tau[None, :] ** 2).astype(jnp.complex128)
            return SpectralAux(y, phi, V0, tau, wq, psi, lex, rows)
        if self.offset_law == "point":
            # the plug-in: every offset (the effects' AND the intercept's) at its mean
            return SpectralAux(y, jnp.ones((k, tau.shape[0]), jnp.complex128), jnp.zeros(k),
                               tau, wq, psi, lex, rows)
        phi, V = self.mixture_cf(base, y_cf, X_cf, effects, design, tau, wq, psi,
                                 offset_var=ov_cf, colmean=colmean, keys=keys,
                                 cache=memo_cf)
        return SpectralAux(y, phi, V, tau, wq, psi, lex, rows)

    def mixture_cf(self, base, y, X, effects, design, tau, wq, psi, offset_var=0.0,
                   colmean=None, keys=None, cache=None):
        """`(phi, V)`: the zero-mean CF (n, ntau) of the exact offset law of `effects`
        (each `(alpha, mu, var)` over `X`) plus `N(0, offset_var)`, and its per-row
        variance, on the grid `tau`, by the factor path the design calls for (the level
        collapse, the Chebyshev collapse of a dense design, or the exact per-entry
        factor). `keys` / `cache` memoize the per-effect factors (`_FactorCache`)."""
        n = X.shape[0]
        level = isinstance(design, LevelDesign)
        if isinstance(X, jsparse.BCOO):
            phi, _, V = offset_cf_sparse(
                X, effects, tau, n=n, offset_var=offset_var, colmean=colmean,
                keys=keys, cache=cache, factor=_level_factor_fn(design) if level else None,
            )
            return phi, V
        eff = [(X,) + tuple(e) for e in effects]
        factor = None
        if isinstance(design, DenseDesign) and self.dense_kernel == "chebyshev":
            factor = self._cheb_factor_fn(design, base, y, tau, wq, psi)
        elif level:
            factor = _level_factor_fn(design)
        phi, _, V = offset_cf(eff, tau, n=n, offset_var=offset_var, keys=keys,
                              cache=cache, factor=factor)
        return phi, V

    def sigmoid_law(self, X, effects, design, offset_var=0.0, colmean=None, kappa=8.0,
                    decay=36.0, reach_var=0.0, cumulant="logistic"):
        """The exact offset law for expectations of the logistic function, `E sigma(z_i +
        o_i)` with `o` the zero-mean offset of `effects` (+ `N(0, offset_var)`), against
        the point-mass reference:

            E sigma(z + o) = sigma(z) + (1/pi) INT_0^inf Im[e^{itz} (phi(t) - 1)] / t
                             * ghat(t) dt,

        the z-derivative of the module identity (`ghat` the logistic kernel). Returns a dict
        (the fields of `offset_law.OffsetLaw`): the CF `phi` on the grid `tau`; the trapezoid
        weights `w1 = wq ghat / t` (0 at t = 0, where the integrand vanishes); `zmax`, the
        half-range beyond which the residual is below `e^{-decay}` and `sigma(z)` is
        returned instead; for the cumulant, `E A(z + o) - A(z) = (1/pi) INT Re[e^{itz}(1 -
        phi)] / t^2 ghat dt` (the module identity against the same reference), the
        weights `cv = wq ghat / t^2` (0 at t = 0) and the t = 0 node's limit `edge = wq_0
        V_i / 2` (n,), with `wq0`; and `w2 = wq ghat`, the weights of `E sigma'(z + o) -
        sigma'(z) = (1/pi) INT Re[e^{itz}(phi - 1)] ghat dt`. `reach_var` widens the
        window (and the grid) for a Gaussian offset of up to that variance added to the
        law later (`offset_law.law_plus`).

        The residual decays like `e^{-(|z| - R)}` outside the offset's reach `R` (every
        effect's largest shift, twice for the centering, plus `kappa` sd), so `zmax = R +
        decay` and a period of `2.2 zmax` keeps every aliased image below the same
        bound, whatever `z` is (the grid does not depend on the llr). Uncached: the
        E-step's grid is its own, and caching it would evict the effect updates'
        factors.

        `cumulant="cloglog"` builds the same law on the Mellin kernel's grid, for `E G(z +
        o)` (`offset_law.expect_cumulant`): `cv` and `w1`, `w2` are then complex and
        every sum reads `Re` of the weight times the integrand. The logistic-only readers
        (`offset_law.expect_sigmoid`, `expect_marginal`) refuse it."""
        n = X.shape[0]
        u = _umax(design)
        shift = 0.0
        var = float(jnp.max(jnp.asarray(offset_var) + jnp.zeros(()))) + float(reach_var)
        for alpha, mu, v in effects:
            live = jnp.asarray(alpha) > 1e-10
            shift += 2.0 * float(jnp.max(jnp.where(live, u * jnp.abs(jnp.asarray(mu)), 0.0)))
            var += float(jnp.max(jnp.where(live, u * u * jnp.asarray(v), 0.0)))
        zmax = shift + kappa * math.sqrt(var) + decay
        ref = Reference("null", cumulant=cumulant)
        Tmax = ref.tail_Tmax(self.tol)
        ntau = ladder_ntau(math.ceil(2.2 * zmax * Tmax / (2.0 * math.pi)) + 1)
        tau, wq, psi = ref.grid(Tmax, ntau)
        phi, V = self.mixture_cf(Bernoulli(), jnp.zeros(n), X, effects, design, tau, wq,
                                 psi, offset_var=offset_var, colmean=colmean)
        cv, w1, w2 = _weights(tau, wq, psi)
        return dict(phi=phi, tau=tau, w1=w1, w2=w2, zmax=zmax, cv=cv, edge=0.5 * wq[0] * V,
                    wq0=wq[0])

    def _cheb_factor_fn(self, design, base, y, tau, wq, psi):
        """The factor builder for `offset_cf` on a dense design: the smallest ladder N
        whose tail bound, weighted by how the kernel and the null read `phi` (`sum_i s_i`
        rows, each frequency's value / score / Price weight at the widest column), is
        within `cheb_tol`; the exact feature scan past the ladder."""
        cv, c1, c2 = (jnp.abs(w) for w in _weights(tau, wq, psi))
        n = design.Xb.shape[1]
        if _is_spectrum(base):  # psi = 1: the rows' own spectra carry the decay
            ns = jnp.sum(jnp.abs(base.spectral_rows(y, tau)[0]), axis=0)
        else:
            ns = float(jnp.sum(_scale_abs(base, y, n)))
        U = float(jnp.max(_umax(design)))
        w = ns * (cv + c1 * U + c2 * U**2) / jnp.pi

        def build(x, alpha, mu, var, tau_):
            for N in cheb_ladder(n, self.cheb_min_gain):
                cd = cheb_design(design, N)
                if float(w @ cheb_factor_tail(cd, alpha, mu, var, tau_)) <= self.cheb_tol:
                    return cheb_factor(cd, alpha, mu, var, tau_)
            return _effect_cf((x, alpha, mu, var), tau_)

        return build

    def kernel_design(self, design, aux, base, law, floor=None, n_rows=None):
        """The design the kernel runs on for this update: `design` itself, except that a
        `DenseDesign` or `SparseDesign` under `dense_kernel="chebyshev"` gets the smallest
        ladder N (at least `floor`'s) whose estimated collapse error at `law = (m, v)` is
        within `cheb_tol` (`cheb_error`, O(N p ntau) per rung), or stays exact past the
        ladder (and, sparse and centered, under the Gaussian reference).
        The engine calls it again at the solved `(m, v)`; the same design back means
        the solve stands.
        On a `RowSplit` it picks the collapse of the split's Fourier design, with the
        ladder capped as for the whole design (`n_rows`): the split then runs the same
        kernel the unsplit fit would, on fewer rows. (Capped at its own rows, it would
        turn to the exact kernel sooner, and the exact kernels do not profile the prior
        variance.)"""
        if isinstance(design, RowSplit):
            inner = None if floor is None else floor.fourier
            n_all = max(int(a.shape[0]) for a in jax.tree_util.tree_leaves(aux.y)
                        if jnp.ndim(a) >= 1)
            kd = self.kernel_design(design.fourier, _fourier_aux(aux), base, law, inner,
                                    n_rows=n_all)
            if floor is not None and kd is inner:
                return floor
            return design if kd is design.fourier else design._replace(fourier=kd)
        if not isinstance(design, (DenseDesign, SparseDesign)) or self.dense_kernel == "exact":
            return design
        if isinstance(floor, (DenseDesign, SparseDesign)):
            return floor
        if (isinstance(design, SparseDesign) and self.ref.kind == "gaussian"
                and bool(jnp.any(design.base != 0.0))):
            # the Gaussian reference anchored at a nonzero baseline floors b = u^2 - ell^2
            # at 0 (`_factor_ab`): a kink in x the interpolant cannot resolve
            return design
        m, v = (jnp.asarray(a, dtype=jnp.float64) for a in law)
        s = jnp.sqrt(v)
        n = aux.phi.shape[0]
        zeta = _zeta(self.ref, aux)
        amp = jnp.abs(aux.phi) + (0.0 if zeta is None else jnp.abs(zeta))
        if _is_spectrum(base):  # psi = 1: each row's own spectrum is its weight
            wabs = jnp.sum(amp * jnp.abs(base.spectral_rows(aux.y, aux.tau)[0]), axis=0)
        else:
            wabs = amp.T @ _scale_abs(base, aux.y, n)  # sum_i s_i (|W_ik| + |Z_ik|)
        lo = 0 if floor is None else floor.theta.shape[0]
        for N in cheb_ladder(n if n_rows is None else n_rows, self.cheb_min_gain):
            if N < lo:
                continue
            cd = floor if (floor is not None and N == lo) else cheb_design(design, N)
            if _cheb_within(cheb_error(cd, aux, wabs, m, s), s, self.cheb_tol):
                return cd
        return design

    def grid_ok(self, err, v, aux=None, base=Bernoulli()) -> bool:
        """Does the solved update's measured aliasing (`glm_spectral_ser`'s `err`) meet
        `alias_tol`? With `aux`, the tolerance is floored at the roundoff of the rung
        difference itself: the sums run over `ntau` nodes of `sum_i s_i`-sized row weights,
        so two rungs differ by `~ eps sum_i s_i ntau` even with no aliasing at all, and a
        tolerance below that would climb the ladder forever (`alias_tol=1e-13` at n = 5000
        reached ntau = 8193 with a 3e-9 difference)."""
        tol = self.alias_tol
        if aux is not None:
            aux = _fourier_aux(aux)
            n, ntau = aux.phi.shape
            ns = float(jnp.sum(_scale_abs(base, aux.y, n)))
            tol = max(tol, 8.0 * 2.2e-16 * (1.0 + ns) * ntau)
        return bool(_within(jnp.asarray(err), jnp.sqrt(jnp.asarray(v)), tol))

    def mark_reach(self, offset, design, m, v, V, base=Bernoulli(), y=None):
        """Record the effect-shift part of a solved update's reach in the fit's high-water
        mark, so later updates start on a rung that covers it. With `y`, the rows' extent
        includes their component shifts (`_offset_extent`)."""
        ext = (float(jnp.max(jnp.abs(jnp.asarray(offset)))) if y is None
               else _offset_extent(base, y, offset))
        reach = _reach(ext, _fourier_design(design), m, v, V, self.kappa)
        self._mark.value = max(self._mark.value, reach - ext)
