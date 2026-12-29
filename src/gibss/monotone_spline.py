"""Monotone B-spline transformations and their plug-in estimate from censored rows.

The transformation model is P(Y <= y | x) = F(h(y) - eta), with h increasing and the error
law F fixed (`transformation`). This module holds the part that does not depend on F:

  * `Transformation`: h(y) = s(g(y)), the rank map g of y into [0, 1] (`RankMap`)
    followed by the spline s. g is the mid-rank ECDF of the pooled finite endpoints, a
    monotone C1 cubic (PCHIP) through them, continued linearly past the data's range. The
    data come out uniform on [0, 1], so the basis resolution follows the data density, and
    the fit depends on y through its ranks only: invariant to monotone transformations of
    y, the model's own invariance. For an exact row, log h'(y) = log s'(g(y)) + log
    g'(y); the second term is free of theta (it comes from the data's spacings, and moves
    the ELBO's constant only).
  * `StepTransformation`: h free at each distinct endpoint, for ordinal and grouped data.
  * `MonotoneSpline`: s(u) = sum_k theta_k B_k(u), a clamped B-spline of degree d >= 1 on
    [lo, hi] (in a `Transformation`, the mapped range of the data), extended linearly
    outside (C1 at the ends).
    With no interior knots it is the Bernstein polynomial of degree d (the `tram` basis).
    theta = T gamma with gamma =
    (theta_0, delta_1, ..., delta_{K-1}) and T the cumulative-sum matrix, so increasing
    coefficients (delta >= 0) give h' >= 0: h' is the degree d - 1 B-spline with
    coefficients d delta_k / (t_{k+d} - t_k). For d <= 2 this is also necessary.
  * `CensoredResponse`: rows observed as Y in (L, R], with L = R an exact row, L = -inf
    left-censored, R = +inf right-censored.
  * `SplineDesign`: the basis at every row's mapped ends (B_lo, B_hi) and the derivative
    basis at the exact rows times g'(y) (B_d), built once per fit, so h_lo = B_lo theta,
    h_hi = B_hi theta and h'(y) = B_d theta are linear in theta.
  * `maximize_h`: the h-step. It maximizes

        Q(gamma) = sum_i r_i(h_lo_i, h_hi_i) + sum_{i exact} log h'(y_i) - pen(theta)

    over delta >= floor by projected Newton, for any per-row function r_i that returns its
    value, gradient and 2x2 Hessian in (h_lo_i, h_hi_i) (`RowTerms`). The family supplies
    r_i: the expected log-likelihood of the row under the fit's law for eta, with the
    `log h'` Jacobian of exact rows left to this module. Each r_i is concave in (h_lo,
    h_hi) when F has a log-concave density (all four families), and Q is concave in gamma,
    so the maximum is unique when it exists.

`elementwise_terms` turns any elementwise, differentiable `fn(h_lo, h_hi) -> (n,)` into
`RowTerms` by autodiff; a kernel with its own derivatives can return `RowTerms` directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline, CubicHermiteSpline, PchipInterpolator
from scipy.linalg import solveh_banded

__all__ = [
    "CensoredResponse",
    "MonotoneSpline",
    "RankMap",
    "RowTerms",
    "SplineDesign",
    "StepDesign",
    "StepTransformation",
    "Transformation",
    "elementwise_terms",
    "h_objective",
    "maximize_h",
]


# ---------------------------------------------------------------- the response


class CensoredResponse(NamedTuple):
    """Rows observed as Y_i in (L_i, R_i]. `exact` where L = R, `has_lo` where L is finite,
    `has_hi` where R is finite (float 0/1 masks, (n,)). An exact row has has_lo = has_hi
    = 1 and is read at L."""

    lower: np.ndarray
    upper: np.ndarray
    exact: np.ndarray
    has_lo: np.ndarray
    has_hi: np.ndarray

    @classmethod
    def from_bounds(cls, lower, upper=None):
        """`upper=None` makes every row exact at `lower`. Rows need L <= R and at least one
        finite end; NaN is not a censoring code (use +-inf)."""
        lower = np.asarray(lower, dtype=float)
        upper = lower.copy() if upper is None else np.asarray(upper, dtype=float)
        if lower.shape != upper.shape or lower.ndim != 1:
            raise ValueError("lower and upper must be 1-D arrays of the same length")
        if np.isnan(lower).any() or np.isnan(upper).any():
            raise ValueError("NaN bound: mark censoring with -inf (left) or +inf (right)")
        if np.any(lower > upper):
            raise ValueError("every row needs lower <= upper")
        if np.any(np.isneginf(lower) & np.isposinf(upper)):
            raise ValueError("a row censored at both ends carries no information")
        if np.any(np.isposinf(lower)) or np.any(np.isneginf(upper)):
            raise ValueError("lower = +inf or upper = -inf is not a valid interval")
        has_lo = np.isfinite(lower)
        has_hi = np.isfinite(upper)
        exact = has_lo & has_hi & (lower == upper)
        return cls(lower, upper, exact.astype(float), has_lo.astype(float),
                   has_hi.astype(float))

    @property
    def n(self):
        return self.lower.shape[0]

    def finite_ends(self):
        """Every finite endpoint."""
        return np.concatenate([self.lower[self.has_lo > 0], self.upper[self.has_hi > 0]])

    @classmethod
    def from_ordinal(cls, levels, n_levels=None):
        """Ordinal rows: level k of 0..K-1 is Y in (k, k + 1], level 0 left-censored at 1
        and level K - 1 right-censored at K - 1, so the cuts are 1..K-1 and every row
        shares them. With the step basis (`StepTransformation`) h is free at each cut:
        the logistic law is then cumulative-logit (proportional odds) regression and
        the normal law cumulative probit. `n_levels` defaults to max(levels) + 1."""
        lv = np.asarray(levels)
        if lv.ndim != 1 or not np.issubdtype(lv.dtype, np.integer) and not np.all(lv == np.round(lv)):
            raise ValueError("levels must be a 1-D array of integer codes")
        lv = lv.astype(int)
        K = int(lv.max()) + 1 if n_levels is None else int(n_levels)
        if lv.min() < 0 or lv.max() >= K:
            raise ValueError(f"levels must lie in 0..{K - 1}")
        if K < 2:
            raise ValueError("ordinal rows need at least two levels")
        lower = np.where(lv == 0, -np.inf, lv.astype(float))
        upper = np.where(lv == K - 1, np.inf, lv + 1.0)
        return cls.from_bounds(lower, upper)



# ---------------------------------------------------------------- the basis


@dataclass(frozen=True)
class MonotoneSpline:
    """A clamped B-spline basis of degree `degree` >= 1 with `knots` the full knot vector
    (each end repeated degree + 1 times), on [lo, hi] = [knots[0], knots[-1]]."""

    knots: np.ndarray
    degree: int

    @classmethod
    def make(cls, lo, hi, degree=6, interior=()):
        """The basis on [lo, hi] with the given interior knots; `interior=()` is the
        Bernstein polynomial of degree `degree`."""
        if degree < 1:
            raise ValueError("degree >= 1 (h' must exist for the exact rows' Jacobian)")
        lo, hi = float(lo), float(hi)
        if not hi > lo:
            raise ValueError(f"the spline needs hi > lo, got [{lo}, {hi}]")
        inner = np.sort(np.asarray(interior, dtype=float))
        if inner.size and (inner[0] <= lo or inner[-1] >= hi or np.any(np.diff(inner) <= 0)):
            raise ValueError("interior knots must be distinct and strictly inside (lo, hi)")
        t = np.concatenate([[lo] * (degree + 1), inner, [hi] * (degree + 1)])
        return cls(t, int(degree))

    @property
    def lo(self):
        return float(self.knots[0])

    @property
    def hi(self):
        return float(self.knots[-1])

    @property
    def size(self):
        """K, the number of coefficients."""
        return self.knots.shape[0] - self.degree - 1

    def greville(self):
        """The Greville abscissae: theta_k = a + b xi_k reproduces h(y) = a + b y."""
        d, t = self.degree, self.knots
        return np.array([t[k + 1:k + d + 1].mean() for k in range(self.size)])

    def cumsum_matrix(self):
        """T (K, K) with theta = T gamma, gamma = (theta_0, delta_1, ..., delta_{K-1})."""
        return np.tril(np.ones((self.size, self.size)))

    def deriv_matrix(self):
        """M (K-1, K): the derivative's coefficients on the degree d - 1 basis (knots
        t[1:-1]) are c = M theta, c_k = d (theta_{k+1} - theta_k) / (t_{k+d+1} - t_{k+1})."""
        d, t, K = self.degree, self.knots, self.size
        M = np.zeros((K - 1, K))
        for k in range(K - 1):
            w = d / (t[k + d + 1] - t[k + 1])
            M[k, k], M[k, k + 1] = -w, w
        return M

    def _inside(self, y, deriv):
        y = np.clip(np.asarray(y, dtype=float), self.lo, self.hi)
        if not deriv:
            return BSpline.design_matrix(y, self.knots, self.degree).toarray()
        D = BSpline.design_matrix(y, self.knots[1:-1], self.degree - 1).toarray()
        return D @ self.deriv_matrix()

    def basis(self, y, deriv=False):
        """The rows of B (n, K) with h(y) = B theta (`deriv=True`: h'(y) = B theta). Below
        lo and above hi, h continues along its end tangent."""
        y = np.asarray(y, dtype=float)
        if deriv:
            return self._inside(y, True)
        B = self._inside(y, False)
        below, above = y < self.lo, y > self.hi
        if below.any() or above.any():
            d_lo = self._inside(np.array([self.lo]), True)[0]
            d_hi = self._inside(np.array([self.hi]), True)[0]
            B[below] += (y[below] - self.lo)[:, None] * d_lo[None, :]
            B[above] += (y[above] - self.hi)[:, None] * d_hi[None, :]
        return B

    def evaluate(self, theta, y, deriv=False):
        return self.basis(y, deriv) @ np.asarray(theta)

    def linear_theta(self, a, b):
        """The coefficients of h(y) = a + b y."""
        return a + b * self.greville()


# ---------------------------------------------------------------- the response map


class _AffineTails:
    """A map g on [y0, y1] continued linearly past each end along its end slope."""

    def _inner(self, y):
        raise NotImplementedError

    def _inner_deriv(self, y):
        raise NotImplementedError

    def __call__(self, y):
        y = np.asarray(y, dtype=float)
        yc = np.clip(y, self.y0, self.y1)
        u = self._inner(yc)
        d0, d1 = self._inner_deriv(np.array([self.y0, self.y1]))
        return u + np.where(y < self.y0, (y - self.y0) * d0, 0.0) + np.where(
            y > self.y1, (y - self.y1) * d1, 0.0)

    def deriv(self, y):
        y = np.asarray(y, dtype=float)
        return self._inner_deriv(np.clip(y, self.y0, self.y1))


@dataclass(frozen=True, eq=False)
class RankMap(_AffineTails):
    """The mid-rank ECDF of the pooled finite endpoints, u(v) = (#{< v} + #{= v} / 2) / N
    at each distinct value v, joined by a monotone C1 cubic (PCHIP). The end slopes are
    the end secants (PCHIP's one-sided rule can set them to 0, which would zero h' at the
    extreme exact rows); with interior PCHIP slopes at most 3 secants, that keeps the
    Fritsch-Carlson box, so g stays increasing."""

    y0: float
    y1: float
    curve: Any

    @classmethod
    def fit(cls, ends):
        ends = np.asarray(ends, dtype=float)
        v, counts = np.unique(ends, return_counts=True)
        if v.size < 2:
            raise ValueError("the rank map needs at least two distinct finite endpoints")
        below = np.concatenate([[0], np.cumsum(counts)[:-1]])
        u = (below + 0.5 * counts) / ends.size
        d = PchipInterpolator(v, u).derivative()(v)
        d[0] = (u[1] - u[0]) / (v[1] - v[0])
        d[-1] = (u[-1] - u[-2]) / (v[-1] - v[-2])
        return cls(float(v[0]), float(v[-1]), CubicHermiteSpline(v, u, d))

    def _inner(self, y):
        return self.curve(y)

    def _inner_deriv(self, y):
        return self.curve(y, 1)


@dataclass(frozen=True, eq=False)
class Transformation:
    """h(y) = s(g(y)): the rank map `g` (into [0, 1] on the data's range) and the
    monotone spline `s` on the mapped range."""

    g: Any
    spline: MonotoneSpline

    @classmethod
    def from_response(cls, response, degree=6, n_interior=0):
        """The rank map fitted to every finite endpoint, and a degree-`degree` spline on
        the mapped range [g(min), g(max)] with `n_interior` knots at evenly spaced
        quantiles of the mapped distinct endpoints (0 knots is Bernstein). Every row's h
        depends on ranks only."""
        ends = np.unique(response.finite_ends())
        if ends.size < 2:
            raise ValueError("h needs at least two distinct finite endpoints")
        g = RankMap.fit(response.finite_ends())
        a, b = (float(v) for v in g(ends[[0, -1]]))
        inner = ()
        if n_interior:
            u = g(ends)
            q = np.linspace(0.0, 1.0, n_interior + 2)[1:-1]
            inner = np.unique(np.quantile(u, q))
            inner = inner[(inner > a) & (inner < b)]
        return cls(g, MonotoneSpline.make(a, b, degree, inner))

    @property
    def size(self):
        return self.spline.size

    def basis(self, y, deriv=False):
        """B (n, K) with h(y) = B theta (`deriv=True`: h'(y) = B theta, the chain rule's
        g'(y) included)."""
        u = self.g(y)
        if not deriv:
            return self.spline.basis(u)
        return self.spline.basis(u, deriv=True) * self.g.deriv(y)[:, None]

    def evaluate(self, theta, y, deriv=False):
        return self.basis(np.atleast_1d(y), deriv) @ np.asarray(theta)

    def linear_theta(self, a, b):
        """The coefficients of h(y) = a + b g(y)."""
        return self.spline.linear_theta(a, b)

    def ramp(self, a, b):
        """Coefficients of h rising linearly in g(y) from a to b across the spline's range
        (the fit's starting h)."""
        lo, hi = self.spline.lo, self.spline.hi
        return self.linear_theta(a - (b - a) * lo / (hi - lo), (b - a) / (hi - lo))

    def cumsum_matrix(self):
        return self.spline.cumsum_matrix()

    def design(self, response):
        """The h-step's design for `response` (`SplineDesign`)."""
        return SplineDesign.build(self, response)

    @property
    def placeholder(self):
        """A finite in-range y for the rows' missing ends (masked out of the design)."""
        return self.g.y0


@dataclass(frozen=True)
class StepTransformation:
    """h free at each cut: `cuts` (K,) are the response's distinct finite endpoints and
    theta_k = h(cuts[k]), increasing. The basis of ordinal (and any grouped) data: every
    row reads h at cuts only, so a K-parameter h is the saturated fit (proportional odds,
    cumulative probit) whatever the spacing. h' does not exist, so it takes no exact
    rows; the response map plays no part (h depends on the cuts' order only)."""

    cuts: np.ndarray

    @classmethod
    def from_response(cls, response):
        if np.any(response.exact > 0):
            raise ValueError("the step basis takes censored rows only (h' does not exist "
                             "for an exact row's density); use the spline basis")
        cuts = np.unique(response.finite_ends())
        if cuts.size < 1:
            raise ValueError("the step basis needs at least one finite endpoint")
        return cls(cuts)

    @property
    def size(self):
        return self.cuts.shape[0]

    def _index(self, y):
        y = np.asarray(y, dtype=float)
        k = np.searchsorted(self.cuts, y)
        k = np.clip(k, 0, self.size - 1)
        if not np.all(self.cuts[k] == y):
            raise ValueError("the step basis is defined at its cuts only")
        return k

    def basis(self, y, deriv=False):
        """One-hot rows: h(cuts[k]) = theta_k. `deriv=True` is zero (no exact rows)."""
        y = np.atleast_1d(np.asarray(y, dtype=float))
        B = np.zeros((y.shape[0], self.size))
        if deriv:
            return B
        B[np.arange(y.shape[0]), self._index(y)] = 1.0
        return B

    def evaluate(self, theta, y, deriv=False):
        """h as a right-continuous step: theta_k on [cuts[k], cuts[k + 1]), -inf below the
        first cut (exact at the cuts, where every row reads it)."""
        if deriv:
            raise ValueError("the step basis has no derivative")
        theta = np.asarray(theta, dtype=float)
        y = np.atleast_1d(np.asarray(y, dtype=float))
        k = np.searchsorted(self.cuts, y, side="right") - 1
        return np.where(k >= 0, theta[np.clip(k, 0, self.size - 1)], -np.inf)

    def ramp(self, a, b):
        return np.linspace(a, b, self.size) if self.size > 1 else np.array([0.5 * (a + b)])

    def cumsum_matrix(self):
        return np.tril(np.ones((self.size, self.size)))

    def design(self, response):
        """The h-step's design for `response` (`StepDesign`: each row's cut indices)."""
        r = response
        i_lo = np.where(r.has_lo > 0, self._index(np.where(r.has_lo > 0, r.lower,
                                                           self.cuts[0])), 0)
        i_hi = np.where(r.has_hi > 0, self._index(np.where(r.has_hi > 0, r.upper,
                                                           self.cuts[0])), 0)
        j = jnp.asarray
        return StepDesign(j(i_lo), j(i_hi), j(r.exact), j(r.has_lo), j(r.has_hi))

    @property
    def placeholder(self):
        return float(self.cuts[0])


class SplineDesign(NamedTuple):
    """The h-step's fixed matrices for one response and `Transformation`. Rows with no
    lower (upper) end have zero B_lo (B_hi) rows, so h_lo (h_hi) is 0 there and the family
    ignores it; exact rows have B_lo = B_hi = B(y). B_d (n, K) is the derivative basis
    (with g'(y)) on exact rows, zero elsewhere, so sum log(B_d theta) is the exact rows'
    full log-Jacobian."""

    B_lo: Any
    B_hi: Any
    B_d: Any
    T: Any
    exact: Any
    has_lo: Any
    has_hi: Any

    @classmethod
    def build(cls, transformation, response):
        r, tr = response, transformation
        y_any = tr.placeholder  # a finite in-range y for the masked ends
        lo = np.where(r.has_lo > 0, r.lower, y_any)
        hi = np.where(r.has_hi > 0, r.upper, y_any)
        B_lo = tr.basis(lo) * r.has_lo[:, None]
        B_hi = tr.basis(hi) * r.has_hi[:, None]
        B_d = tr.basis(np.where(r.exact > 0, r.lower, y_any), deriv=True)
        B_d = B_d * r.exact[:, None]
        j = jnp.asarray
        return cls(j(B_lo), j(B_hi), j(B_d), j(tr.cumsum_matrix()), j(r.exact),
                   j(r.has_lo), j(r.has_hi))

    def ends(self, theta):
        """(h_lo, h_hi) per row at coefficients theta."""
        return self.B_lo @ theta, self.B_hi @ theta

    def log_jacobian(self, theta):
        """sum over exact rows of log h'(y_i) at coefficients theta."""
        ex = self.exact > 0
        hp = self.B_d @ theta
        return jnp.sum(jnp.where(ex, jnp.log(jnp.where(ex, hp, 1.0)), 0.0))


class StepDesign(NamedTuple):
    """The step basis's design: each row reads h at no more than two cuts, `i_lo` and
    `i_hi` (int (n,), 0 where the end is missing), so h_lo = theta[i_lo] and h_hi =
    theta[i_hi]. No exact rows (h' does not exist). O(n) memory at any number of cuts K;
    the h-step (`maximize_h`) exploits it when every interval row spans adjacent cuts
    (`adjacent`), as on ordinal data, and builds the dense one-hot design otherwise."""

    i_lo: Any
    i_hi: Any
    exact: Any
    has_lo: Any
    has_hi: Any

    def ends(self, theta):
        theta = jnp.asarray(theta)
        return (jnp.where(self.has_lo > 0, theta[self.i_lo], 0.0),
                jnp.where(self.has_hi > 0, theta[self.i_hi], 0.0))

    def log_jacobian(self, theta):
        del theta
        return 0.0

    @property
    def adjacent(self):
        """Does every two-sided row span adjacent cuts? Then the h-step Hessian in theta
        is tridiagonal."""
        both = (np.asarray(self.has_lo) > 0) & (np.asarray(self.has_hi) > 0)
        gap = np.asarray(self.i_hi) - np.asarray(self.i_lo)
        return bool(np.all(gap[both] == 1))

    def dense(self, K):
        """The equivalent `SplineDesign` (one-hot rows), O(n K)."""
        n = self.i_lo.shape[0]
        rows = np.arange(n)
        B_lo, B_hi = np.zeros((n, K)), np.zeros((n, K))
        B_lo[rows, np.asarray(self.i_lo)] = np.asarray(self.has_lo)
        B_hi[rows, np.asarray(self.i_hi)] = np.asarray(self.has_hi)
        j = jnp.asarray
        return SplineDesign(j(B_lo), j(B_hi), j(np.zeros((n, K))),
                            j(np.tril(np.ones((K, K)))), self.exact, self.has_lo,
                            self.has_hi)


# ---------------------------------------------------------------- the family hook


class RowTerms(NamedTuple):
    """A family's per-row expected log-likelihood r_i(h_lo_i, h_hi_i) (n,), its partials
    (g_lo, g_hi) and second partials (h_ll, h_lh, h_hh). Exact rows read h_lo only."""

    val: Any
    g_lo: Any
    g_hi: Any
    h_ll: Any
    h_lh: Any
    h_hh: Any


def elementwise_terms(fn, h_lo, h_hi):
    """`RowTerms` of an elementwise `fn(h_lo, h_hi) -> (n,)` (row i reads entry i only),
    by autodiff: one gradient of the sum, and its two directional derivatives."""

    def total(a, b):
        return jnp.sum(fn(a, b))

    grad = jax.grad(total, argnums=(0, 1))
    ones = jnp.ones_like(h_lo)
    (g_lo, g_hi), (h_ll, h_lh) = jax.jvp(lambda a: grad(a, h_hi), (h_lo,), (ones,))
    _, (_, h_hh) = jax.jvp(lambda b: grad(h_lo, b), (h_hi,), (ones,))
    return RowTerms(fn(h_lo, h_hi), g_lo, g_hi, h_ll, h_lh, h_hh)


# ---------------------------------------------------------------- the h-step


def _penalty_matrix(K, order):
    if order <= 0 or K <= order:
        return np.zeros((K, K))
    D = np.diff(np.eye(K), n=order, axis=0)
    return D.T @ D


def h_objective(design, terms_fn, theta, penalty=0.0, P=None):
    """`(Q, grad, hess)` in theta (K,): the rows' terms plus the exact rows' log h', minus
    `penalty/2 theta' P theta`. `terms_fn(h_lo, h_hi) -> RowTerms`."""
    h_lo, h_hi = design.ends(theta)
    t = terms_fn(h_lo, h_hi)
    hp = design.B_d @ theta
    ex = design.exact > 0
    hp_safe = jnp.where(ex, hp, 1.0)
    Q = jnp.sum(t.val) + jnp.sum(jnp.where(ex, jnp.log(hp_safe), 0.0))
    g = design.B_lo.T @ t.g_lo + design.B_hi.T @ t.g_hi
    g = g + design.B_d.T @ jnp.where(ex, 1.0 / hp_safe, 0.0)
    Bl, Bh, Bd = design.B_lo, design.B_hi, design.B_d
    cross = Bl.T @ (t.h_lh[:, None] * Bh)
    H = (Bl.T @ (t.h_ll[:, None] * Bl) + cross + cross.T + Bh.T @ (t.h_hh[:, None] * Bh)
         - Bd.T @ (jnp.where(ex, 1.0 / hp_safe**2, 0.0)[:, None] * Bd))
    if P is not None and penalty:
        Q = Q - 0.5 * penalty * theta @ (P @ theta)
        g = g - penalty * (P @ theta)
        H = H - penalty * P
    return Q, g, H


class HFit(NamedTuple):
    theta: np.ndarray
    value: float
    iterations: int
    converged: bool


def maximize_h(design, terms_fn, theta0, penalty=0.0, penalty_order=2, floor=1e-8,
               max_iter=100, tol=1e-12):
    """The h-step: projected Newton on the concave Q over gamma = T^{-1} theta, with the
    increments gamma_1.. >= `floor` (theta_0 free; a theta0 on the floor up to roundoff is
    lifted onto it). Each step: the free set is every
    coordinate off its bound or with an ascent gradient pointing inward; Newton on the
    free set (ridge-stabilized if the Hessian is singular there), the bound coordinates
    held; the step is projected onto the box and halved until Q rises (Armijo). Stops when
    the Newton decrement is below `tol (1 + |Q|)` nats. `theta0` must be increasing.

    `terms_fn(h_lo, h_hi) -> RowTerms` is the family's row hook (`elementwise_terms`).

    Censoring bounds that point outward past every other endpoint (a right-censored L below
    all of them, a left-censored R above) prefer h -> -inf (+inf) there. Their rows'
    log-likelihood is capped at 0, so the gain vanishes exponentially and the Newton
    decrement stops at a finite h; only h in that uninformative tail is arbitrary, and a
    `penalty` pins it.

    A `StepDesign` whose rows span adjacent cuts (`StepDesign.adjacent`) takes the same
    projected Newton in O(n + K) per step (`_maximize_steps`); any other step design, or
    one with a penalty, goes through its dense one-hot form (at most `DENSE_STEP_MAX`
    cuts)."""
    if isinstance(design, StepDesign):
        K = int(np.shape(theta0)[0])
        if design.adjacent and not penalty:
            return _maximize_steps(design, terms_fn, theta0, floor, max_iter, tol)
        if K > DENSE_STEP_MAX:
            raise ValueError(
                f"the step basis's dense h-step at {K} cuts (rows spanning non-adjacent "
                f"cuts, or a penalty) would need a {K} x {K} Hessian; at most "
                f"{DENSE_STEP_MAX} cuts there, or use the spline basis")
        design = design.dense(K)
    T = np.asarray(design.T)
    K = T.shape[0]
    Tinv = np.linalg.inv(T)
    P = jnp.asarray(_penalty_matrix(K, penalty_order)) if penalty else None
    gamma = Tinv @ np.asarray(theta0, dtype=float)
    scale = 1.0 + float(np.max(np.abs(theta0)))
    if np.any(gamma[1:] < -1e-10 * scale):
        raise ValueError("theta0 must be nondecreasing")
    # a warm start from an earlier h-step sits on the floor up to roundoff
    gamma[1:] = np.maximum(gamma[1:], floor)
    Tj = jnp.asarray(T)

    def evaluate(gm):
        Q, g, H = h_objective(design, terms_fn, Tj @ jnp.asarray(gm), penalty, P)
        return float(Q), T.T @ np.asarray(g), T.T @ np.asarray(H) @ T

    Q, g, H = evaluate(gamma)
    if not np.isfinite(Q):
        raise ValueError("the h objective is not finite at theta0")
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        bounded = np.zeros(K, bool)
        bounded[1:] = (gamma[1:] <= floor * (1.0 + 1e-6)) & (g[1:] < 0.0)
        free = ~bounded
        A = -H[np.ix_(free, free)]
        b = g[free]
        step_f = _psd_solve(A, b)
        dec = 0.5 * float(b @ step_f)
        if not dec > tol * (1.0 + abs(Q)):
            converged = True
            break
        step = np.zeros(K)
        step[free] = step_f
        t = 1.0
        accepted = False
        for _ in range(60):
            cand = gamma + t * step
            cand[1:] = np.maximum(cand[1:], floor)
            Qc, gc, Hc = evaluate(cand)
            if np.isfinite(Qc) and Qc >= Q + 1e-4 * float(g @ (cand - gamma)):
                accepted = True
                break
            t *= 0.5
        if not accepted:  # roundoff: no ascent left along the Newton direction
            converged = True
            break
        gamma, Q, g, H = cand, Qc, gc, Hc
    return HFit(T @ gamma, Q, it, converged)


# the most cuts the step basis's dense h-step takes (rows spanning non-adjacent cuts)
DENSE_STEP_MAX = 4000


def _step_terms(design, terms_fn, theta):
    """`(Q, g, d, e)` in theta for a `StepDesign`: the objective, its gradient (K,) and its
    tridiagonal Hessian (diagonal `d` (K,), `e_k = H[k, k + 1]` (K - 1,)), each row's
    terms scattered onto its cut indices."""
    K = theta.shape[0]
    t = terms_fn(*design.ends(theta))
    lo, hi = design.has_lo, design.has_hi

    def seg(v, idx, k=K):
        return jax.ops.segment_sum(v, idx, num_segments=k)

    g = seg(lo * t.g_lo, design.i_lo) + seg(hi * t.g_hi, design.i_hi)
    d = seg(lo * t.h_ll, design.i_lo) + seg(hi * t.h_hh, design.i_hi)
    e = (seg(lo * hi * t.h_lh, jnp.minimum(design.i_lo, K - 2), K - 1) if K > 1
         else jnp.zeros(0))
    return (float(jnp.sum(t.val)), np.asarray(g), np.asarray(d), np.asarray(e))


def _tridiag_psd_solve(diag, off, b):
    """`A^{-1} b` for the symmetric PSD tridiagonal A = (diag, off), with a growing ridge
    until the banded Cholesky succeeds (`_psd_solve`'s rule)."""
    scale = max(float(np.max(np.abs(diag))), 1.0) if diag.size else 1.0
    ab = np.zeros((2, diag.size))
    ab[0, 1:] = off
    ridge = 0.0
    for _ in range(30):
        ab[1] = diag + ridge
        if diag.size == 1:  # solveh_banded takes no 1 x 1 band
            if ab[1, 0] > 0.0:
                return b / ab[1]
        else:
            try:
                return solveh_banded(ab, b)
            except np.linalg.LinAlgError:
                pass
        ridge = 1e-12 * scale if ridge == 0.0 else ridge * 10.0
    raise np.linalg.LinAlgError("h-step Hessian is not positive semidefinite")


def _maximize_steps(design, terms_fn, theta0, floor, max_iter, tol):
    """`maximize_h`'s projected Newton for a `StepDesign` with adjacent rows, in theta.
    The free set is the same (theta_0 and every increment off its floor or with an
    inward ascent gradient); an increment held at its floor ties its two cuts, so the
    free directions are the indicators of the runs of tied cuts, and the Hessian
    restricted to them is tridiagonal again (contiguous runs of a tridiagonal matrix).
    O(n + K) per step at any K."""
    theta = np.asarray(theta0, dtype=float)
    scale = 1.0 + float(np.max(np.abs(theta)))
    gam = np.diff(theta)
    if np.any(gam < -1e-10 * scale):
        raise ValueError("theta0 must be nondecreasing")
    theta = theta[0] + np.concatenate([[0.0], np.cumsum(np.maximum(gam, floor))])

    def evaluate(th):
        return _step_terms(design, terms_fn, jnp.asarray(th))

    def project(th):
        return th[0] + np.concatenate([[0.0], np.cumsum(np.maximum(np.diff(th), floor))])

    Q, g, d, e = evaluate(theta)
    if not np.isfinite(Q):
        raise ValueError("the h objective is not finite at theta0")
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        g_inc = np.cumsum(g[::-1])[::-1]  # the gradient in the increments
        start = np.ones(theta.size, bool)
        start[1:] = ~((np.diff(theta) <= floor * (1.0 + 1e-6)) & (g_inc[1:] < 0.0))
        run = np.cumsum(start) - 1
        R = int(run[-1]) + 1
        inner = ~start[1:]  # e_k inside a run of tied cuts
        g_r = np.bincount(run, g, R)
        d_r = np.bincount(run, d, R) + 2.0 * np.bincount(run[:-1][inner], e[inner], R)
        step_r = _tridiag_psd_solve(-d_r, -e[start[1:]], g_r)
        dec = 0.5 * float(g_r @ step_r)
        if not dec > tol * (1.0 + abs(Q)):
            converged = True
            break
        step = step_r[run]
        t = 1.0
        accepted = False
        for _ in range(60):
            cand = project(theta + t * step)
            Qc, gc, dc, ec = evaluate(cand)
            if np.isfinite(Qc) and Qc >= Q + 1e-4 * float(g @ (cand - theta)):
                accepted = True
                break
            t *= 0.5
        if not accepted:  # roundoff: no ascent left along the Newton direction
            converged = True
            break
        theta, Q, g, d, e = cand, Qc, gc, dc, ec
    return HFit(theta, Q, it, converged)


def _psd_solve(A, b):
    """`A^{-1} b` for symmetric PSD A, with a growing ridge until Cholesky succeeds."""
    scale = max(float(np.max(np.abs(np.diag(A)))), 1.0) if A.size else 1.0
    ridge = 0.0
    for _ in range(30):
        try:
            L = np.linalg.cholesky(A + ridge * np.eye(A.shape[0]))
            return np.linalg.solve(L.T, np.linalg.solve(L, b))
        except np.linalg.LinAlgError:
            ridge = 1e-12 * scale if ridge == 0.0 else ridge * 10.0
    raise np.linalg.LinAlgError("h-step Hessian is not positive semidefinite")

