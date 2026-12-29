"""Monotone transformations of a censored response (`monotone_spline`): the basis against
Bernstein and finite differences, the rank map, the step basis, and the h-step against a
bound-constrained L-BFGS-B, with the rows from the reference likelihoods
(`censored_rows_reference`, checked here against scipy)."""

from math import comb

import censored_rows_reference as LE
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import optimize, stats

from gibss.monotone_spline import (
    CensoredResponse,
    MonotoneSpline,
    RankMap,
    SplineDesign,
    StepTransformation,
    Transformation,
    h_objective,
    maximize_h,
)
from gibss.response import CensoredNormalRows

jax.config.update("jax_enable_x64", True)

SCIPY = {"normal": stats.norm, "logistic": stats.logistic,
         "gumbel_max": stats.gumbel_r, "gumbel_min": stats.gumbel_l}


def _censored(rng, n):
    """Exact, right-, left- and interval-censored rows, a quarter each."""
    y = np.exp(0.7 * rng.normal(size=n))
    lo, hi = y.copy(), y.copy()
    kind = rng.integers(0, 4, n)
    c = y * np.exp(0.5 * rng.normal(size=n))
    lo[kind == 1], hi[kind == 1] = np.minimum(y, c)[kind == 1], np.inf
    lo[kind == 2], hi[kind == 2] = -np.inf, np.maximum(y, c)[kind == 2]
    w = 0.5 * np.abs(rng.normal(size=n)) + 0.05
    lo[kind == 3], hi[kind == 3] = (y - w)[kind == 3], (y + w)[kind == 3]
    return CensoredResponse.from_bounds(lo, hi)


def test_no_interior_knots_is_bernstein():
    sp = MonotoneSpline.make(0.0, 2.0, 5)
    y = np.linspace(0.0, 2.0, 11)
    u = y / 2.0
    want = np.stack([comb(5, k) * u**k * (1 - u) ** (5 - k) for k in range(6)], 1)
    np.testing.assert_allclose(sp.basis(y), want, atol=1e-14)


def test_derivative_extension_and_linear_reproduction():
    sp = MonotoneSpline.make(-1.0, 3.0, 3, [0.2, 1.0, 2.1])
    rng = np.random.default_rng(0)
    theta = np.cumsum(np.r_[-2.0, np.abs(rng.normal(size=sp.size - 1))])
    y = np.linspace(-2.0, 4.0, 301)
    e = 1e-6
    fd = (sp.evaluate(theta, y + e) - sp.evaluate(theta, y - e)) / (2 * e)
    inside = (y > -1.0) & (y < 3.0)
    np.testing.assert_allclose(fd[inside], sp.evaluate(theta, y[inside], deriv=True),
                               atol=1e-8)
    # linear outside [lo, hi], along the end tangents (C1 at the ends)
    ends = sp.evaluate(theta, np.array([-1.0, 3.0]), deriv=True)
    np.testing.assert_allclose(fd[~inside], np.where(y[~inside] < 0, ends[0], ends[1]),
                               atol=1e-6)
    assert np.all(np.diff(sp.evaluate(theta, y)) > 0)
    np.testing.assert_allclose(sp.evaluate(sp.linear_theta(0.3, 2.0), y), 0.3 + 2.0 * y,
                               atol=1e-13)


def test_response_validation():
    with pytest.raises(ValueError, match="lower <= upper"):
        CensoredResponse.from_bounds([1.0], [0.0])
    with pytest.raises(ValueError, match="both ends"):
        CensoredResponse.from_bounds([-np.inf], [np.inf])
    with pytest.raises(ValueError, match="NaN"):
        CensoredResponse.from_bounds([np.nan])
    r = CensoredResponse.from_bounds([1.0, -np.inf, 2.0, 0.5], [1.0, 3.0, np.inf, 0.9])
    assert list(r.exact) == [1, 0, 0, 0]
    assert list(r.has_lo) == [1, 0, 1, 1] and list(r.has_hi) == [1, 1, 0, 1]


@pytest.mark.parametrize("name", sorted(LE.ERRORS))
def test_reference_rows_match_scipy_and_have_finite_gradients(name):
    law, d = LE.ERRORS[name], SCIPY[name]
    rng = np.random.default_rng(1)
    a = 3.0 * rng.normal(size=200)
    b = a + 2.0 * np.abs(rng.normal(size=200)) + 1e-3
    one, zero = np.ones(200), np.zeros(200)
    with np.errstate(divide="ignore"):
        # the interval from the tail it sits in: 1 - F cancels in the upper tail
        upper = d.sf(a) < 0.5
        iv = np.where(upper, np.log(d.sf(a) - d.sf(b)), np.log(d.cdf(b) - d.cdf(a)))
        cases = [((zero, one, one), iv),
                 ((zero, zero, one), d.logcdf(b)),
                 ((zero, one, zero), d.logsf(a)),
                 ((one, one, one), d.logpdf(a))]
    for masks, want in cases:
        got = np.asarray(LE.row_loglik(law, a, b, *masks))
        ok = np.isfinite(want)  # scipy's direct form underflows in the far tails
        np.testing.assert_allclose(got[ok], want[ok], rtol=1e-11, atol=1e-11)
        assert np.all(np.isfinite(got))
    z = jnp.linspace(-40.0, 40.0, 81)
    for ex, lo, hi in [(0, 1, 1), (0, 0, 1), (0, 1, 0), (1, 1, 1)]:
        m = [jnp.full(81, float(v)) for v in (ex, lo, hi)]
        g = jax.grad(lambda z, m=m: jnp.sum(LE.row_loglik(law, z, z + 0.5, *m)))(z)
        assert bool(jnp.all(jnp.isfinite(g)))


@pytest.mark.parametrize("name", sorted(LE.ERRORS))
def test_h_step_matches_bound_constrained_lbfgs(name):
    """Mixed censoring, cubic with interior knots, the Gaussian law: projected Newton
    reaches L-BFGS-B's maximum on the same box, and the result is monotone."""
    rng = np.random.default_rng(2)
    r = _censored(rng, 150)
    sp = Transformation.from_response(r, degree=3, n_interior=3)
    D = SplineDesign.build(sp, r)
    eta = 0.5 * rng.normal(size=r.n)
    tf = LE.row_terms(LE.ERRORS[name], D, eta,
                      LE.gauss_law(0.2 + 0.1 * rng.random(r.n), 24))
    theta0 = sp.linear_theta(-1.0, 1.0)
    fit = maximize_h(D, tf, theta0)
    T = np.asarray(D.T)

    def f(gm):
        Q, g, _ = h_objective(D, tf, jnp.asarray(T @ gm))
        return -float(Q), -(T.T @ np.asarray(g))

    ref = optimize.minimize(f, np.linalg.solve(T, theta0), jac=True, method="L-BFGS-B",
                            bounds=[(None, None)] + [(1e-8, None)] * (sp.size - 1),
                            options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-11})
    assert fit.converged
    assert fit.value >= -ref.fun - 1e-9
    assert np.all(np.diff(fit.theta) > 0)


def test_penalty_shrinks_toward_linear():
    """A large second-difference penalty pulls theta onto a line (h linear in the
    Greville abscissae), and the penalized objective is what was maximized."""
    rng = np.random.default_rng(3)
    r = _censored(rng, 200)
    sp = Transformation.from_response(r, degree=3, n_interior=6)
    D = SplineDesign.build(sp, r)
    tf = LE.row_terms(LE.Logistic(), D, np.zeros(r.n), LE.point_law())
    free = maximize_h(D, tf, sp.linear_theta(-1.0, 1.0))
    pen = maximize_h(D, tf, sp.linear_theta(-1.0, 1.0), penalty=1e6)
    def curv(th):
        return np.abs(np.diff(th, 2)).max()

    assert curv(pen.theta) < 1e-3 * curv(free.theta)


def test_proportional_hazards_recovers_h():
    """Gumbel-min rows (PH), h(y) = 2 log y, right-censoring, eta known: the h-step at the
    plug-in law recovers h on the bulk of the data."""
    rng = np.random.default_rng(5)
    n = 4000
    eta = rng.normal(size=n)
    eps = np.log(-np.log(rng.random(n)))
    y = np.exp((eta + eps) / 2.0)
    c = np.exp(0.8 * rng.normal(size=n) + 0.5)
    r = CensoredResponse.from_bounds(np.minimum(y, c), np.where(y <= c, y, np.inf))
    sp = Transformation.from_response(r, degree=3, n_interior=4)
    D = SplineDesign.build(sp, r)
    fit = maximize_h(D, LE.row_terms(LE.GumbelMin(), D, eta, LE.point_law()),
                     sp.linear_theta(0.0, 1.0))
    grid = np.quantile(r.lower, [0.25, 0.5, 0.75])
    assert fit.converged
    np.testing.assert_allclose(sp.evaluate(fit.theta, grid), 2.0 * np.log(grid), atol=0.1)


@pytest.mark.parametrize("name", ["normal", "gumbel_max"])
def test_h_objective_derivatives_match_finite_differences(name):
    rng = np.random.default_rng(7)
    r = _censored(rng, 60)
    sp = Transformation.from_response(r, degree=3, n_interior=2)
    D = SplineDesign.build(sp, r)
    tf = LE.row_terms(LE.ERRORS[name], D, 0.3 * rng.normal(size=r.n),
                      LE.gauss_law(np.full(r.n, 0.4), 16))
    theta = sp.linear_theta(-0.5, 1.1) + 0.05 * np.arange(sp.size)
    _, g, H = (np.asarray(x) for x in h_objective(D, tf, jnp.asarray(theta), 2.0,
                                                  jnp.eye(sp.size)))
    e = 1e-5
    for k in range(sp.size):
        d = np.zeros(sp.size)
        d[k] = e
        qp, gp, _ = h_objective(D, tf, jnp.asarray(theta + d), 2.0, jnp.eye(sp.size))
        qm, gm, _ = h_objective(D, tf, jnp.asarray(theta - d), 2.0, jnp.eye(sp.size))
        assert abs((float(qp) - float(qm)) / (2 * e) - g[k]) < 1e-6 * (1 + abs(g[k]))
        np.testing.assert_allclose((np.asarray(gp) - np.asarray(gm)) / (2 * e), H[:, k],
                                   rtol=1e-6, atol=1e-6)


def test_rank_map_is_monotone_c1_with_mid_ranks():
    ends = np.array([3.0, 1.0, 1.0, 2.0, 10.0, 2.0, 2.0, 50.0])
    g = RankMap.fit(ends)
    v = np.array([1.0, 2.0, 3.0, 10.0, 50.0])
    np.testing.assert_allclose(g(v), np.array([1.0, 3.5, 5.5, 6.5, 7.5]) / 8)
    y = np.linspace(-10.0, 80.0, 4001)
    assert np.all(np.diff(g(y)) > 0)
    assert np.all(g.deriv(v) > 0)
    e = 1e-6
    fd = (g(y + e) - g(y - e)) / (2 * e)
    np.testing.assert_allclose(fd, g.deriv(y), atol=1e-5)  # C1, tails included


@pytest.mark.parametrize("name", ["normal", "gumbel_min"])
def test_rank_map_fit_is_invariant_to_monotone_transforms_of_y(name):
    """y and sinh(2 y) give the same h-step coefficients: the basis at the data depends on
    ranks only, and g' moves the value by a theta-free constant."""
    rng = np.random.default_rng(8)
    r = _censored(rng, 200)
    eta = 0.5 * rng.normal(size=r.n)

    def fit(resp):
        tr = Transformation.from_response(resp, degree=4, n_interior=2)
        D = SplineDesign.build(tr, resp)
        return maximize_h(D, LE.row_terms(LE.ERRORS[name], D, eta, LE.point_law()),
                          tr.linear_theta(-2.0, 4.0))

    def warp(a):
        return np.sinh(2.0 * a)  # monotone, keeps the +-inf censoring codes

    r2 = CensoredResponse.from_bounds(warp(r.lower), warp(r.upper))
    a, b = fit(r), fit(r2)
    assert a.converged and b.converged
    np.testing.assert_allclose(a.theta, b.theta, atol=1e-7)


def test_from_ordinal_bounds():
    r = CensoredResponse.from_ordinal(np.array([0, 1, 2, 3, 1]))
    np.testing.assert_array_equal(r.lower, [-np.inf, 1, 2, 3, 1])
    np.testing.assert_array_equal(r.upper, [1, 2, 3, np.inf, 2])
    with pytest.raises(ValueError, match="integer"):
        CensoredResponse.from_ordinal(np.array([0.5, 1.0]))
    with pytest.raises(ValueError, match="0..1"):
        CensoredResponse.from_ordinal(np.array([0, 2]), n_levels=2)


def test_step_basis_semantics():
    r = CensoredResponse.from_ordinal(np.array([0, 1, 2, 2]))
    tr = StepTransformation.from_response(r)
    np.testing.assert_array_equal(tr.cuts, [1.0, 2.0])
    np.testing.assert_array_equal(tr.basis([2.0, 1.0]), [[0, 1], [1, 0]])
    np.testing.assert_array_equal(tr.evaluate([-1.0, 3.0], [0.5, 1.0, 1.7, 2.0, 9.0]),
                                  [-np.inf, -1.0, -1.0, 3.0, 3.0])
    with pytest.raises(ValueError, match="cuts only"):
        tr.basis([1.5])
    with pytest.raises(ValueError, match="censored rows only"):
        StepTransformation.from_response(CensoredResponse.from_bounds(np.array([1.0, 2.0])))


def test_censored_normal_rows_terms():
    """`CensoredNormalRows` is the censored normal log-likelihood with its exact score and
    curvature (autodiff of the reference `row_loglik`), finite far in both tails."""
    rng = np.random.default_rng(9)
    n = 200
    lo = 3.0 * rng.normal(size=n)
    hi = lo + 2.0 * np.abs(rng.normal(size=n)) + 1e-3
    kind = np.arange(n) % 4
    hi = np.where(kind == 0, lo, hi)
    aux = tuple(jnp.asarray(a) for a in (lo, hi, (kind == 0) * 1.0,
                                         np.isin(kind, [0, 1, 3]) * 1.0,
                                         np.isin(kind, [0, 2, 3]) * 1.0))
    eta = jnp.asarray(6.0 * rng.normal(size=n))
    ll, g, w = CensoredNormalRows().terms(eta, aux)

    def f(e):
        return LE.row_loglik(LE.Normal(), aux[0] - e, aux[1] - e, *aux[2:])

    idx = jnp.arange(n)
    d1 = jax.vmap(jax.grad(lambda e, i: f(eta.at[i].set(e))[i]))(eta, idx)
    d2 = jax.vmap(jax.grad(jax.grad(lambda e, i: f(eta.at[i].set(e))[i])))(eta, idx)
    np.testing.assert_allclose(ll, f(eta), atol=1e-12)
    np.testing.assert_allclose(g, d1, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(w, -d2, rtol=1e-9, atol=1e-12)
    assert np.all(np.isfinite(np.asarray(w))) and np.all(np.asarray(w) >= 0.0)


@pytest.mark.parametrize("rows", ["ordinal", "current_status"])
def test_step_h_step_matches_the_dense_h_step(rows):
    """The step basis's structured h-step (tridiagonal, O(n + K)) reaches the dense
    projected Newton's maximum on the one-hot design: ordinal rows (every interval spans
    adjacent cuts) and current-status rows (one-sided only; the maximum ties many cuts,
    increments on the floor)."""
    rng = np.random.default_rng(12)
    n = 300
    eta = 0.8 * rng.normal(size=n)
    if rows == "ordinal":
        z = eta + rng.logistic(size=n)
        r = CensoredResponse.from_ordinal(np.digitize(z, np.quantile(z, np.linspace(0, 1, 13)[1:-1])))
    else:
        t, c = np.exp(eta + rng.logistic(size=n)), np.exp(rng.normal(size=n))
        r = CensoredResponse.from_bounds(np.where(t > c, c, -np.inf), np.where(t > c, np.inf, c))
    tr = StepTransformation.from_response(r)
    D = tr.design(r)
    assert D.adjacent
    tf = LE.row_terms(LE.Logistic(), D, -eta, LE.gauss_law(np.full(n, 0.3), 24))
    theta0 = tr.ramp(-2.0, 2.0)
    fast = maximize_h(D, tf, theta0)
    slow = maximize_h(D.dense(tr.size), tf, theta0)
    assert fast.converged and slow.converged
    assert abs(fast.value - slow.value) < 1e-8 * (1 + abs(slow.value))
    # left-censored rows below every event prefer h -> -inf there: the objective is flat
    # in that tail (gain below e^-20), so h is arbitrary there (`maximize_h`)
    live = slow.theta > -15.0
    np.testing.assert_allclose(fast.theta[live], slow.theta[live], atol=1e-5)
    if rows == "current_status":
        assert np.sum(np.diff(fast.theta) < 1e-6) > 10
