"""Grouped proportional hazards: the baseline solver, the GroupedPH rows, and rankings
in the Cox front door."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from gibss import cox
from gibss import grouped_ph as g
from gibss.cox_poisson import breslow_log_cumhaz, fit_cox_susie
from gibss.response import GroupedPH, cloglog_curv, cloglog_phi, log1mexp


def _rows(ctx, base):
    y = (ctx.row_kind != g.CENSORED).astype(float)
    interval = (ctx.row_kind == g.INTERVAL).astype(float)
    return y, base.rho, interval


def _tied_bins(n, seed=0):
    rng = np.random.default_rng(seed)
    return g.bins_from_ranking(np.round(rng.random(n), 1)), jnp.asarray(rng.normal(size=n))


def test_cloglog_helpers_match_closed_forms_and_autodiff():
    x = jnp.asarray(np.r_[1e-12, 1e-6, 1e-4, 1e-3 * (1 + 1e-9), 0.3, 0.69, 0.7, 3.0, 39.0, 41.0, 300.0])
    f = lambda t: log1mexp(jnp.exp(t))  # loglik in eta = log x
    d1 = jax.vmap(jax.grad(f))(jnp.log(x))
    d2 = jax.vmap(jax.grad(jax.grad(f)))(jnp.log(x))
    np.testing.assert_allclose(cloglog_phi(x), d1, rtol=1e-7, atol=1e-300)
    ok = x > 1e-9  # autodiff of the closed form loses digits below that; the series does not
    np.testing.assert_allclose(cloglog_curv(x)[ok], -d2[ok], rtol=1e-6, atol=1e-300)
    np.testing.assert_allclose(cloglog_curv(x[0]), x[0] / 2, rtol=1e-12)
    np.testing.assert_allclose(log1mexp(jnp.asarray([1e-8, 0.5, 5.0])),
                               np.log(-np.expm1(-np.array([1e-8, 0.5, 5.0]))), rtol=1e-12)


def test_bins_from_ranking_ties_and_top_k():
    r = np.array([3.0, 1.0, 1.0, 2.0, 5.0, 4.0, 4.0])
    np.testing.assert_array_equal(g.bins_from_ranking(r), [2, 0, 0, 1, 4, 3, 3])
    # top_k keeps the blocks with fewer than top_k items ahead of them
    np.testing.assert_array_equal(g.bins_from_ranking(r, top_k=5), [2, 0, 0, 1, 4, 3, 3])
    np.testing.assert_array_equal(g.bins_from_ranking(r, top_k=4), [2, 0, 0, 1, 3, 3, 3])
    np.testing.assert_array_equal(g.bins_from_ranking(r, top_k=3), [2, 0, 0, 1, 2, 2, 2])
    np.testing.assert_array_equal(g.bins_from_ranking(r, top_k=2), [1, 0, 0, 1, 1, 1, 1])
    with pytest.raises(ValueError):
        g.bins_from_ranking(r, top_k=7)


def test_context_kinds_by_direction():
    bins = np.array([0, 0, 1, 2, 3, 3])
    fwd = g.prepare_grouped_context(bins, "forward")
    rev = g.prepare_grouped_context(bins, "reverse")
    np.testing.assert_array_equal(fwd.bin_kind, [g.INTERVAL, g.EVENT, g.EVENT, g.CENSORED])
    np.testing.assert_array_equal(rev.bin_kind, [g.INTERVAL, g.EVENT, g.EVENT, g.CENSORED])
    np.testing.assert_array_equal(rev.bin_of, [3, 3, 2, 1, 0, 0])
    bre = g.prepare_grouped_context(bins, "forward", "breslow")
    assert not bre.has_interval and fwd.has_interval


def test_breslow_ties_match_cox_poisson_baseline():
    bins, eta = _tied_bins(80)
    ctx = g.prepare_grouped_context(bins, "forward", "breslow")
    base = g.solve_baseline(ctx, eta)
    fixed = cox.prepare_fixed_cox_context(ctx.fit_time, jnp.ones(80))
    np.testing.assert_allclose(base.log_offset, breslow_log_cumhaz(fixed, eta), atol=1e-12)


def test_equal_weights_interval_closed_form():
    ctx = g.prepare_grouped_context(np.r_[np.zeros(30), np.arange(1, 31)].astype(int))
    base = g.solve_baseline(ctx, jnp.zeros(60))
    np.testing.assert_allclose(base.delta[0], np.log(2.0), rtol=1e-12)


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_solver_is_the_profile_maximizer(direction):
    bins, eta = _tied_bins(80, seed=1)
    ctx = g.prepare_grouped_context(bins, direction)
    base = g.solve_baseline(ctx, eta)
    grad = jax.grad(lambda d: g.grouped_log_likelihood(ctx, eta, d))(base.delta)
    live = np.asarray(ctx.bin_kind) != g.CENSORED
    np.testing.assert_allclose(grad[live], 0.0, atol=1e-9)
    # scale equivariance: shifting eta rescales the jumps, the offsets absorb it
    shifted = g.solve_baseline(ctx, eta + 3.0)
    np.testing.assert_allclose(shifted.delta * np.exp(3.0), base.delta, rtol=1e-10)
    np.testing.assert_allclose(shifted.log_offset + 3.0, base.log_offset, atol=1e-10)


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_grouped_rows_are_the_profile_score_and_curvature(direction):
    bins, eta = _tied_bins(80, seed=2)
    ctx = g.prepare_grouped_context(bins, direction)
    base = g.solve_baseline(ctx, eta)
    aux = _rows(ctx, base)

    def profile(e):
        return g.grouped_log_likelihood(ctx, e, g.solve_baseline(ctx, e).delta)

    _, grad, weight = GroupedPH().terms(eta + base.log_offset, aux)
    # envelope theorem: the row score at the solved baseline is the profile score
    np.testing.assert_allclose(jax.grad(profile)(eta), grad, atol=1e-10)
    # weight is the exact per-row curvature at a fixed baseline
    rows = lambda e: GroupedPH().terms(e + base.log_offset, aux)[0].sum()
    np.testing.assert_allclose(-jnp.diag(jax.hessian(rows)(eta)), weight, atol=1e-10)
    # and the rows' loglik equals the grouped loglik up to an eta-free constant
    ll = lambda e: GroupedPH().terms(e + base.log_offset, aux)[0].sum()
    diff = lambda e: ll(e) - g.grouped_log_likelihood(ctx, e, base.delta)
    np.testing.assert_allclose(diff(eta), diff(eta + 0.3 * jnp.sin(jnp.arange(80.0))), atol=1e-9)


def _sim_ranking(n=1500, p=40, seed=1):
    rng = np.random.default_rng(seed)
    X = (rng.random((n, p)) < 0.1).astype(float)
    latent = 1.5 * X[:, 3] + rng.gumbel(size=n)  # Plackett-Luce: higher = earlier
    rank = np.argsort(np.argsort(-latent)) + 1.0
    return X, rank


def _pip(state):
    return 1 - np.prod([1 - np.asarray(e.alpha) for e in state.single_effects], axis=0)


def test_full_ranking_is_the_survival_fit():
    X, rank = _sim_ranking()
    a = fit_cox_susie(X, ranking=rank, L=3, baseline="shared")
    b = fit_cox_susie(X, event_time=rank, event_type=np.ones(rank.shape[0]), L=3, baseline="shared")
    np.testing.assert_allclose(_pip(a), _pip(b), atol=1e-12)
    assert _pip(a)[3] > 0.99


def test_forward_top_k_is_the_right_censored_fit():
    X, rank = _sim_ranking()
    k = 150
    a = fit_cox_susie(X, ranking=rank, top_k=k, L=3)
    t = np.minimum(rank, k + 1.0)
    b = fit_cox_susie(X, event_time=t, event_type=(rank <= k).astype(float), L=3)
    np.testing.assert_allclose(_pip(a), _pip(b), atol=1e-12)


def test_reverse_top_k_uses_interval_rows_and_finds_the_signal():
    X, rank = _sim_ranking()
    s = fit_cox_susie(X, ranking=rank, top_k=150, direction="reverse", L=3)
    assert type(s.family_state).__name__ == "CoxGroupedFamilyState"
    assert _pip(s)[3] > 0.99
    # reverse reads the list bottom-up: a feature that raises the rank has beta < 0
    m3 = sum(np.asarray(e.alpha)[3] * np.asarray(e.mu)[3] for e in s.single_effects)
    assert m3 < 0
    with pytest.raises(ValueError, match="baseline"):
        fit_cox_susie(X, ranking=rank, top_k=150, direction="reverse", baseline="profiled")


def test_hit_list_profile_is_cloglog():
    """Two blocks (an unordered hit list read in reverse): the grouped baseline profiles
    to a cloglog binomial on the first block -- the profile loglik in beta equals the
    cloglog loglik maximized over its intercept."""
    rng = np.random.default_rng(3)
    n = 400
    x = rng.normal(size=n)
    miss = (rng.random(n) < 0.6).astype(int)  # not on the list: the bottom block (label 1)
    ctx = g.prepare_grouped_context(miss, "reverse")  # reverse reads the misses first
    assert ctx.has_interval

    def profile(beta):
        eta = beta * jnp.asarray(x)
        return float(g.grouped_log_likelihood(ctx, eta, g.solve_baseline(ctx, eta).delta))

    def cloglog(beta):
        def nll(a):
            mu = np.exp(a[0] + beta * x)
            return -np.sum(miss * np.log(-np.expm1(-mu)) - (1 - miss) * mu)
        return -minimize(nll, [0.0], method="BFGS", options={"gtol": 1e-10}).fun

    for beta in (-0.7, 0.0, 0.4):
        np.testing.assert_allclose(profile(beta), cloglog(beta), atol=1e-6)


@pytest.mark.parametrize("center", [False, True])
def test_dense_and_sparse_agree_on_interval_rows(center):
    from jax.experimental import sparse

    X, rank = _sim_ranking(n=600, p=20, seed=4)
    kw = {"ranking": rank, "top_k": 80, "direction": "reverse", "L": 2, "center": center}
    a = fit_cox_susie(X, **kw)
    b = fit_cox_susie(sparse.BCOO.fromdense(jnp.asarray(X)), **kw)
    np.testing.assert_allclose(_pip(a), _pip(b), atol=1e-10)
