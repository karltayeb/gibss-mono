"""Lehmann two-group SuSiE: the Lehmann llr, the inner EM in the shared baseline, and
gene-set recovery from a ranking."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from gibss import grouped_ph as g
from gibss import lehmann_twogroup as lt
from gibss.response import GH, Smoothed, TwoGroupMarginal


def _baseline_from_delta(delta):
    cum_end = jnp.cumsum(delta)
    cum_start = cum_end - delta
    zero = jnp.zeros(1)
    return g.Baseline(delta, cum_start, cum_end, zero, zero)


def _sim(n=3000, p=30, theta=1.0, seed=7, b0=-2.5, b=2.0, j=5):
    """Non-null genes arrive at rate e^theta: rank 1 = earliest = top of the list."""
    rng = np.random.default_rng(seed)
    X = (rng.random((n, p)) < 0.1).astype(float)
    z = rng.random(n) < 1 / (1 + np.exp(-(b0 + b * X[:, j])))
    T = -np.log(rng.random(n)) / np.exp(theta * z)
    rank = np.argsort(np.argsort(T)) + 1.0
    return X, rank


def _pip(state):
    return 1 - np.prod([1 - np.asarray(e.alpha) for e in state.single_effects], axis=0)


def _posterior_mean(state, j):
    return sum(float(np.asarray(e.alpha)[j] * np.asarray(e.mu)[j]) for e in state.single_effects)


def test_llr_closed_forms():
    rng = np.random.default_rng(0)
    # ties throughout, and a tied block at each end so every row kind appears
    r = np.r_[np.round(rng.random(196), 2), -1.0, -1.0, 2.0, 2.0]
    ctx = g.prepare_grouped_context(g.bins_from_ranking(r), "reverse")
    base = g.solve_baseline(ctx, jnp.asarray(rng.normal(size=200)))
    np.testing.assert_allclose(g.lehmann_llr(ctx, base, 0.0), 0.0, atol=1e-12)
    theta = 0.7
    llr = np.asarray(g.lehmann_llr(ctx, base, theta))
    k = np.asarray(ctx.bin_of)
    kind = np.asarray(ctx.row_kind)
    d, cs, ce = (np.asarray(a)[k] for a in (base.delta, base.cum_start, base.cum_end))
    bm1 = np.expm1(theta)
    ev = theta - bm1 * ce
    with np.errstate(divide="ignore", invalid="ignore"):  # d = 0 off the interval rows
        iv = -bm1 * cs + np.log(-np.expm1(-np.exp(theta) * d)) - np.log(-np.expm1(-d))
    cn = -bm1 * cs
    want = np.where(kind == g.EVENT, ev, np.where(kind == g.INTERVAL, iv, cn))
    np.testing.assert_allclose(llr, want, rtol=1e-10, atol=1e-12)
    assert {g.EVENT, g.INTERVAL, g.CENSORED} == set(np.unique(kind))


@pytest.mark.parametrize("direction,top_k", [("forward", None), ("reverse", None),
                                             ("reverse", 300), ("forward", 300)])
def test_inner_em_fixed_point_is_the_profile_mle(direction, top_k):
    """At the converged inner EM the baseline maximizes the plug-in two-group marginal
    likelihood of the ranking over every block increment (censored block excluded)."""
    X, rank = _sim(n=1500)
    data = lt.prep_data(X, rank, top_k=top_k, direction=direction, center=True)
    theta = 1.0 if direction == "forward" else -1.0
    state = lt.initialize_state(data, L=1, theta=theta, pi=0.1,
                                family_state_kwargs={"inner_tol": 1e-12})
    fs = state.family_state
    eta = jnp.full(1500, fs.intercept_value)

    def ll(delta):
        return g.lehmann_log_likelihood(data.grouped, _baseline_from_delta(delta), theta, eta)

    delta = jnp.asarray(fs.baseline.delta)
    grad = jax.grad(ll)(delta)
    live = np.asarray(data.grouped.bin_kind) != g.CENSORED
    # scale-free check: d ll / d log delta
    np.testing.assert_allclose(np.asarray(grad * delta)[live], 0.0, atol=1e-7)


def test_covariate_free_baseline_matches_large_n_limit():
    """n -> inf: the gene at rank quantile u has Lambda0 = x(u) solving
    1 - u = (1 - pi) e^{-x} + pi e^{-b x} (the mixture survival at the true pi, b)."""
    n, pi, theta = 20000, 0.1, 1.0
    rng = np.random.default_rng(3)
    z = rng.random(n) < pi
    T = -np.log(rng.random(n)) / np.exp(theta * z)
    rank = np.argsort(np.argsort(T)) + 1.0
    data = lt.prep_data(np.zeros((n, 1)), rank, direction="forward", center=False)
    state = lt.initialize_state(data, L=1, theta=theta, pi=pi)
    lam = np.asarray(state.family_state.baseline.cum_end)[np.asarray(data.grouped.bin_of)]
    b = np.exp(theta)
    for u in (0.05, 0.25, 0.5, 0.75, 0.95):
        x = brentq(lambda t, u=u: (1 - pi) * np.exp(-t) + pi * np.exp(-b * t) - (1 - u), 0, 50)
        i = int(np.argmin(np.abs(rank / n - u)))
        np.testing.assert_allclose(lam[i], x, rtol=0.05)


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_recovers_enriched_gene_set(direction):
    X, rank = _sim()
    s = lt.fit_lehmann_twogroup_susie(X, rank, direction=direction, omega=1.0, pi=0.1, L=3)
    pip = _pip(s)
    assert pip[5] > 0.7
    # omega > 0 is "non-null at the top" in both directions: enrichment is positive
    assert _posterior_mean(s, 5) > 0
    # No other gene set is called enriched. This seed has a chance-DEPLETED set (16: mean
    # rank 1600 vs 1500, 297 genes) that the reverse fit supports at PIP ~0.8 with a
    # negative effect: at the fitted state its SER log BF is ~3.9 under the point,
    # Gaussian and exact offset laws alike, so that is the model's answer, not a kernel
    # error (the old quad default reported ~0.2 from its too-narrow GH proposal).
    for j in np.flatnonzero(pip > 0.3):
        assert j == 5 or _posterior_mean(s, j) < 0
    ez = np.asarray(lt.compute_Ez(s))
    top = rank <= 100
    assert ez[top].mean() > ez[~top].mean()
    assert np.isfinite(lt.log_likelihood(lt.prep_data(X, rank, direction=direction), s))


def test_exact_offset_law():
    """The mixture offset law runs end to end (exact CF in the baseline E-step)."""
    from gibss.cf_spectral import CharFnSpectral

    X, rank = _sim()
    s = lt.fit_lehmann_twogroup_susie(
        X, rank, direction="forward", L=3,
        response=Smoothed(TwoGroupMarginal(), CharFnSpectral(offset_law="mixture")))
    assert _pip(s)[5] > 0.9


def test_partial_ranking_and_smoothed_response():
    X, rank = _sim()
    s = lt.fit_lehmann_twogroup_susie(X, rank, top_k=500, direction="reverse", L=3)
    assert s.family_state.baseline is not None
    assert _pip(s)[5] > 0.5
    s2 = lt.fit_lehmann_twogroup_susie(X, rank, direction="reverse", L=3,
                                       response=Smoothed(TwoGroupMarginal(), GH(7)))
    assert _pip(s2)[5] > 0.5


@pytest.mark.parametrize("center", [False, True])
def test_dense_and_sparse_agree(center):
    from jax.experimental import sparse

    X, rank = _sim(n=1000, p=15)
    kw = {"direction": "reverse", "top_k": 200, "L": 2, "center": center}
    a = lt.fit_lehmann_twogroup_susie(X, rank, **kw)
    b = lt.fit_lehmann_twogroup_susie(sparse.BCOO.fromdense(jnp.asarray(X)), rank, **kw)
    np.testing.assert_allclose(_pip(a), _pip(b), atol=1e-8)


def test_rejects_bad_inputs():
    X, rank = _sim(n=200, p=6)
    with pytest.raises(ValueError, match="pi"):
        lt.fit_lehmann_twogroup_susie(X, rank, pi=1.0)
    with pytest.raises(ValueError, match="direction"):
        lt.fit_lehmann_twogroup_susie(X, rank, direction="up")
    with pytest.raises(ValueError, match="intercept"):
        lt.fit_lehmann_twogroup_susie(X, rank, family_state_kwargs={"estimate_intercept": True})


def test_covariate_block_from_a_ranking():
    """A covariate block in the Lehmann two-group (no exact ELBO: f0 is never
    parameterized): the fit recovers the gene-level covariates' signs from the ranking
    alone, and a block with a vanishing prior leaves the fit unchanged."""
    from gibss.covariate_blocks import CovariateBlock

    rng = np.random.default_rng(0)
    n, p = 1500, 12
    X = (rng.random((n, p)) < 0.1).astype(float)
    Z = rng.standard_normal((n, 2))
    z = rng.random(n) < 1 / (1 + np.exp(-(-2.0 + 2.5 * X[:, 4] + 0.8 * Z[:, 0] - 0.6 * Z[:, 1])))
    pv = np.clip(np.where(z, rng.beta(0.15, 1.0, n), rng.random(n)), 1e-300, 1.0)
    kw = dict(ranking=pv, omega=1.5, pi=0.15, L=2, max_iter=15,
              family_state_kwargs={"estimate_prior_variance": False})
    ref = lt.fit_lehmann_twogroup_susie(X, **kw)
    st = lt.fit_lehmann_twogroup_susie(X, covariate_blocks=[CovariateBlock(Z, "zb", 4.0)], **kw)
    m = np.asarray(st.family_state.covariate_blocks[0].mean)
    assert m[0] > 0.4 and m[1] < -0.2
    inert = lt.fit_lehmann_twogroup_susie(
        X, covariate_blocks=[CovariateBlock(Z, "zb", 1e-10)], **kw)
    np.testing.assert_allclose(np.asarray(inert.pip), np.asarray(ref.pip), atol=1e-6)
