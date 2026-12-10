"""Proportional-odds SuSiE: the row algebra, the threshold step, and the fit against
independent references (the logistic fit at K = 2, a direct ordinal MLE at L = 1)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import sparse
from scipy.optimize import minimize
from scipy.special import expit

from gibss import proportional_odds as PO
from gibss import twogroup as TG
from gibss.cf_spectral import CharFnSpectral
from gibss.methods import fit_glm_susie
from gibss.response import GH, Bernoulli, Poisson, ProportionalOdds, Smoothed


def _sim(seed, n=400, p=10, dense=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)) if dense else (rng.random((n, p)) < 0.15).astype(float)
    eta = 1.5 * X[:, 3] - 1.2 * X[:, 7]
    return X, -eta + rng.logistic(size=n)  # logit P(T <= t) = t + eta


def _lbf(e):
    return np.asarray(e.feature_log_marginal) - e.null_log_marginal


def test_row_is_the_cumulative_logit_probability():
    theta = jnp.array([-1.0, 0.3, 2.0])
    bins = jnp.array([0, 1, 2, 3, 1])
    eta = jnp.array([0.4, -0.7, 1.1, -2.0, 3.0])
    rows = PO.row_aux(theta, bins)
    cdf = jnp.concatenate([jnp.full(1, -jnp.inf), theta, jnp.full(1, jnp.inf)])
    exact = jnp.log(jax.nn.sigmoid(cdf[bins + 1] + eta) - jax.nn.sigmoid(cdf[bins] + eta))
    base = ProportionalOdds()
    ll, grad, w = base.terms(eta, rows)
    np.testing.assert_allclose(ll + base.row_constant(rows), exact, rtol=1e-12, atol=1e-12)
    f = lambda e: base.terms(e, rows)[0]
    np.testing.assert_allclose(grad, jax.grad(lambda e: jnp.sum(f(e)))(eta), atol=1e-12)
    np.testing.assert_allclose(w, -jnp.diag(jax.hessian(lambda e: jnp.sum(f(e)))(eta)),
                               atol=1e-12)


def test_ordinal_bins_keep_ties_together():
    y = np.array([5.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0])
    bins, K = PO.ordinal_bins(y)
    assert K == 5 and list(bins) == [4, 0, 0, 0, 1, 2, 3, 3]
    bins, K = PO.ordinal_bins(y, n_bins=4)
    # the tie group at 1.0 (ranks 0-2) fills the first bin and more
    assert list(bins) == [3, 0, 0, 0, 1, 2, 2, 2] and K == 4
    with pytest.raises(ValueError):
        PO.ordinal_bins(np.ones(5))


def test_expect_softplus_cf_matches_gauss_hermite():
    c = jnp.linspace(-30.0, 30.0, 13)
    v = 2.0
    nodes, wts = np.polynomial.hermite.hermgauss(80)
    gh = TG.OffsetLaw(jnp.full(13, np.sqrt(2 * v)), jnp.asarray(nodes)[:, None],
                      jnp.asarray(wts / np.sqrt(np.pi))[:, None])
    sm = CharFnSpectral()
    X0 = jnp.zeros((13, 1))
    cf = TG.OffsetLaw(**sm.sigmoid_law(X0, [], sm.design(X0, None), offset_var=v))
    np.testing.assert_allclose(TG.expect_softplus(cf, c), TG.expect_softplus(gh, c),
                               atol=1e-10)


def test_two_bins_is_the_logistic_fit():
    """K = 2 is logistic regression on 1(bin 0) with intercept theta_1. Under the point law
    both fits plug in the intercept, so they agree; the other laws differ by the logistic
    intercept's q(b0) spread, which the plug-in thresholds do not carry."""
    X, T = _sim(1)
    po = PO.fit_proportional_odds_susie(X, T, n_bins=2, L=2, offset_law="point")
    bins, _ = PO.ordinal_bins(T, 2)
    lg = fit_glm_susie(X, (bins == 0).astype(float), L=2, method="cf_cavi_spectral",
                       offset_law="point")
    for a, b in zip(po.single_effects, lg.single_effects):
        np.testing.assert_allclose(_lbf(a), _lbf(b), atol=1e-3)
        np.testing.assert_allclose(a.alpha, b.alpha, atol=1e-6)
    assert abs(float(po.family_state.thresholds[0]) - lg.family_state.intercept_value) < 1e-3


def test_single_feature_matches_the_ordinal_mle():
    X, T = _sim(2)
    x = X[:, [3]]
    bins, K = PO.ordinal_bins(T, 6)

    def nll(par):  # an independent direct maximum likelihood
        th = par[0] + np.concatenate([[0.0], np.cumsum(np.exp(par[1:K - 1]))])
        e = x[:, 0] * par[-1]
        up = np.where(bins < K - 1, expit(th[np.minimum(bins, K - 2)] + e), 1.0)
        lo = np.where(bins > 0, expit(th[np.maximum(bins - 1, 0)] + e), 0.0)
        return -np.sum(np.log(up - lo))

    r = minimize(nll, np.zeros(K), method="BFGS")
    st = PO.fit_proportional_odds_susie(
        x, T, n_bins=6, L=1, center=False, prior_variance=100.0,
        family_state_kwargs={"estimate_prior_variance": False})
    e = st.single_effects[0]
    theta_mle = r.x[0] + np.concatenate([[0.0], np.cumsum(np.exp(r.x[1:K - 1]))])
    # the posterior mean of a Gaussian VI fit under a diffuse prior: the MLE to O(1/n)
    assert abs(float(e.mu[0]) - r.x[-1]) < 0.1 * float(np.sqrt(e.var[0]))
    np.testing.assert_allclose(st.family_state.thresholds, theta_mle, atol=5e-3)


def test_threshold_step_is_the_coordinate_maximum():
    X, T = _sim(3)
    data = PO.prep_data(X, T, n_bins=8, center=True)
    st = PO.fit_proportional_odds_susie(X, T, n_bins=8, L=2, max_iter=3)
    law = TG.offset_rule(st, data=data)
    z = PO._z(st)

    def F(theta):
        return float(jnp.sum(PO.expected_loglik(law, z, PO.row_aux(theta, data.bins))))

    theta = jnp.asarray(st.family_state.thresholds)
    st2 = PO.update_thresholds_step(data, st)
    theta2 = jnp.asarray(st2.family_state.thresholds)
    assert F(theta2) >= F(theta) - 1e-9
    g = jax.grad(lambda t: jnp.sum(PO.expected_loglik(law, z, PO.row_aux(t, data.bins))))(
        theta2)
    assert float(jnp.max(jnp.abs(g))) < 1e-4
    for k in range(theta2.shape[0]):
        for d in (-1e-2, 1e-2):
            assert F(theta2.at[k].add(d)) < F(theta2)


@pytest.mark.parametrize("law", ["gaussian", "mixture"])
def test_recovers_effects_dense_sparse_parity_and_elbo_rises(law):
    X, T = _sim(4, n=500, p=30, dense=False)
    d = PO.fit_proportional_odds_susie(X, T, n_bins=10, L=3, offset_law=law)
    s = PO.fit_proportional_odds_susie(sparse.BCOO.fromdense(jnp.asarray(X)), T, n_bins=10,
                                       L=3, offset_law=law)
    tops = {int(np.argmax(e.alpha)) for e in d.single_effects if np.max(e.alpha) > 0.9}
    assert tops == {3, 7}
    for a, b in zip(d.single_effects, s.single_effects):
        np.testing.assert_allclose(a.alpha, b.alpha, atol=1e-7)
    np.testing.assert_allclose(d.family_state.thresholds, s.family_state.thresholds, atol=1e-7)
    assert np.all(np.diff(d.family_state.elbo_history) > -1e-6)


def test_null_switches_off():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(400, 10))
    st = PO.fit_proportional_odds_susie(X, rng.logistic(size=400), n_bins=10, L=2)
    assert max(float(np.max(e.alpha)) for e in st.single_effects) < 0.2


def test_invalid_configurations_raise():
    X, T = _sim(0, n=50)
    with pytest.raises(TypeError, match="CharFnSpectral"):
        PO.fit_proportional_odds_susie(X, T, n_bins=3,
                                       response=Smoothed(ProportionalOdds(), GH(9)))
    with pytest.raises(ValueError, match="absorb the intercept"):
        PO.fit_proportional_odds_susie(X, T, n_bins=3,
                                       family_state_kwargs={"estimate_intercept": True})
    with pytest.raises(TypeError, match="softplus_rows"):
        CharFnSpectral().validate(Poisson())
    CharFnSpectral().validate(Bernoulli())
    CharFnSpectral().validate(ProportionalOdds())


def test_newton_terms_are_the_exact_tridiagonal_hessian():
    X, T = _sim(6, n=200)
    st = PO.fit_proportional_odds_susie(X, T, n_bins=12, L=2, max_iter=2)
    data = PO.prep_data(X, T, n_bins=12, center=True)
    law, z = TG.offset_rule(st, data=data), PO._z(st)
    theta = jnp.asarray(st.family_state.thresholds) + 0.3 * jnp.sin(jnp.arange(11.0))
    _, g, d, e = PO._threshold_newton_terms(theta, z, law, data.bins)

    def f(t):
        return PO._threshold_value(t, z, law, data.bins)

    H = jax.hessian(f)(theta)
    np.testing.assert_allclose(g, jax.grad(f)(theta), atol=1e-10)
    np.testing.assert_allclose(d, jnp.diag(H), atol=1e-10)
    np.testing.assert_allclose(e, jnp.diag(H, 1), atol=1e-10)
    np.testing.assert_array_equal(jnp.triu(H, 2), 0.0)


def test_every_distinct_value_its_own_bin():
    """K = n: n - 1 thresholds, one per gap between sorted values (rms::orm's model)."""
    X, T = _sim(7, n=300)
    st = PO.fit_proportional_odds_susie(X, T, L=2)
    theta = np.asarray(st.family_state.thresholds)
    assert theta.shape == (299,) and np.all(np.diff(theta) > 0)
    assert {int(np.argmax(e.alpha)) for e in st.single_effects} == {3, 7}
