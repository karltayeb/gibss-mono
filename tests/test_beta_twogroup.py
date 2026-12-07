"""Beta two-group SuSiE: uniform null, Lehmann-Beta alternative, on p-values."""

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist

from gibss import beta_twogroup as bt
from gibss import twogroup


def _sig(x):
    return 1 / (1 + np.exp(-x))


def _sim(form, lam, n=4000, p=30, seed=11, base=0.08, b=2.0, j=5):
    rng = np.random.default_rng(seed)
    X = (rng.random((n, p)) < 0.1).astype(float)
    z = rng.random(n) < _sig(np.log(base / (1 - base)) + b * X[:, j])
    U = rng.random(n)
    nonnull = 1 - (1 - U) ** (1 / lam) if form == "survival" else U ** (1 / lam)
    return X, np.where(z, nonnull, U), z


@pytest.mark.parametrize("form,lam", [("survival", 3.0), ("cdf", 0.3)])
def test_lehmann_beta_density_and_mstep(form, lam):
    u = np.random.default_rng(0).random(500)
    f1 = bt.LehmannBeta(lam, form)
    a, b = (1.0, lam) if form == "survival" else (lam, 1.0)
    np.testing.assert_allclose(f1.log_likelihood_nm(u, None), beta_dist.logpdf(u, a, b), rtol=1e-12)
    np.testing.assert_allclose(bt.Uniform().log_likelihood_nm(u, None), 0.0)
    # weighted M-step = the weighted MLE (closed form, then the bound)
    w = np.random.default_rng(1).random(500)
    t = np.log1p(-u) if form == "survival" else np.log(u)
    want = w.sum() / -(w * t).sum()
    want = max(want, 1.0) if form == "survival" else min(want, 1.0)
    np.testing.assert_allclose(f1.update_nm(u, None, w).lam, want, rtol=1e-12)
    with pytest.raises(ValueError):
        bt.LehmannBeta(0.5 if form == "survival" else 2.0, form)


def test_covariate_free_fit_is_the_mle():
    """The warm start must reach the mixture MLE: plain EM crawls along the pi-lam
    ridge (thousands of iterations), which twogroup's 20-step warm start does not."""
    _, u, _ = _sim("survival", np.e)
    n = u.shape[0]
    s = bt.fit_beta_twogroup_susie(np.zeros((n, 1)), u, form="survival", L=1, center=False,
                                   prior_variance=1e-8,
                                   family_state_kwargs={"estimate_prior_variance": False})
    t = np.log1p(-u)

    def nll(q):
        pi, lam = _sig(q[0]), 1 + np.exp(q[1])
        return -np.sum(np.log(1 - pi + pi * lam * np.exp((lam - 1) * t)))

    r = minimize(nll, [0.0, 0.0], method="Nelder-Mead",
                 options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 5000})
    np.testing.assert_allclose(_sig(s.family_state.intercept_value), _sig(r.x[0]), rtol=1e-4)
    np.testing.assert_allclose(s.family_state.f1.lam, 1 + np.exp(r.x[1]), rtol=1e-4)


@pytest.mark.parametrize("form,lam", [("survival", np.e), ("cdf", 0.2)])
def test_recovers_gene_set_under_the_right_form(form, lam):
    X, u, z = _sim(form, lam)
    s = bt.fit_beta_twogroup_susie(X, u, form=form, L=3, center=False)
    pip = 1 - np.prod([1 - e.alpha for e in s.single_effects], axis=0)
    assert pip[5] > 0.99
    assert 0.02 < _sig(s.family_state.intercept_value) < 0.2
    ez = np.asarray(twogroup.compute_Ez(s))
    assert ez[z].mean() > 3 * ez[~z].mean()
    if form == "cdf":
        np.testing.assert_allclose(s.family_state.f1.lam, lam, rtol=0.2)


def test_nuisance_step_is_the_collapsed_elbo_em_step():
    """Under the Gaussian offset law, the fitted f1 and b0 are stationary for the
    collapsed ELBO: f1's exponent is the closed-form weighted MLE with weights r_i =
    E[sigmoid(psi_i + llr_i)] (compute_Ez), not sigmoid(E psi_i + llr_i), and b0 solves
    sum_i (r_i - E sigmoid(psi_i)) = 0 (nullweight 1: no penalty)."""
    X, u, _ = _sim("cdf", 0.2)
    s = bt.fit_beta_twogroup_susie(X, u, form="cdf", L=3, center=False, max_iter=200)
    fs = s.family_state
    r = np.asarray(twogroup.compute_Ez(s, include_intercept_var=False))
    lam = r.sum() / -(r * np.log(u)).sum()
    np.testing.assert_allclose(fs.f1.lam, lam, rtol=1e-5)
    plug = 1 / (1 + np.exp(-(fs.intercept_value + np.asarray(s.total_message.mean)
                             + np.log(lam) + (lam - 1) * np.log(u))))
    assert np.max(np.abs(plug - r)) > 1e-3  # the plug-in weights differ here
    law = twogroup.offset_rule(s, include_intercept_var=False)
    rest = np.asarray(s.total_message.mean)
    mu = np.asarray(twogroup.expect_sigmoid(law, fs.intercept_value + rest))
    np.testing.assert_allclose(np.sum(r - mu) / len(u), 0.0, atol=1e-6)


def _sim_mixture(n=4000, p=30, seed=5, base=0.08, b=2.0, j=5):
    """Non-null p-values from a two-component BUM: half Beta(0.03, 1), half Beta(0.4, 1)."""
    rng = np.random.default_rng(seed)
    X = (rng.random((n, p)) < 0.1).astype(float)
    z = rng.random(n) < _sig(np.log(base / (1 - base)) + b * X[:, j])
    U = rng.random(n)
    a = np.where(rng.random(n) < 0.5, 0.03, 0.4)
    return X, np.where(z, U ** (1 / a), U), z


def test_beta_mixture_density_and_em_step():
    grid = (0.05, 0.3, 0.7)
    f1 = bt.BetaMixture(grid, weights=(0.2, 0.5, 0.3))
    u = np.random.default_rng(0).random(300)
    want = np.log(sum(w * beta_dist.pdf(u, a, 1) for w, a in zip(f1.weights, grid)))
    np.testing.assert_allclose(f1.log_likelihood_nm(u, None), want, rtol=1e-10)
    # one EM step: responsibility-weighted mass, normalized
    ez = np.random.default_rng(1).random(300)
    comp = np.stack([w * beta_dist.pdf(u, a, 1) for w, a in zip(f1.weights, grid)], 1)
    r = comp / comp.sum(1, keepdims=True)
    mass = (ez[:, None] * r).sum(0)
    np.testing.assert_allclose(f1.update_nm(u, None, ez).weights, mass / mass.sum(), rtol=1e-10)
    with pytest.raises(ValueError):
        bt.BetaMixture((0.5, 1.0))


def test_mixture_covariate_free_fit_is_the_mle():
    """The warm start reaches the joint (pi, weights) MLE of the covariate-free mixture
    (1 - pi) U + pi sum_k w_k Beta(a_k, 1); checked against L-BFGS on the same objective."""
    _, u, _ = _sim_mixture()
    n = u.shape[0]
    grid = bt.default_grid()
    s = bt.fit_beta_twogroup_susie(np.zeros((n, 1)), u, form="mixture", L=1, center=False,
                                   prior_variance=1e-8,
                                   family_state_kwargs={"estimate_prior_variance": False})
    a = np.asarray(grid)
    dens = a[None, :] * u[:, None] ** (a - 1)[None, :]

    def ll(pi, w):
        return np.sum(np.log(1 - pi + pi * dens @ w))

    def nll(q):
        w = np.exp(q[1:] - q[1:].max())
        return -ll(_sig(q[0]), w / w.sum())

    r = minimize(nll, np.zeros(a.size + 1), method="L-BFGS-B",
                 options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 20000})
    got = ll(_sig(s.family_state.intercept_value), np.asarray(s.family_state.f1.weights))
    assert got >= -r.fun - 1e-4


def test_mixture_recovers_gene_set_and_mixture_shape():
    X, u, z = _sim_mixture()
    s = bt.fit_beta_twogroup_susie(X, u, form="mixture", L=3, center=False)
    pip = 1 - np.prod([1 - e.alpha for e in s.single_effects], axis=0)
    assert pip[5] > 0.99
    assert 0.03 < _sig(s.family_state.intercept_value) < 0.15
    # The identified quantity is the non-null COUNT below a threshold, sum_i p_i F1(q):
    # pi and the weak tail of f1 trade off (a BUM component puts mass up to p = 1), so
    # F1 alone is not pinned, but the count of small non-null p-values is.
    f1 = s.family_state.f1
    mass = _sig(s.family_state.intercept_value + np.asarray(s.total_message.mean)).sum()
    for q in (1e-6, 1e-3, 0.05):
        fitted = mass * sum(w * q**a for w, a in zip(f1.weights, f1.grid))
        np.testing.assert_allclose(fitted, np.sum(z & (u <= q)), rtol=0.1)
