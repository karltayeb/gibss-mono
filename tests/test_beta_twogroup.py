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
    s = bt.fit_beta_twogroup_susie(np.zeros((n, 1)), u, L=1, center=False,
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
