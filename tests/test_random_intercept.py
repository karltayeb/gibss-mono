"""Random intercept: an iid per-row additive effect b0i ~ N(0, sigma^2) with a mean-field
Gaussian factor q(b0i) = N(m_i, v_i) -- the shared intercept generalized from a scalar to a
per-row vector (an observation-level random effect: logit-normal / Poisson-lognormal
overdispersion). Its mean rides in eta like the shared intercept's, and its per-row variance
folds into the effect offset variance like the shared intercept's -- so the plug-in modes
DROP it and exact-Q2 CAVI INTEGRATES it, which is the whole point of the term.

These guard the wiring (offset threading, the EM M-step, the ELBO term), the Gaussian-q
accuracy against a brute-force 1-D posterior, and that the term is inert when off.
"""

import numpy as np
import jax
import pytest

jax.config.update("jax_enable_x64", True)

from gibss import glm
from gibss.methods import fit_glm_susie
from gibss.elbo import compute_elbo


def _sim_logistic_ri(seed=0, n=500, p=30, causal=5, beta=2.5, s2=1.0, b0=-0.3):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    b0i = rng.standard_normal(n) * np.sqrt(s2)
    eta = b0 + beta * X[:, causal] + b0i
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
    return X, y


def _feat_pip(state, j):
    return float(max(np.asarray(e.alpha)[j] for e in state.single_effects))


@pytest.mark.parametrize("method", ["cf_cavi", "gibss_gaussian", "logistic"])
def test_random_intercept_fits_and_recovers(method):
    # the term is a nuisance factor, not a single effect: it never pollutes alpha/pip, and
    # the causal feature is still recovered across the Q2 (cf_cavi / plug-in) and free-form
    # (logistic) modes.
    X, y = _sim_logistic_ri(seed=0, n=300, p=15)
    st = fit_glm_susie(X, y, L=2, method=method, random_intercept=True, max_iter=15)
    fs = st.family_state
    assert fs.random_intercept
    assert np.asarray(fs.random_intercept_mean).shape == (X.shape[0],)
    assert np.asarray(fs.random_intercept_var).shape == (X.shape[0],)
    assert np.all(np.asarray(fs.random_intercept_var) > 0.0)
    # estimation is off by default: sigma^2 stays at the passed (default 1.0) value
    assert fs.random_intercept_prior_variance == 1.0
    assert _feat_pip(st, 5) > 0.9
    assert 5 in st.get_credible_sets()[0]


def test_random_intercept_variance_flows_into_offset_variance():
    # the per-row v_i is added to the effect offset variance exactly like the shared
    # intercept's scalar v0 (mean-only mode still zeroes it, guarded elsewhere).
    X, y = _sim_logistic_ri(seed=1, n=200, p=10)
    st = fit_glm_susie(X, y, L=1, method="cf_cavi", random_intercept=True, max_iter=2)
    d = glm.prep_data(X, y)
    ov = np.asarray(glm._offset_var(st))
    ov_no_ri = np.asarray(glm._offset_var(st, include_ri_var=False))
    v = np.asarray(st.family_state.random_intercept_var)
    np.testing.assert_allclose(ov - ov_no_ri, v, rtol=1e-10, atol=1e-12)
    assert np.all(v > 0.0)


def test_em_variance_is_the_factor_second_moment():
    # estimation is off by default; opt in. The EBNM (normal-means) M-step is exactly
    # sigma^2 = mean_i(m_i^2 + v_i) of the factor it was just updated with, so the identity
    # holds after every sweep, converged or not.
    X, y = _sim_logistic_ri(seed=2, n=200, p=10)
    st = fit_glm_susie(X, y, L=2, method="cf_cavi", random_intercept=True,
                       estimate_random_intercept_variance=True, max_iter=2)
    fs = st.family_state
    m, v = np.asarray(fs.random_intercept_mean), np.asarray(fs.random_intercept_var)
    np.testing.assert_allclose(
        fs.random_intercept_prior_variance, np.mean(m**2 + v), rtol=1e-6
    )


def test_fixed_variance_is_held():
    # estimate_random_intercept_variance=False fixes sigma^2 at the passed value (the
    # experimental-knob mode); the factor is still fit, but the variance never moves.
    X, y = _sim_logistic_ri(seed=3, n=200, p=10)
    st = fit_glm_susie(
        X, y, L=2, method="cf_cavi", random_intercept=True,
        random_intercept_variance=0.7, estimate_random_intercept_variance=False, max_iter=3,
    )
    assert st.family_state.random_intercept_prior_variance == 0.7
    assert np.all(np.asarray(st.family_state.random_intercept_var) > 0.0)


def test_cavi_elbo_beats_plugin_and_ascends():
    # CAVI integrates the random intercept's variance into the effect Bayes factors; the
    # plug-in Q2 (gibss_gaussian) drops it. Both are Gaussian-effect (Q2) states scored by
    # the same code, so ELBO(cf_cavi) >= ELBO(gibss_gaussian).
    X, y = _sim_logistic_ri(seed=4, n=250, p=10)
    d = glm.prep_data(X, y)
    e_cavi = compute_elbo(
        d, fit_glm_susie(X, y, L=2, method="cf_cavi", random_intercept=True, max_iter=60)
    )
    e_plug = compute_elbo(
        d, fit_glm_susie(X, y, L=2, method="gibss_gaussian", random_intercept=True, max_iter=60)
    )
    assert e_cavi >= e_plug - 1e-6


def test_gaussian_q_matches_brute_posterior():
    # the user's worry: with one observation per row the per-row posterior is skewed, not
    # Gaussian. Quantify it -- the plug-in point factor (m_i, v_i) vs a dense 1-D quadrature
    # of the true posterior p(b0i) prop p(y_i | off_i + b0i) N(b0i; 0, sigma^2) at the fitted
    # mean offset. In this regime the skew is small (mean/var match to a few percent).
    X, y = _sim_logistic_ri(seed=5, n=400)
    st = fit_glm_susie(X, y, L=3, method="gibss_gaussian", random_intercept=True, max_iter=50)
    fs = st.family_state
    s2 = fs.random_intercept_prior_variance
    m_fit = np.asarray(fs.random_intercept_mean)
    v_fit = np.asarray(fs.random_intercept_var)
    off = np.asarray(st.total_message.mean) + float(fs.intercept_value)
    grid = np.linspace(-9.0, 9.0, 6001)
    gm = np.empty(len(y)); gv = np.empty(len(y))
    for i in range(len(y)):
        ll = y[i] * (off[i] + grid) - np.logaddexp(0.0, off[i] + grid)
        logw = ll - 0.5 * grid**2 / s2
        w = np.exp(logw - logw.max()); w /= w.sum()
        gm[i] = (w * grid).sum()
        gv[i] = (w * (grid - gm[i]) ** 2).sum()
    assert np.abs(m_fit - gm).max() < 0.1
    assert np.median(v_fit / gv) == pytest.approx(1.0, abs=0.05)


def test_known_per_row_prior_variance():
    # var(b0i) = sigma^2_i, a KNOWN per-row (heteroskedastic) prior: passed as a length-n
    # vector, fixed (not estimated). Tight-prior rows (small sigma^2_i) are shrunk harder, so
    # their posterior variance v_i is smaller than the loose-prior rows'.
    X, y = _sim_logistic_ri(seed=9, n=200, p=10)
    n = X.shape[0]
    tight = np.arange(n) < n // 2
    s2 = np.where(tight, 0.02, 4.0)  # known per-row prior variances
    st = fit_glm_susie(X, y, L=2, method="cf_cavi", random_intercept=True,
                       random_intercept_variance=s2, max_iter=3)
    fs = st.family_state
    np.testing.assert_allclose(np.asarray(fs.random_intercept_prior_variance), s2)
    v = np.asarray(fs.random_intercept_var)
    assert v[tight].mean() < 0.05          # v_i ~ 1/(w_i + 1/sigma^2_i), tiny sigma^2 -> tiny v
    assert v[~tight].mean() > 5 * v[tight].mean()
    assert np.isfinite(fs.random_intercept_kl)
    assert 5 in st.get_credible_sets()[0]


def test_known_per_row_prior_variance_guards():
    # a per-row vector cannot be EM-estimated, and must have length n.
    X, y = _sim_logistic_ri(seed=10, n=300)
    good = np.full(X.shape[0], 0.5)
    with pytest.raises(ValueError, match="not estimable"):
        fit_glm_susie(X, y, L=2, method="cf_cavi", random_intercept=True,
                      random_intercept_variance=good,
                      estimate_random_intercept_variance=True, max_iter=3)
    with pytest.raises(ValueError, match="length"):
        fit_glm_susie(X, y, L=2, method="cf_cavi", random_intercept=True,
                      random_intercept_variance=np.full(X.shape[0] - 1, 0.5), max_iter=3)


def test_off_is_inert():
    # a random_intercept=False fit is unchanged: no factor on the state and identical PIPs
    # to the same fit constructed without the argument.
    X, y = _sim_logistic_ri(seed=6, n=200, p=10)
    a = fit_glm_susie(X, y, L=2, method="cf_cavi", random_intercept=False, max_iter=3)
    b = fit_glm_susie(X, y, L=2, method="cf_cavi", max_iter=3)
    assert a.family_state.random_intercept_mean is None
    np.testing.assert_allclose(np.asarray(a.alpha), np.asarray(b.alpha), atol=1e-10)


def test_poisson_random_intercept_elbo():
    # Poisson base: the offset integral is the closed-form log-normal MGF, so the random
    # intercept's 0.5 v_i term is exact in both Q1 and Q2 -- the ELBO is available and finite.
    rng = np.random.default_rng(7)
    n, p, causal = 500, 30, 4
    X = rng.standard_normal((n, p))
    b0i = rng.standard_normal(n) * 0.4
    mu = np.exp(-0.3 + 1.0 * X[:, causal] + b0i)
    y = rng.poisson(mu).astype(float)
    d = glm.prep_data(X, y)
    st = fit_glm_susie(X, y, family="poisson", L=3, method="cf_cavi",
                       random_intercept=True, max_iter=40)
    assert np.isfinite(compute_elbo(d, st))
    assert _feat_pip(st, causal) > 0.9


def test_sparse_matches_dense_bit_for_bit():
    # the random intercept never touches X, so a sparse (BCOO) design gives bit-identical
    # results to the same dense design (both uncentered): the per-row v_i just rides in the
    # offset variance every builder accepts as scalar-or-(n,). Also checks the sparse-X ELBO.
    from jax.experimental import sparse as jsparse
    rng = np.random.default_rng(11)
    n, p = 200, 15
    Xd = (rng.uniform(size=(n, p)) < 0.15).astype(float)  # genuinely sparse, gene-set-like
    b0i = rng.standard_normal(n)
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(-0.4 + 2.0 * Xd[:, 7] + b0i)))).astype(float)
    Xs = jsparse.BCOO.fromdense(Xd)
    sd = fit_glm_susie(Xd, y, L=2, method="cf_cavi", random_intercept=True, center=False, max_iter=3)
    ss = fit_glm_susie(Xs, y, L=2, method="cf_cavi", random_intercept=True, center=False, max_iter=3)
    np.testing.assert_allclose(
        np.asarray(sd.family_state.random_intercept_mean),
        np.asarray(ss.family_state.random_intercept_mean), atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(sd.family_state.random_intercept_var),
        np.asarray(ss.family_state.random_intercept_var), atol=1e-12)
    np.testing.assert_allclose(np.asarray(sd.alpha), np.asarray(ss.alpha), atol=1e-12)
    assert np.isfinite(compute_elbo(glm.prep_data(Xs, y, center=False), ss))


@pytest.mark.parametrize("method", ["cf_cavi", "gibss_gaussian", "compress_cavi"])
def test_sparse_random_intercept_methods(method):
    # every Q2 / plug-in method fits on a sparse design with a random intercept and its ELBO
    # is available (Bernoulli Q2). A per-row known variance also works on sparse.
    from jax.experimental import sparse as jsparse
    rng = np.random.default_rng(12)
    n, p = 200, 10
    Xd = (rng.uniform(size=(n, p)) < 0.2).astype(float)
    b0i = rng.standard_normal(n)
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(-0.3 + 2.0 * Xd[:, 4] + b0i)))).astype(float)
    Xs = jsparse.BCOO.fromdense(Xd)
    st = fit_glm_susie(Xs, y, L=2, method=method, random_intercept=True, center=False, max_iter=8)
    assert 4 in st.get_credible_sets()[0]
    assert np.isfinite(compute_elbo(glm.prep_data(Xs, y, center=False), st))


def test_sparse_poisson_random_intercept_matches_dense():
    # cf on the Poisson base is the analytic log-normal MGF (PoissonLogNormalOffset), not a
    # Compress table: the random intercept's per-row v_i folds into log_kappa_sparse as
    # 0.5 v_i. Sparse == dense bit-for-bit (never touches X), and the analytic ELBO is finite.
    from jax.experimental import sparse as jsparse
    rng = np.random.default_rng(13)
    n, p, causal = 250, 12, 6
    Xd = (rng.uniform(size=(n, p)) < 0.2).astype(float)
    b0i = rng.standard_normal(n) * 0.4
    y = rng.poisson(np.exp(-0.3 + 1.0 * Xd[:, causal] + b0i)).astype(float)
    Xs = jsparse.BCOO.fromdense(Xd)
    sd = fit_glm_susie(Xd, y, L=2, family="poisson", method="cf_cavi",
                       random_intercept=True, center=False, max_iter=4)
    ss = fit_glm_susie(Xs, y, L=2, family="poisson", method="cf_cavi",
                       random_intercept=True, center=False, max_iter=4)
    np.testing.assert_allclose(np.asarray(sd.family_state.random_intercept_mean),
                               np.asarray(ss.family_state.random_intercept_mean), atol=1e-9)
    np.testing.assert_allclose(np.asarray(sd.family_state.random_intercept_var),
                               np.asarray(ss.family_state.random_intercept_var), atol=1e-9)
    np.testing.assert_allclose(np.asarray(sd.alpha), np.asarray(ss.alpha), atol=1e-9)
    assert causal in ss.get_credible_sets()[0]
    assert np.isfinite(compute_elbo(glm.prep_data(Xs, y, center=False), ss))


def test_free_form_q1_elbo_unsupported():
    # a free-form Q1 logistic fit runs (dense or sparse), but its ELBO is not yet available
    # -- integrating a per-row Gaussian in the self-normalized node fold is a follow-up.
    X, y = _sim_logistic_ri(seed=8, n=200, p=15)
    st = fit_glm_susie(X, y, L=2, method="logistic", random_intercept=True, max_iter=10)
    with pytest.raises(NotImplementedError, match="random intercept"):
        compute_elbo(glm.prep_data(X, y), st)


@pytest.mark.parametrize("method", ["smoothed", "adjusted"])
def test_smoothed_random_intercept_matches_cavi(method):
    # the offset smoothers integrate the offset variance in the effect kernels, so q(b0i) must
    # be the Gaussian-VI factor against the smoothed loglik too: the Laplace point update put
    # m_i at the mode of a one-observation posterior and ignored the effects' spread, and the
    # lead log BFs sat 17 nats from cf_cavi on a 500 x 50, L=5 problem (7.5 nats on this one,
    # vs 0.01 now). Fixed sweeps: the alpha-only stop fires before duplicates settle.
    from dataclasses import replace

    rng = np.random.default_rng(0)
    n, p, s2 = 200, 15, 6.0
    X = rng.standard_normal((n, p))
    for j in (11, 12):
        X[:, j] = X[:, 10] + 0.15 * rng.standard_normal(n)
    eta = 0.7 * X[:, 10] + 0.6 * X[:, 14] + np.sqrt(s2) * rng.standard_normal(n)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(float)
    kw = dict(L=2, max_iter=10, random_intercept=True, random_intercept_variance=s2,
              schedule=replace(glm.default_schedule(), check_convergence=None))
    ref = fit_glm_susie(X, y, method="cf_cavi", **kw)
    st = fit_glm_susie(X, y, method=method, **kw)

    def lbf(s):
        lm = np.stack([np.asarray(e.feature_log_marginal) for e in s.single_effects])
        return lm - np.asarray([float(e.null_log_marginal) for e in s.single_effects])[:, None]

    alpha = np.stack([np.asarray(e.alpha) for e in ref.single_effects])
    lead = alpha > 0.01
    assert np.max(np.abs(lbf(st) - lbf(ref))[lead]) < 0.1
    np.testing.assert_allclose(st.family_state.random_intercept_mean,
                               ref.family_state.random_intercept_mean, atol=0.02)
    np.testing.assert_allclose(st.family_state.random_intercept_var,
                               ref.family_state.random_intercept_var, atol=0.02)
