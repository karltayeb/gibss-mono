"""Cox PH via the Poisson working likelihood (Breslow profile) -- cox_poisson.

The load-bearing identity: the score of the Poisson working likelihood at the
Breslow hazard equals the score of the Cox partial likelihood, so alternating
(Breslow refresh <-> Poisson SER sweeps) targets the partial-likelihood fixed
point. Engine-level behavior is checked against the dedicated partial-likelihood
stack (`cox.py`).
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse

from gibss import cox, cox_poisson
from gibss.cox_poisson import breslow_log_cumhaz
from gibss.engine import fit_ibss
from gibss.response import GH, Poisson, Smoothed


def _sim_survival(rng, n, p, causal, beta=0.9):
    X = rng.normal(size=(n, p))
    rate = np.exp(beta * X[:, causal])
    t_event = rng.exponential(1.0 / rate)
    t_cens = rng.exponential(np.quantile(t_event, 0.7), size=n)
    time = np.minimum(t_event, t_cens)
    event = (t_event <= t_cens).astype(float)
    return X, time, event


def _naive_partial_loglik(eta, time, event):
    # Breslow-ties partial likelihood, O(n^2): risk set R(t_i) = {j: t_j >= t_i}
    risk = time[None, :] >= time[:, None]
    lse = jax.scipy.special.logsumexp(
        jnp.where(risk, eta[None, :], -jnp.inf), axis=1
    )
    return jnp.sum(event * (eta - lse))


def test_breslow_score_identity():
    # grad of the partial likelihood == delta - exp(eta + log Lambda0(t)) elementwise:
    # the Poisson working score AT the Breslow hazard IS the Cox score. Includes ties.
    rng = np.random.default_rng(0)
    n = 80
    eta = jnp.asarray(rng.normal(size=n))
    time = np.round(rng.exponential(size=n), 1)  # rounding forces ties
    event = (rng.random(n) < 0.7).astype(float)
    fixed = cox.prepare_fixed_cox_context(jnp.asarray(time), jnp.asarray(event))

    g_ref = jax.grad(_naive_partial_loglik)(eta, jnp.asarray(time), jnp.asarray(event))
    g_ours = jnp.asarray(event) - jnp.exp(eta + breslow_log_cumhaz(fixed, eta))
    np.testing.assert_allclose(np.asarray(g_ours), np.asarray(g_ref), atol=1e-10)


def test_alternation_map_equals_partial_likelihood_map():
    # the profiling identity, numerically: the fixed point of (Breslow refresh <->
    # ridge-Poisson Newton) equals cox.py's ridge partial-likelihood MAP to machine
    # precision, per feature. (The VARIANCES deliberately differ: the Poisson
    # curvature is conditional on Lambda0, the partial-likelihood curvature profiles
    # it -- conditional/profile ratio < 1; evidence is profile-likelihood-flavored.)
    rng = np.random.default_rng(0)
    n, p = 300, 6
    X, time, event = _sim_survival(rng, n, p, causal=2)
    dc = cox.prep_data(X, event_time=time, event_type=event)
    mu_cox, _, _ = cox.fit_univariate_cox_regression(dc, np.zeros(n), 1.0)

    fixed = dc.fixed_context
    delta = jnp.asarray(event)

    def profile_map(x, outer=60):
        b = 0.0
        for _ in range(outer):
            log_l0 = breslow_log_cumhaz(fixed, x * b)
            for _ in range(5):  # ridge-Poisson Newton at fixed Lambda0
                mu = jnp.exp(x * b + log_l0)
                g = jnp.sum(x * (delta - mu)) - b
                h = -jnp.sum(x * x * mu) - 1.0
                b = b - g / h
        return float(b)

    b_pois = np.array([profile_map(jnp.asarray(X[:, j])) for j in range(p)])
    np.testing.assert_allclose(b_pois, np.asarray(mu_cox), atol=1e-10)


def test_breslow_handles_censoring_before_first_event():
    # rows censored before any event have Lambda0 = 0: finite log (floored), and the
    # Poisson terms carry ~zero loglik/grad/weight there (no information, no nans).
    time = jnp.asarray([0.1, 1.0, 2.0, 3.0])
    event = jnp.asarray([0.0, 1.0, 0.0, 1.0])
    fixed = cox.prepare_fixed_cox_context(time, event)
    log_l0 = breslow_log_cumhaz(fixed, jnp.zeros(4))
    assert bool(jnp.all(jnp.isfinite(log_l0)))
    ll, g, w = Poisson().terms(jnp.zeros(4) + log_l0, event)
    assert bool(jnp.all(jnp.isfinite(ll)))
    assert abs(float(g[0])) < 1e-10 and abs(float(w[0])) < 1e-10  # pre-event row


def _pip(state, j):
    return float(max(np.asarray(e.alpha)[j] for e in state.single_effects))


def _tops(state):
    return {int(np.argmax(np.asarray(e.alpha))) for e in state.single_effects}


def test_cox_poisson_recovers_and_matches_cox_module():
    rng = np.random.default_rng(0)
    n, p, causal = 500, 10, 3
    X, time, event = _sim_survival(rng, n, p, causal)

    d = cox_poisson.prep_data(X, event_time=time, event_type=event)
    st = cox_poisson.initialize_state(d, L=2)
    fit = fit_ibss(d, st, cox_poisson.default_schedule(), max_iter=50)
    assert _pip(fit, causal) > 0.9
    assert causal in _tops(fit)

    # the dedicated partial-likelihood stack agrees on the selected features
    dc = cox.prep_data(X, event_time=time, event_type=event)
    fc = fit_ibss(dc, cox.initialize_state(dc, L=2), cox.default_schedule(), max_iter=50)
    assert causal in _tops(fc)
    assert _tops(fit) == _tops(fc)


def test_cox_poisson_effect_size_matches_cox_module():
    # posterior mean of the causal effect agrees with the partial-likelihood fit
    # (profile-likelihood vs partial-likelihood: same fixed point for the mode).
    rng = np.random.default_rng(1)
    n, p, causal = 600, 8, 2
    X, time, event = _sim_survival(rng, n, p, causal)
    d = cox_poisson.prep_data(X, event_time=time, event_type=event)
    fit = fit_ibss(d, cox_poisson.initialize_state(d, L=1),
                   cox_poisson.default_schedule(), max_iter=60)
    dc = cox.prep_data(X, event_time=time, event_type=event)
    fc = fit_ibss(dc, cox.initialize_state(dc, L=1), cox.default_schedule(), max_iter=60)
    b_pois = float((fit.single_effects[0].alpha * fit.single_effects[0].mu).sum())
    b_cox = float((fc.single_effects[0].alpha * fc.single_effects[0].mu).sum())
    np.testing.assert_allclose(b_pois, b_cox, rtol=0.05)


def test_cox_poisson_smoothed_response_recovers():
    # offset-INTEGRATED Cox: the message variance flows through Smoothed(Poisson, GH)
    # -- the capability the dedicated cox stack (mean-message only) lacks.
    rng = np.random.default_rng(0)
    n, p, causal = 500, 10, 3
    X, time, event = _sim_survival(rng, n, p, causal)
    d = cox_poisson.prep_data(X, event_time=time, event_type=event)
    st = cox_poisson.initialize_state(d, L=2, response=Smoothed(Poisson(), GH(5)))
    fit = fit_ibss(d, st, cox_poisson.default_schedule(), max_iter=50)
    assert _pip(fit, causal) > 0.9


def test_pl_read_out_closes_pip_gap():
    # the corrected schedule (default) replaces the working-Poisson per-feature
    # (var, evidence) with cox.py's partial-likelihood Laplace read-out at the mode.
    # With the engine configs MATCHED (cox.py holds prior variance fixed, so set
    # estimate_prior_variance=False here too -- the earlier ~0.18 PIP gap was mostly
    # THAT config difference, not estimator semantics), the corrected fit tracks
    # cox.py to < 1e-3 in PIP; the uncorrected (conditional-curvature) fit is ~15x
    # further away, and its variances are narrower (I_PL <= I_cond -> v_PL >= v_cond).
    rng = np.random.default_rng(4)
    n, p, causal = 500, 10, 3
    X, time, event = _sim_survival(rng, n, p, causal)
    d = cox_poisson.prep_data(X, event_time=time, event_type=event)
    kw = {"estimate_prior_variance": False}  # match cox.py's default

    corr = fit_ibss(d, cox_poisson.initialize_state(d, L=2, family_state_kwargs=kw),
                    cox_poisson.default_schedule(), max_iter=50)
    unc = fit_ibss(d, cox_poisson.initialize_state(d, L=2, family_state_kwargs=kw),
                   cox_poisson.default_schedule(baseline="shared"), max_iter=50)
    dc = cox.prep_data(X, event_time=time, event_type=event)
    ref = fit_ibss(dc, cox.initialize_state(dc, L=2), cox.default_schedule(), max_iter=50)

    def pip(f):
        return 1.0 - np.prod([1.0 - np.asarray(e.alpha) for e in f.single_effects], axis=0)

    gap_corr = np.max(np.abs(pip(corr) - pip(ref)))
    gap_unc = np.max(np.abs(pip(unc) - pip(ref)))
    assert gap_corr < 1e-4  # per-update quantities now identical to cox.py's;
    assert gap_corr < gap_unc  # residual is sweep-dynamics only (~1e-5 here)
    # variances widen under the correction (profiled >= conditional curvature-wise)
    v_corr = np.asarray(corr.single_effects[0].var)
    v_unc = np.asarray(unc.single_effects[0].var)
    assert np.all(v_corr >= v_unc - 1e-10)
    # the mode is untouched by the correction: posterior means agree tightly
    b_c = float((corr.single_effects[0].alpha * corr.single_effects[0].mu).sum())
    b_u = float((unc.single_effects[0].alpha * unc.single_effects[0].mu).sum())
    np.testing.assert_allclose(b_c, b_u, rtol=0.02)


def test_pl_curvature_matches_cox_univariate_variance():
    # kernel-level: the corrected per-feature variance equals cox.py's ridge
    # partial-likelihood Laplace variance at the same mode.
    rng = np.random.default_rng(5)
    n, p = 300, 6
    X, time, event = _sim_survival(rng, n, p, causal=2)
    dc = cox.prep_data(X, event_time=time, event_type=event)
    mu_cox, var_cox, _ = cox.fit_univariate_cox_regression(dc, np.zeros(n), 1.0)
    d = cox_poisson.prep_data(X, event_time=time, event_type=event)
    mu_pl, _, prec, _ = cox_poisson._pl_fit(d, np.zeros(n), np.asarray(mu_cox), 1.0)
    np.testing.assert_allclose(np.asarray(mu_pl), np.asarray(mu_cox), atol=1e-10)
    np.testing.assert_allclose(1.0 / np.asarray(prec), np.asarray(var_cox), atol=1e-10)


def test_baseline_axis_validated_and_profile_kernel_refused():
    # baseline is the Cox instance of the intercept-treatment axis: unknown values
    # refuse, and profiled-baseline refuses profiled kernels (the per-feature
    # baseline already absorbs any per-feature intercept).
    import pytest
    rng = np.random.default_rng(3)
    X, time, event = _sim_survival(rng, 100, 4, 1)
    with pytest.raises(ValueError, match="baseline"):
        cox_poisson.default_schedule(baseline="corrected")
    d = cox_poisson.prep_data(X, event_time=time, event_type=event)
    st = cox_poisson.initialize_state(d, L=1, family_state_kwargs={"intercept": "profiled"})
    with pytest.raises(ValueError, match="redundant"):
        fit_ibss(d, st, cox_poisson.default_schedule(), max_iter=2)
    # ...but profiled kernels are meaningful under the shared baseline
    ok = fit_ibss(d, st, cox_poisson.default_schedule(baseline="shared"), max_iter=5)
    assert np.isfinite(float(ok.single_effects[0].mu[0]))


def test_null_baseline_score_equals_logrank_numerator():
    # baseline="null": the per-feature Poisson score at b = 0 against the frozen
    # Nelson-Aalen offset equals the Cox PL score at 0 -- for a binary covariate,
    # the log-rank observed-minus-expected statistic, computed here from its
    # textbook risk-set definition.
    rng = np.random.default_rng(6)
    n = 120
    time = rng.exponential(size=n)  # continuous: no ties
    event = (rng.random(n) < 0.7).astype(float)
    x = (rng.random(n) < 0.4).astype(float)  # binary group indicator

    fixed = cox.prepare_fixed_cox_context(jnp.asarray(time), jnp.asarray(event))
    log_l0 = breslow_log_cumhaz(fixed, jnp.zeros(n))
    score = float(jnp.sum(jnp.asarray(x) * (jnp.asarray(event) - jnp.exp(log_l0))))

    # textbook log-rank numerator: sum over event times of (x_event - riskset mean)
    obs_minus_exp = 0.0
    for i in np.where(event == 1)[0]:
        risk = time >= time[i]
        obs_minus_exp += x[i] - x[risk].mean()
    np.testing.assert_allclose(score, obs_minus_exp, atol=1e-10)


def test_null_baseline_is_frozen_and_recovers():
    # baseline="null" freezes the Nelson-Aalen offset through the whole fit (score
    # analysis); selection still recovers the causal feature.
    rng = np.random.default_rng(0)
    n, p, causal = 500, 10, 3
    X, time, event = _sim_survival(rng, n, p, causal)
    d = cox_poisson.prep_data(X, event_time=time, event_type=event)
    st = cox_poisson.initialize_state(d, L=2)
    fit = fit_ibss(d, st, cox_poisson.default_schedule(baseline="null"), max_iter=30)
    assert _pip(fit, causal) > 0.9
    assert causal in _tops(fit)
    # the offset never moved off the b = 0 Nelson-Aalen baseline
    null_l0 = breslow_log_cumhaz(d.fixed, jnp.zeros(n))
    np.testing.assert_allclose(np.asarray(fit.family_state.glm_offset),
                               np.asarray(null_l0), atol=1e-12)


def _sim_sparse_survival(rng, n, p, causal, beta=1.2, density=0.25):
    # genotype-like binary design: naturally sparse, so BCOO is the honest encoding
    X = (rng.random((n, p)) < density).astype(float)
    rate = np.exp(beta * X[:, causal])
    t_event = rng.exponential(1.0 / rate)
    t_cens = rng.exponential(np.quantile(t_event, 0.7), size=n)
    time = np.minimum(t_event, t_cens)
    event = (t_event <= t_cens).astype(float)
    return X, time, event


def test_pl_read_out_sparse_matches_dense():
    # kernel-level: the BCOO read-out (support-bucket kernel) returns the same
    # per-feature (mu, dll, precision) and per-SER null as the dense sorted-column
    # kernel -- same ridge-Newton polish from the same warm start.
    rng = np.random.default_rng(7)
    n, p, causal = 300, 8, 2
    X, time, event = _sim_sparse_survival(rng, n, p, causal)
    offset = 0.3 * rng.normal(size=n)
    warm = 0.1 * rng.normal(size=p)

    dd = cox_poisson.prep_data(X, event_time=time, event_type=event, center=False)
    ds = cox_poisson.prep_data(
        jsparse.BCOO.fromdense(X), event_time=time, event_type=event
    )
    assert ds.sparse_static is not None
    mu_d, dll_d, prec_d, ll0_d = cox_poisson._pl_fit(dd, offset, warm, 1.0)
    mu_s, dll_s, prec_s, ll0_s = cox_poisson._pl_fit(ds, offset, warm, 1.0)
    np.testing.assert_allclose(np.asarray(mu_s), np.asarray(mu_d), atol=1e-8)
    np.testing.assert_allclose(np.asarray(dll_s), np.asarray(dll_d), atol=1e-8)
    np.testing.assert_allclose(np.asarray(prec_s), np.asarray(prec_d), atol=1e-8)
    np.testing.assert_allclose(float(ll0_s), float(ll0_d), atol=1e-8)


def test_pl_read_out_invariant_to_column_centering():
    # the partial likelihood is invariant to column shifts (a constant in eta
    # cancels in every risk-set ratio), so the read-out needs no centering
    # handling: implicit sparse pre-centering and dense eager pre-centering both
    # reproduce the uncentered read-out exactly.
    rng = np.random.default_rng(9)
    n, p, causal = 250, 6, 1
    X, time, event = _sim_sparse_survival(rng, n, p, causal)
    offset = 0.3 * rng.normal(size=n)
    warm = np.zeros(p)

    raw = cox_poisson.prep_data(X, event_time=time, event_type=event, center=False)
    dense_c = cox_poisson.prep_data(X, event_time=time, event_type=event, center=True)
    sparse_c = cox_poisson.prep_data(
        jsparse.BCOO.fromdense(X), event_time=time, event_type=event, center=True
    )
    out_raw = cox_poisson._pl_fit(raw, offset, warm, 1.0)
    for other in (dense_c, sparse_c):
        out = cox_poisson._pl_fit(other, offset, warm, 1.0)
        for a, b in zip(out, out_raw, strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-8)


def test_profiled_baseline_bcoo_end_to_end_matches_dense():
    # engine-level: the default (profiled-baseline) schedule accepts BCOO designs
    # and reproduces the dense fit -- selection, PIPs and effect sizes.
    rng = np.random.default_rng(8)
    n, p, causal = 400, 10, 3
    X, time, event = _sim_sparse_survival(rng, n, p, causal)

    dd = cox_poisson.prep_data(X, event_time=time, event_type=event, center=False)
    ds = cox_poisson.prep_data(
        jsparse.BCOO.fromdense(X), event_time=time, event_type=event
    )
    fd = fit_ibss(dd, cox_poisson.initialize_state(dd, L=2),
                  cox_poisson.default_schedule(), max_iter=50)
    fs = fit_ibss(ds, cox_poisson.initialize_state(ds, L=2),
                  cox_poisson.default_schedule(), max_iter=50)
    assert _pip(fs, causal) > 0.9
    assert causal in _tops(fs)
    assert _tops(fs) == _tops(fd)
    for es, ed in zip(fs.single_effects, fd.single_effects, strict=True):
        np.testing.assert_allclose(
            np.asarray(es.alpha), np.asarray(ed.alpha), atol=1e-6
        )
        np.testing.assert_allclose(np.asarray(es.mu), np.asarray(ed.mu), atol=1e-6)


def test_cox_poisson_no_shared_intercept():
    # Lambda0 absorbs the baseline: estimate_intercept defaults off and stays 0.
    rng = np.random.default_rng(2)
    X, time, event = _sim_survival(rng, 200, 5, 1)
    d = cox_poisson.prep_data(X, event_time=time, event_type=event)
    st = cox_poisson.initialize_state(d, L=1)
    assert st.family_state.estimate_intercept is False
    fit = fit_ibss(d, st, cox_poisson.default_schedule(), max_iter=20)
    assert fit.family_state.intercept_value == 0.0


def _survival_with_covariates(seed=1, n=800, p=10):
    rng = np.random.default_rng(seed)
    X = (rng.random((n, p)) < 0.2).astype(float)
    Z = rng.standard_normal((n, 2))
    eta = 0.8 * X[:, 3] + Z @ np.array([0.5, -0.4])
    t = rng.exponential(1 / np.exp(eta))
    c = rng.exponential(2.0, n)
    return X, Z, np.minimum(t, c), (t <= c).astype(float)


def _partial_likelihood_mle(W, time, event):
    from scipy.optimize import minimize

    o = np.argsort(-time)  # descending: each risk set is a prefix (no ties)

    def neg(beta):
        e = (W @ beta)[o]
        return -np.sum(event[o] * (e - np.logaddexp.accumulate(e)))

    return minimize(neg, np.zeros(W.shape[1]), method="BFGS", options={"gtol": 1e-10}).x


def test_covariates_and_blocks_land_on_the_partial_likelihood_mle():
    """Cox-Poisson profiles Lambda0 by the Breslow M-step against the whole predictor
    psi = X b + Z gamma (+ blocks). With one effect on a flat-ish prior and the point law,
    its fixed point is the partial-likelihood MLE of (b, gamma) -- whether Z enters as
    fixed covariates or as a covariate block. (A Breslow step that saw only X b shrank
    gamma ~9% toward 0: Lambda0 absorbed the part of psi it could not see.)"""
    from gibss.covariate_blocks import CovariateBlock

    X, Z, time, event = _survival_with_covariates()
    pl = _partial_likelihood_mle(np.column_stack([X[:, 3], Z]), time, event)
    common = dict(event_time=time, event_type=event, L=1, estimate_prior_variance=False,
                  prior_variance=100.0, max_iter=100, tol=1e-8)
    for kw in ({"covariates": Z},
               {"covariate_blocks": [CovariateBlock(Z, "z", prior_variance=1e6)]}):
        st = cox_poisson.fit_cox_susie(X, **kw, **common)
        fs = st.family_state
        eta_z = fs.covariate_blocks[0].eta if fs.covariate_blocks else fs.covariate_eta
        gamma = np.linalg.lstsq(Z, np.asarray(eta_z), rcond=None)[0]
        e = st.single_effects[0]
        j = int(np.argmax(e.alpha))
        assert st.converged and j == 3
        np.testing.assert_allclose([float(e.mu[j]), *gamma], pl, atol=2e-4)


def test_breslow_uses_the_offset_law():
    """Under a Gaussian offset (GH) the Breslow step profiles against
    E_q[e^psi] = e^{E psi + ov/2}: the same fixed point as the point law up to the
    posterior spread, and a covariate block agrees with fixed covariates there too."""
    from gibss.covariate_blocks import CovariateBlock

    X, Z, time, event = _survival_with_covariates()
    common = dict(event_time=time, event_type=event, L=1, estimate_prior_variance=False,
                  prior_variance=100.0, max_iter=100, tol=1e-8, offset_integration="gh")
    a = cox_poisson.fit_cox_susie(X, covariates=Z, **common)
    b = cox_poisson.fit_cox_susie(
        X, covariate_blocks=[CovariateBlock(Z, "z", prior_variance=1e6)], **common)
    from gibss import glm

    ov = np.asarray(glm._offset_var(a))
    assert ov.min() > 0  # the posterior spread is in the Breslow input
    np.testing.assert_allclose(b.family_state.covariate_blocks[0].eta,
                               a.family_state.covariate_eta, atol=5e-3)
    np.testing.assert_allclose(b.pip, a.pip, atol=1e-6)


def test_covariates_spanning_the_intercept_are_refused():
    """The baseline absorbs any constant in psi: a design spanning the ones vector (a
    constant column, or every level of a factor) is refused, as covariates or as a block."""
    import pytest

    from gibss.covariate_blocks import CovariateBlock

    X, Z, time, event = _survival_with_covariates(n=200)
    levels = np.column_stack([Z[:, 0] > 0, Z[:, 0] <= 0]).astype(float)
    for bad in (np.column_stack([np.ones(200), Z]), levels):
        with pytest.raises(ValueError, match="spans the intercept"):
            cox_poisson.fit_cox_susie(X, event_time=time, event_type=event, L=1, covariates=bad)
        with pytest.raises(ValueError, match="spans the intercept"):
            cox_poisson.fit_cox_susie(X, event_time=time, event_type=event, L=1,
                                      covariate_blocks=[CovariateBlock(bad, "bad")])
