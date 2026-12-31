"""The reworked two-group family: marginalized z, first-class on glm machinery.

Covers the full engine loop (recovery, null calibration, dense/sparse parity),
the documented approximation seams (plug-in vs GH-averaged Ez, the EM-interior
intercept and its degeneracy guard, the covariate-free EB warm start), and the
constructor validation that replaces the old wrapper's implicit conventions.
"""

import jax
import numpy as np
import pytest
from jax.experimental import sparse

from gibss import twogroup as TG
from gibss.cf_spectral import CharFnSpectral
from gibss.distributions import Normal, NormalMixture, PointMass
from gibss.response import GH, Smoothed, TwoGroupMarginal

CAUSAL = 3


def _sim(seed, n=400, p=10, b0=-1.0, beta=2.0, f1_sd=2.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    logit = b0 + beta * X[:, CAUSAL]
    z = rng.binomial(1, 1 / (1 + np.exp(-logit)), n)
    se = np.ones(n)
    bhat = z * rng.normal(0, f1_sd, n) + rng.normal(0, se)
    return X, bhat, se


def _null_sim(seed, n=400, p=10, b0=-1.0, f1_sd=2.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    z = rng.binomial(1, 1 / (1 + np.exp(-b0)), n)  # no X dependence
    se = np.ones(n)
    bhat = z * rng.normal(0, f1_sd, n) + rng.normal(0, se)
    return X, bhat, se


def _fit(X, bhat, se, **kw):
    kw.setdefault("f0", PointMass())
    kw.setdefault("f1", Normal(scale=2.0, estimate_scale=True))
    kw.setdefault("L", 2)
    kw.setdefault("max_iter", 50)
    return TG.fit(X, bhat, se, **kw)


def _feat_pip(state, j):
    return float(max(np.asarray(e.alpha)[j] for e in state.single_effects))


def _tops(state):
    return {int(np.argmax(np.asarray(e.alpha))) for e in state.single_effects}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_recovers_enrichment(seed):
    X, bhat, se = _sim(seed)
    st = _fit(X, bhat, se)
    assert _feat_pip(st, CAUSAL) > 0.9
    assert CAUSAL in _tops(st)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_intercept_stays_interior(seed):
    # Degeneracy guard: the marginal's b0-alone objective is maximized at
    # b0 -> +inf; the after-effects EM update must stay at the interior value.
    X, bhat, se = _sim(seed)
    st = _fit(X, bhat, se)
    b0 = float(st.family_state.intercept_value)
    assert np.isfinite(b0) and abs(b0) < 5.0
    assert float(st.family_state.intercept_var) > 0.0


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_null_calibration(seed):
    # No feature drives enrichment: the SER must stay diffuse -- no confident
    # false discovery, credible sets stay broad.
    X, bhat, se = _null_sim(100 + seed)
    st = _fit(X, bhat, se)
    maxpip = max(float(np.asarray(e.alpha).max()) for e in st.single_effects)
    assert maxpip < 0.9
    assert all(len(e.get_cs(0.95)) > 2 for e in st.single_effects)


def test_normal_mixture_f1():
    # the f0/f1 seam is any distribution with log_likelihood_nm/update_nm
    X, bhat, se = _sim(0)
    f1 = NormalMixture(
        weights=np.array([1 / 3, 1 / 3, 1 / 3]), locs=np.zeros(3),
        scales=np.array([0.5, 2.0, 4.0]), estimate_weights=True,
    )
    st = _fit(X, bhat, se, f1=f1, max_iter=6)
    assert _feat_pip(st, CAUSAL) > 0.9


def test_default_f1_is_ash_scale_mixture():
    # f1=None picks the ash data-driven grid (zero-mean scale mixture), estimates
    # its weights, and still recovers the enrichment feature.
    from gibss.distributions import autoselect_scales

    X, bhat, se = _sim(0)
    st = TG.fit(X, bhat, se, L=2, max_iter=6)  # no f1 -> ash default
    f1 = st.family_state.f1
    assert isinstance(f1, NormalMixture)
    np.testing.assert_allclose(np.asarray(f1.locs), 0.0)
    # grid matches autoselect_scales on the same data (weights move, scales fixed)
    np.testing.assert_allclose(
        np.sort(np.asarray(f1.scales)), autoselect_scales(bhat, se), rtol=1e-10
    )
    assert _feat_pip(st, CAUSAL) > 0.9


def _sparse_sim(binary, shift=0.0):
    rng = np.random.default_rng(0)
    n, p = 400, 10
    vals = np.ones((n, p)) if binary else rng.normal(size=(n, p)) + shift
    Xd = vals * (rng.random((n, p)) < 0.4)
    z = rng.binomial(1, 1 / (1 + np.exp(-(-1.0 + 2.0 * Xd[:, CAUSAL]))), n)
    se = np.ones(n)
    bhat = z * rng.normal(0, 2.0, n) + rng.normal(0, se)
    return Xd, sparse.BCOO.fromdense(jax.numpy.asarray(Xd)), bhat, se


# The spectral default on 0/1 membership (the exact two-level collapse) and on continuous
# values (the Chebyshev collapse, dense or BCOO); and the GH-smoothed quad kernel.
_LAYOUTS = [(True, None), (False, None), (False, lambda: Smoothed(TwoGroupMarginal(), GH(7)))]


@pytest.mark.parametrize("binary,response", _LAYOUTS)
def test_dense_sparse_parity(binary, response):
    # full engine loop agrees on dense vs BCOO designs. center=False on both:
    # the default pre-centers dense X but not BCOO (inherited glm limitation),
    # which is a different model, not a layout difference.
    Xd, Xs, bhat, se = _sparse_sim(binary)
    kw = {} if response is None else {"response": response()}
    ad = _fit(Xd, bhat, se, center=False, **kw).alpha
    kw = {} if response is None else {"response": response()}
    asp = _fit(Xs, bhat, se, center=False, **kw).alpha
    np.testing.assert_allclose(np.asarray(ad), np.asarray(asp), atol=1e-8)


@pytest.mark.parametrize("binary,response", _LAYOUTS)
def test_dense_sparse_centered_parity(binary, response):
    # center=True: dense (eager centering) vs BCOO (implicit centering) agree. Two-group
    # has no profiled intercept (degenerate), so this is its only intercept-decoupling
    # route on sparse.
    Xd, Xs, bhat, se = _sparse_sim(binary, shift=2.0)  # off-center when continuous
    kw = {} if response is None else {"response": response()}
    ad = _fit(Xd, bhat, se, center=True, **kw)
    kw = {} if response is None else {"response": response()}
    asp = _fit(Xs, bhat, se, center=True, **kw)
    assert CAUSAL in _tops(ad)
    np.testing.assert_allclose(np.asarray(ad.alpha), np.asarray(asp.alpha), atol=1e-5)


def test_compute_elbo_matches_enumeration_and_rises():
    """`compute_elbo` is the collapsed ELBO under the exact mixture law with q(b0) =
    N(m0, v0) integrated: on a tiny problem it matches the enumerated product mixture (z
    summed out, each component's Gaussian, b0's spread included, integrated by a fine
    trapezoid rule), plus the nullweight penalty's expectation under q(b0) and minus
    KL(q(b0) || N(0, tau)); along a fit it never decreases."""
    import itertools

    rng = np.random.default_rng(3)
    n, p = 60, 4
    X = (rng.random((n, p)) < 0.3).astype(float)
    z = rng.random(n) < 1 / (1 + np.exp(-(-1.5 + 2.0 * X[:, 1])))
    bhat = np.where(z, rng.normal(0, 3, n), 0) + rng.normal(size=n)
    se = np.ones(n)
    kw = {"f0": PointMass(), "f1": Normal(scale=3.0, estimate_scale=True), "L": 2,
              "response": Smoothed(TwoGroupMarginal(), CharFnSpectral(offset_law="mixture")),
              "nullweight": 3.0}
    st = _fit(X, bhat, se, max_iter=5, **kw)
    data = TG.prep_data(X, bhat=bhat, se=se)
    br = TG.compute_elbo(data, st, return_breakdown=True)
    fs = st.family_state
    m0, v0, tau = fs.intercept_value, fs.intercept_var, fs.intercept_prior_variance
    assert v0 > 0 and tau == 9.0
    Xt, llr = np.asarray(data.X), np.asarray(fs.llr)
    eta0 = m0 + np.asarray(fs.glm_offset)
    t = np.linspace(-14.0, 14.0, 4001)
    w_t = np.exp(-t**2) * (t[1] - t[0]) / np.sqrt(np.pi)
    marginal = 0.0
    for combo in itertools.product(range(p), repeat=2):
        w, m, v = 1.0, eta0 + np.zeros(n), np.full(n, v0)
        for e, j in zip(st.single_effects, combo):
            w *= float(e.alpha[j])
            m = m + Xt[:, j] * float(e.mu[j])
            v = v + Xt[:, j] ** 2 * float(e.var[j])
        q = m[:, None] + np.sqrt(2 * v)[:, None] * t
        marginal += w * ((np.logaddexp(0, q + llr[:, None]) - np.logaddexp(0, q)) @ w_t).sum()
    base = float(np.sum(fs.f0.log_likelihood_nm(bhat, se)))
    kl = sum(float(e.kl) for e in st.single_effects)
    b = m0 + np.sqrt(2 * v0) * t
    penalty = 2.0 * (-np.logaddexp(0, b) @ w_t)  # (nullweight - 1) E log sigmoid(-b0)
    kl0 = 0.5 * (np.log(tau / v0) + (v0 + m0**2) / tau - 1.0)
    np.testing.assert_allclose(br.elbo, marginal + base - kl + penalty - kl0, atol=1e-9)
    trace = [TG.compute_elbo(data, _fit(X, bhat, se, max_iter=k, **kw)) for k in range(1, 7)]
    assert np.all(np.diff(trace) > -1e-9)


def test_exact_offset_law_fit_agrees_with_gaussian_offset():
    """offset_law="mixture": CAVI in Q2 for the effects, and the f0/f1 / intercept E-step
    under the same exact law (the CF of every effect's mixture). Close to GO on this
    problem, as expected; compute_Ez needs the data to build the CF."""
    X, bhat, se = _sim(0)
    fits = {law: _fit(X, bhat, se, L=3, response=Smoothed(
                TwoGroupMarginal(), CharFnSpectral(offset_law=law)))
            for law in ("gaussian", "mixture")}
    go, ex = fits["gaussian"], fits["mixture"]
    assert _feat_pip(ex, CAUSAL) > 0.99
    assert abs(ex.family_state.intercept_value - go.family_state.intercept_value) < 0.01
    assert abs(ex.family_state.f1.scale - go.family_state.f1.scale) < 0.01
    np.testing.assert_allclose(np.asarray(ex.alpha), np.asarray(go.alpha), atol=0.02)
    with pytest.raises(ValueError, match="data="):
        TG.compute_Ez(ex)
    data = TG.prep_data(X, bhat=bhat, se=se)
    ez = np.asarray(TG.compute_Ez(ex, data=data))
    assert np.all((ez > 0) & (ez < 1))
    np.testing.assert_allclose(ez, np.asarray(TG.compute_Ez(go)), atol=0.02)


def test_smoothed_response_recovers():
    # LOO-message offset integration through the ordinary Smoothed seam (GH is
    # the only valid smoother for this family; see module docstring).
    X, bhat, se = _sim(0)
    st = _fit(X, bhat, se, response=Smoothed(TwoGroupMarginal(), GH(7)))
    assert _feat_pip(st, CAUSAL) > 0.9
    assert np.isfinite(float(st.family_state.intercept_value))


@pytest.mark.parametrize("response", [
    TwoGroupMarginal, lambda: Smoothed(TwoGroupMarginal(), CharFnSpectral(offset_law="point")),
])
def test_compute_Ez_plugin_formula(response):
    # unsmoothed, or the spectral point law: Ez must be exactly sigmoid(b0 + message + llr)
    X, bhat, se = _sim(0)
    data = TG.prep_data(X, bhat=bhat, se=se)
    st = TG.initialize_state(data, L=2, response=response())
    ez = np.asarray(TG.compute_Ez(st))
    fs = st.family_state
    expected = 1 / (1 + np.exp(-(fs.intercept_value + np.asarray(fs.llr))))
    np.testing.assert_allclose(ez, expected, atol=1e-12)
    assert ez.min() >= 0.0 and ez.max() <= 1.0


def test_default_is_spectral_gaussian_offset():
    # the default effect update is the spectral CF kernel under the Gaussian offset law
    # (gIBSS-GO): Ez averages sigmoid over the offset variance, so it differs from the
    # plug-in once there is any (here the intercept's v0)
    X, bhat, se = _sim(0)
    st = TG.initialize_state(TG.prep_data(X, bhat=bhat, se=se), L=2)
    sm = st.family_state.response.smoother
    assert isinstance(sm, CharFnSpectral) and sm.offset_law == "gaussian"
    fs = st.family_state
    plug = 1 / (1 + np.exp(-(fs.intercept_value + np.asarray(fs.llr))))
    assert fs.intercept_var > 0
    assert np.max(np.abs(np.asarray(TG.compute_Ez(st)) - plug)) > 1e-6
    np.testing.assert_allclose(TG.compute_Ez(st, include_intercept_var=False), plug, atol=1e-12)


def test_init_em_is_covariate_free_two_group():
    # the warm start solves the no-covariate two-group EB problem: at its fixed
    # point b0 = logit(mean Ez) and f1's scale has moved off its init
    X, bhat, se = _sim(0)
    data = TG.prep_data(X, bhat=bhat, se=se)
    st = TG.initialize_state(
        data, L=2, f1=Normal(scale=1.0, estimate_scale=True),
        family_state_kwargs={"init_em_iters": 200},
    )
    fs = st.family_state
    # the init E-step is the plug-in at b0 (no effects; the intercept's own variance
    # stays out, mean-field)
    ez = np.asarray(TG.compute_Ez(st, include_intercept_var=False))
    b0_expected = np.log(ez.mean()) - np.log1p(-ez.mean())
    np.testing.assert_allclose(float(fs.intercept_value), b0_expected, atol=1e-3)
    assert abs(fs.f1.scale - 1.0) > 0.1  # scale actually estimated


def test_nullweight_biases_toward_null():
    # ashr-style conservative pi0: nullweight > 1 adds null pseudo-counts to the
    # base-rate estimate, lowering the intercept and the mean enrichment.
    X, bhat, se = _sim(0)
    liberal = _fit(X, bhat, se, nullweight=1.0, max_iter=6)
    conservative = _fit(X, bhat, se, nullweight=200.0, max_iter=6)
    assert (conservative.family_state.intercept_value
            < liberal.family_state.intercept_value)
    assert (np.asarray(TG.compute_Ez(conservative)).mean()
            < np.asarray(TG.compute_Ez(liberal)).mean())


def test_nullweight_one_is_plain_em():
    # nullweight=1 (penalty 0) must reproduce the un-penalized base rate exactly:
    # at the covariate-free warm start b0 = logit(mean Ez).
    X, bhat, se = _sim(0)
    data = TG.prep_data(X, bhat=bhat, se=se)
    st = TG.initialize_state(data, L=2, nullweight=1.0,
                             family_state_kwargs={"init_em_iters": 200})
    ez = np.asarray(TG.compute_Ez(st))
    b0 = float(st.family_state.intercept_value)
    np.testing.assert_allclose(b0, np.log(ez.mean()) - np.log1p(-ez.mean()), atol=1e-3)


def test_nullweight_covariate_free_matches_ashr_pseudocount():
    # with no real effect the base rate must be the ashr penalized proportion
    # pi1 = sum(ez) / (n + penalty), penalty = nullweight - 1.
    X, bhat, se = _null_sim(7)
    data = TG.prep_data(X, bhat=bhat, se=se)
    nullweight = 50.0
    st = TG.initialize_state(data, L=1, nullweight=nullweight,
                             family_state_kwargs={"init_em_iters": 300})
    fs = st.family_state
    ez = 1 / (1 + np.exp(-(fs.intercept_value + np.asarray(fs.llr))))
    n = len(ez)
    pi1_expected = ez.sum() / (n + (nullweight - 1.0))
    pi1_actual = 1 / (1 + np.exp(-fs.intercept_value))
    np.testing.assert_allclose(pi1_actual, pi1_expected, rtol=1e-4)


def test_nullweight_keeps_null_calibrated():
    X, bhat, se = _null_sim(102)
    st = _fit(X, bhat, se, nullweight=50.0)
    maxpip = max(float(np.asarray(e.alpha).max()) for e in st.single_effects)
    assert maxpip < 0.9


def test_fixed_intercept_respected():
    X, bhat, se = _sim(0)
    st = _fit(
        X, bhat, se,
        family_state_kwargs={"estimate_intercept": False, "intercept_value": -0.7},
    )
    assert float(st.family_state.intercept_value) == -0.7
    assert _feat_pip(st, CAUSAL) > 0.9


def test_fixed_f1_never_touched():
    # distributions own their update flags: a fully fixed f1 passes through EM
    X, bhat, se = _sim(0)
    f1 = Normal(scale=2.0)  # estimate nothing
    st = _fit(X, bhat, se, f1=f1)
    assert st.family_state.f1 is f1


def test_log_likelihood_diagnostic_finite_and_improves():
    X, bhat, se = _sim(0)
    data = TG.prep_data(X, bhat=bhat, se=se)
    st0 = TG.initialize_state(data, L=2)
    from gibss.engine import fit_ibss
    st = fit_ibss(data, st0, TG.default_schedule(), max_iter=3)
    ll0, ll = TG.log_likelihood(data, st0), TG.log_likelihood(data, st)
    assert np.isfinite(ll0) and np.isfinite(ll)
    # the fitted model should explain the data better than the warm start
    assert ll > ll0


def test_invalid_configurations_raise():
    X, bhat, se = _sim(0)
    data = TG.prep_data(X, bhat=bhat, se=se)
    with pytest.raises(ValueError, match="degenerate"):
        TG.initialize_state(data, family_state_kwargs={"intercept": "profiled"})
    with pytest.raises(ValueError, match="degenerate"):
        TG.initialize_state(data, family_state_kwargs={"intercept": "null"})
    with pytest.raises(ValueError, match="Smoothed"):
        TG.initialize_state(data, response=TwoGroupMarginal(), family_state_kwargs={"kernel": "vi"})

    with pytest.raises(TypeError, match="TwoGroupMarginal"):
        from gibss.response import Bernoulli
        TG.initialize_state(data, response=Bernoulli())
    with pytest.raises(ValueError, match="quadratic"):
        # inherited glm validation: non-quadratic response refuses kernel='linear'
        TG.initialize_state(data, family_state_kwargs={"kernel": "linear"})
    with pytest.raises(ValueError, match="shape"):
        TG.prep_data(X, y=np.ones((10, 3)))
    with pytest.raises(ValueError, match="both"):
        TG.prep_data(X)


def test_prep_data_y_and_bhat_se_agree():
    X, bhat, se = _sim(0)
    a = TG.prep_data(X, y=np.column_stack([bhat, se]))
    b = TG.prep_data(X, bhat=bhat, se=se)
    np.testing.assert_array_equal(np.asarray(a.bhat), np.asarray(b.bhat))
    np.testing.assert_array_equal(np.asarray(a.se), np.asarray(b.se))


def test_profiled_prior_variance_sweep_beats_em_sweep():
    """From the same state, one sweep with the profiled sigma^2 update (the default)
    reaches an ELBO at least as high as one sweep with the E[b^2] step ("em"): the
    profile maximizes each SER's ELBO over sigma^2 with q re-solved, where E[b^2] moves
    sigma^2 part of the way. Along a short profiled fit the ELBO never drops. (The
    sweep-count gain is a benchmark question, not checked here.)"""
    from dataclasses import replace as dc_replace

    rng = np.random.default_rng(1)
    n, p = 1500, 30
    X = (rng.random((n, p)) < 0.1).astype(float)
    z = rng.random(n) < 1 / (1 + np.exp(-(-2.0 + 2.0 * X[:, 1] + 1.2 * X[:, 7])))
    bhat = np.where(z, rng.normal(0, 3, n), 0) + rng.normal(size=n)
    data = TG.prep_data(X, bhat=bhat, se=np.ones(n), center=True)
    st = TG.initialize_state(
        data, L=6, f0=PointMass(), f1=Normal(scale=3.0, estimate_scale=True),
        response=Smoothed(TwoGroupMarginal(), CharFnSpectral(offset_law="gaussian")),
        family_state_kwargs={"prior_variance_method": "em"})
    st = TG.fit_ibss(data, st, TG.default_schedule(), max_iter=3)
    after = {}
    for method in ("em", "profile"):
        s0 = dc_replace(st, converged=False, family_state=dc_replace(
            st.family_state, prior_variance_method=method, elbo_history=[]))
        after[method] = TG.compute_elbo(data, TG.fit_ibss(data, s0, TG.default_schedule(),
                                                          max_iter=1))
    assert after["profile"] >= after["em"] - 1e-8
    s0 = dc_replace(st, converged=False, family_state=dc_replace(
        st.family_state, prior_variance_method="profile", elbo_history=[]))
    hist = np.asarray(TG.fit_ibss(data, s0, TG.default_schedule(),
                                  max_iter=4).family_state.elbo_history)
    assert np.all(np.diff(hist) > -1e-8)


@pytest.mark.parametrize("f1", ["ash", "normal"])
def test_mixture_update_is_the_coordinate_maximum(f1):
    """Under the exact offset law, one `update_mixture_step` leaves f1 at the collapsed
    ELBO's maximum with the effects and q(b0) fixed: 500 further EM steps (weights E
    sigma(psi + llr) under the same law) find essentially nothing more, and the update
    raises the exact `compute_elbo`. ash f1 (weights only, f0 fixed) is the concave
    direct solve; a Normal f1 with an estimated scale is EM to convergence. A single
    EM step used to leave the ash weights several nats short."""
    from dataclasses import replace

    import jax.numpy as jnp

    rng = np.random.default_rng(1)
    n, p = 600, 12
    X = (rng.random((n, p)) < 0.15).astype(float)
    z = rng.random(n) < 1 / (1 + np.exp(-(-1.5 + 2.5 * X[:, 4])))
    se = rng.uniform(0.6, 1.4, n)
    bhat = rng.normal(0, np.sqrt(se**2 + z * 9.0))
    data = TG.prep_data(X, bhat=bhat, se=se)
    f1_0 = None if f1 == "ash" else Normal(scale=1.0, estimate_scale=True)
    st = TG.fit(X, bhat, se, f1=f1_0, L=2, max_iter=3,
                response=Smoothed(TwoGroupMarginal(), CharFnSpectral(offset_law="mixture")))
    fs = st.family_state
    # move f1 off its optimum, then update it
    start = (replace(fs.f1, weights=jnp.full(len(fs.f1.weights), 1.0 / len(fs.f1.weights)))
             if f1 == "ash" else replace(fs.f1, scale=1.0))
    st = replace(st, family_state=replace(fs, f1=start, llr=TG._llr(fs.f0, start, data)))
    new = TG.update_mixture_step(data, st)
    assert TG.compute_elbo(data, new) > TG.compute_elbo(data, st) + 1.0
    # EM from the update, with the same law: nothing left to gain
    law = TG.offset_rule(new, include_intercept_var=True, data=data)
    nfs = new.family_state
    eta = nfs.intercept_value + nfs.glm_offset + jnp.asarray(new.total_message.mean)
    g1, llr = nfs.f1, nfs.llr
    for _ in range(500):
        g1 = g1.update_nm(data.bhat, data.se, TG.expect_sigmoid(law, eta + llr))
        llr = TG._llr(nfs.f0, g1, data)
    more = replace(new, family_state=replace(nfs, f1=g1, llr=llr))
    assert TG.compute_elbo(data, more) - TG.compute_elbo(data, new) < 1e-5


def _block_sim(seed=2, n=60, p=4):
    rng = np.random.default_rng(seed)
    X = (rng.random((n, p)) < 0.3).astype(float)
    Zb = rng.standard_normal((n, 2))
    z = rng.random(n) < 1 / (1 + np.exp(-(-1.5 + 2.0 * X[:, 1] + 0.8 * Zb[:, 0])))
    bhat = np.where(z, rng.normal(0, 3, n), 0) + rng.normal(size=n)
    return X, Zb, bhat, np.ones(n)


def _mixture_response():
    return Smoothed(TwoGroupMarginal(), CharFnSpectral(offset_law="mixture"))


def test_compute_elbo_with_a_block_matches_enumeration():
    """With a covariate block, psi_i gains z_i' alpha ~ N(z_i' m_b, z_i' V_b z_i) and the
    ELBO the block's KL: `compute_elbo` matches the enumerated product mixture with the
    block's mean and spread added (fine trapezoid rule), and rises along a fit."""
    import itertools

    from gibss.covariate_blocks import CovariateBlock

    X, Zb, bhat, se = _block_sim()
    _n, p = X.shape
    kw = {"f0": PointMass(), "f1": Normal(scale=3.0, estimate_scale=True), "L": 2,
              "response": _mixture_response(),
              "covariate_blocks": [CovariateBlock(Zb, "zb", prior_variance=2.0)]}
    st = _fit(X, bhat, se, max_iter=4, **kw)
    data = TG.prep_data(X, bhat=bhat, se=se)
    fs = st.family_state
    blk = fs.covariate_blocks[0]
    m0, v0, tau = fs.intercept_value, fs.intercept_var, fs.intercept_prior_variance
    Xt, llr = np.asarray(data.X), np.asarray(fs.llr)
    eta0 = m0 + np.asarray(fs.glm_offset) + Zb @ np.asarray(blk.mean)
    var0 = v0 + np.sum((Zb @ np.asarray(blk.cov)) * Zb, axis=1)
    t = np.linspace(-14.0, 14.0, 4001)
    w_t = np.exp(-t**2) * (t[1] - t[0]) / np.sqrt(np.pi)
    marginal = 0.0
    for combo in itertools.product(range(p), repeat=2):
        w, m, v = 1.0, eta0.copy(), var0.copy()
        for e, j in zip(st.single_effects, combo):
            w *= float(e.alpha[j])
            m = m + Xt[:, j] * float(e.mu[j])
            v = v + Xt[:, j] ** 2 * float(e.var[j])
        q = m[:, None] + np.sqrt(2 * v)[:, None] * t
        marginal += w * ((np.logaddexp(0, q + llr[:, None]) - np.logaddexp(0, q)) @ w_t).sum()
    base = float(np.sum(fs.f0.log_likelihood_nm(bhat, se)))
    kl = sum(float(e.kl) for e in st.single_effects) + float(blk.kl)
    kl0 = 0.5 * (np.log(tau / v0) + (v0 + m0**2) / tau - 1.0)
    np.testing.assert_allclose(TG.compute_elbo(data, st), marginal + base - kl - kl0, atol=1e-9)
    trace = [TG.compute_elbo(data, _fit(X, bhat, se, max_iter=k, **kw)) for k in range(1, 6)]
    assert np.all(np.diff(trace) > -1e-9)


def test_block_update_is_the_coordinate_maximum():
    """Under the exact law the block update raises the collapsed ELBO from a displaced
    start, and its result is a maximum: moving the mean or scaling the covariance lowers
    `compute_elbo`. (Its rows A(psi + llr) - A(psi) have indefinite curvature, unlike
    the logistic blocks.)"""
    from dataclasses import replace

    import jax.numpy as jnp

    from gibss.covariate_blocks import CovariateBlock, block_kl

    X, Zb, bhat, se = _block_sim(seed=3, n=400, p=8)
    data = TG.prep_data(X, bhat=bhat, se=se)
    st = TG.fit(X, bhat, se, L=2, max_iter=3, response=_mixture_response(),
                covariate_blocks=[CovariateBlock(Zb, "zb", prior_variance=2.0)])
    fs = st.family_state
    Zj = jnp.asarray(Zb)

    def with_block(m, V):
        b = fs.covariate_blocks[0]
        nb = replace(b, mean=m, cov=V, eta=Zj @ m, row_var=jnp.sum((Zj @ V) * Zj, axis=1),
                     kl=float(block_kl(m, V, b.prior_variance)))
        return replace(st, family_state=replace(fs, covariate_blocks=(nb,)))

    b = fs.covariate_blocks[0]
    off = with_block(b.mean + 0.4, b.cov)
    up = TG.update_covariate_blocks_step(data, off)
    F = TG.compute_elbo(data, up)
    assert F > TG.compute_elbo(data, off) + 0.1
    bu = up.family_state.covariate_blocks[0]
    for m, V in [(bu.mean + jnp.array([0.05, 0.0]), bu.cov), (bu.mean - jnp.array([0.0, 0.05]), bu.cov),
                 (bu.mean, 1.3 * bu.cov), (bu.mean, 0.7 * bu.cov)]:
        assert TG.compute_elbo(data, with_block(m, V)) < F


def test_a_block_with_a_vanishing_prior_is_inert():
    from gibss.covariate_blocks import CovariateBlock

    # the prior variances are fixed: the profiled search stops at 1% in sigma^2, so a
    # negligible change can move it along a different path (~1e-6 in PIP)
    X, Zb, bhat, se = _block_sim(seed=4, n=300, p=6)
    kw = {"L": 2, "max_iter": 4, "response": _mixture_response(),
              "family_state_kwargs": {"estimate_prior_variance": False}}
    ref = TG.fit(X, bhat, se, **kw)
    st = TG.fit(X, bhat, se, covariate_blocks=[CovariateBlock(Zb, "zb", prior_variance=1e-10)],
                **kw)
    np.testing.assert_allclose(np.asarray(st.pip), np.asarray(ref.pip), atol=1e-6)
    # b0 to 1e-5: the block's 1e-10 spread can size the CF grid differently, which moves
    # the ELBO at the grid's accuracy (~5e-8 nats here), not the model
    assert abs(st.family_state.intercept_value - ref.family_state.intercept_value) < 1e-5
    np.testing.assert_allclose(st.family_state.elbo_history, ref.family_state.elbo_history,
                               atol=1e-6)


def test_ones_block_does_not_cycle_when_the_base_rate_is_weakly_identified():
    """Near the everything-non-null boundary the block's undamped Newton step settles in a
    2-cycle (0.3 off in the mean); the safeguarded one reaches the optimum of the same
    objective that `estimate_intercept` finds by L-BFGS."""
    from dataclasses import replace

    from gibss.covariate_blocks import CovariateBlock

    rng = np.random.default_rng(2)
    n = 300
    X = rng.normal(size=(n, 2))
    z = rng.random(n) < 1.0 / (1.0 + np.exp(-2.5))
    bhat = np.where(z, 3.0 * rng.normal(size=n), 0.0) + rng.normal(size=n)
    data = TG.prep_data(X, bhat=bhat, se=np.ones(n))
    st = TG.initialize_state(
        data, response=Smoothed(TwoGroupMarginal(), CharFnSpectral(offset_law="point")),
        family_state_kwargs={"covariate_blocks": (
            CovariateBlock(np.ones((n, 1)), "ones", prior_variance=9.0),)})
    fs = st.family_state
    m0, v0, _ = TG.estimate_intercept(data, st)
    b = replace(fs.covariate_blocks[0], mean=np.array([float(fs.intercept_value)]))
    st = replace(st, family_state=replace(fs, intercept_value=0.0, intercept_var=0.0,
                                          covariate_blocks=(b,)))
    b = TG.update_covariate_blocks_step(data, st).family_state.covariate_blocks[0]
    np.testing.assert_allclose([float(b.mean[0]), float(b.cov[0, 0])], [m0, v0], rtol=1e-4)
