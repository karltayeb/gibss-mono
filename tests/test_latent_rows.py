"""Latent ordered groups with arbitrary weights (`latent_rows`, `fit_latent_ordinal_susie`):
two groups against the two-group family (fixed and estimated densities, a custom f0 and f1),
three groups whose weights are not unimodal, and weights that move with the fit."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gibss import latent_rows as LR
from gibss import noisy_transformation as NT
from gibss import transformation as TM
from gibss import twogroup as TG
from gibss.cf_spectral import CharFnSpectral
from gibss.covariate_blocks import CovariateBlock
from gibss.distributions import NormalMixture
from gibss.engine import fit_ibss
from gibss.response import Smoothed, SoftplusSumRows, TwoGroupMarginal

jax.config.update("jax_enable_x64", True)


def _dip_logw(rng, n):
    """Three groups, the middle weight below both ends (no real roots) on every row."""
    lw = 2.0 * rng.normal(size=(n, 3))
    lw[:, 1] = np.min(lw, axis=1) - rng.random(n)
    return lw


def _logw(f0, f1, data):
    return np.stack([f.log_likelihood_nm(data.bhat, data.se) for f in (f0, f1)], axis=1)


def _twogroup_sim(seed=0, n=300, p=4):
    rng = np.random.default_rng(seed)
    X = (rng.random((n, p)) < 0.3).astype(float)
    z = rng.random(n) < 1.0 / (1.0 + np.exp(1.0 - 2.0 * X[:, 0]))
    se = rng.uniform(0.5, 1.5, n)
    return X, np.where(z, 3.0 * rng.normal(size=n), 0.0) + se * rng.normal(size=n), se


def _assert_same_fit(data, st, tdata, tg, tol):
    e, t = st.single_effects[0], tg.single_effects[0]
    np.testing.assert_allclose(e.alpha, t.alpha, atol=tol)
    np.testing.assert_allclose(e.alpha * e.mu, t.alpha * t.mu, atol=10 * tol)
    np.testing.assert_allclose(NT.compute_elbo(data, st), TG.compute_elbo(tdata, tg), atol=tol)
    b = st.family_state.covariate_blocks[0]
    np.testing.assert_allclose(
        [b.mean[0], b.cov[0, 0]],
        [tg.family_state.intercept_value, tg.family_state.intercept_var], atol=10 * tol)


def test_unimodal():
    lw = np.log(np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [1.0, 3.0, 2.0], [2.0, 2.0, 2.0],
                          [2.0, 1.0, 3.0]]))
    np.testing.assert_array_equal(LR.unimodal(lw), [True, True, True, True, False])
    assert np.all(LR.unimodal(np.random.default_rng(0).normal(size=(50, 2))))


def test_far_roots_take_their_limit():
    """At M = 2 the root sits at theta - llr. However large the llr the row is exact, and no
    component reaches past `ROOT_CUT` (which would size the kernel's grid)."""
    llr = np.array([-1000.0, -300.0, -45.0, -39.0, -1.0, 0.0, 1.0, 39.0, 45.0, 300.0, 1000.0])
    fx = LR.latent_rows(np.stack([np.zeros_like(llr), llr], axis=1))
    theta = np.array([0.3])
    (y, s, c), const = LR.collapsed_rows(fx, theta)
    for e in (-8.0, 0.0, 8.0):
        eta = jnp.full(llr.size, e)
        got = SoftplusSumRows().terms(eta, (y, s, c))[0] + const
        np.testing.assert_allclose(got, LR.direct_loglik(fx, theta, eta), atol=1e-10, rtol=1e-12)
    assert max(float(jnp.max(jnp.abs(cr))) for cr in c) <= LR.ROOT_CUT + 0.3


@pytest.mark.parametrize("error", ["logistic", "gumbel_max"])
def test_windowed_row_takes_weights_that_are_not_unimodal(error):
    rng = np.random.default_rng(1)
    lw = _dip_logw(rng, 60)
    lw[::7, 1] = -np.inf  # a group some rows rule out
    data = NT.prep_data(rng.normal(size=(60, 2)), NT.NoisyResponse.from_logw(lw), error)
    assert data.fixed.slots is None
    theta = np.array([-0.7, 0.9])
    row = LR._noisy_rows(error, TM.DEFAULT_WINDOW, 3)
    eta = jnp.asarray(2.0 * rng.normal(size=60))
    np.testing.assert_allclose(row.terms(eta, (data.windowed_params(error, theta),))[0],
                               NT.direct_loglik(data, theta, eta, error), atol=1e-10)


def test_three_groups_fit():
    """Weights with a dip in the middle go to the windowed rows on their own; the signal
    comes out with its sign and the ELBO ascends."""
    rng = np.random.default_rng(3)
    n = 300
    X = rng.normal(size=(n, 3))
    z = np.digitize(1.5 * X[:, 0] + rng.logistic(size=n), [-1.0, 1.0])
    # wide end groups around a narrow middle one: rows between them dip in the middle
    loc, sd = np.array([-3.0, 0.0, 3.0]), np.array([2.0, 0.4, 2.0])
    y = loc[z] + sd[z] * rng.normal(size=n)
    lw = -0.5 * ((y[:, None] - loc) / sd) ** 2 - np.log(sd)
    assert not np.all(LR.unimodal(lw))
    st = NT.fit_latent_ordinal_susie(X, lw, L=1, max_iter=6)
    assert st.family_state.method == "windowed"
    e = st.single_effects[0]
    assert e.alpha[0] > 0.99 and 0.8 < e.mu[0] < 2.2
    assert np.all(np.diff(st.family_state.elbo_history) > -1e-6)


def _both_fits(X, bhat, se, f0, f1, sweeps):
    """`fit_twogroup_susie`'s sweeps, and the same sweeps on the noisy engine: M = 2, the
    cut at 0, a ones block for the intercept from the same start. f1's step, when it has
    one, puts its weights back by `with_logw`. (A fixed number of sweeps: the prior
    variance search is coarse, so converged fits agree only to its tolerance.)"""
    response = Smoothed(TwoGroupMarginal(), CharFnSpectral(offset_law="mixture"))
    tdata = TG.prep_data(X, bhat=bhat, se=se)
    t0 = TG.initialize_state(tdata, f0=f0, f1=f1, response=response)
    tg = fit_ibss(tdata, t0, TG.default_schedule(), max_iter=sweeps)

    fs, n = t0.family_state, len(bhat)
    m0, v0 = float(fs.intercept_value), float(fs.intercept_var)
    block = CovariateBlock(np.ones((n, 1)), "intercept", prior_variance=9.0,
                           mean=jnp.array([m0]), cov=jnp.array([[v0]]),
                           eta=jnp.full(n, m0), row_var=jnp.full(n, v0))
    box = {"f1": fs.f1}

    def f1_step(data, state):
        law = TM.h_law(data, state).offset
        box["f1"] = TG._maximize_f1_weights(tdata, fs.f0, box["f1"], law, TM._z(state))
        return NT.with_logw(data, state, _logw(fs.f0, box["f1"], tdata))

    data = NT.prep_data(X, NT.NoisyResponse.from_logw(_logw(fs.f0, fs.f1, tdata)), "logistic")
    st = NT.initialize_state(
        data, "logistic", method="collapsed", theta=[0.0],
        family_state_kwargs={"estimate_h": False, "covariate_blocks": (block,)})
    sched = NT.default_schedule()
    if fs.f1.estimate_weights:
        sched = dataclasses.replace(sched, after_sweep=(*sched.after_sweep, f1_step))
    return data, fit_ibss(data, st, sched, max_iter=sweeps), tdata, tg


def test_two_groups_is_the_twogroup_fit_for_any_densities():
    """Fixed f0 and f1, neither standard: a wide null and an off-centre two-component
    alternative. The node rule's cell posterior is `compute_Ez`."""
    X, bhat, se = _twogroup_sim()
    off = {"estimate_weights": False, "estimate_locs": False, "estimate_scales": False}
    f0 = NormalMixture(weights=[1.0], locs=[0.0], scales=[0.3], **off)
    f1 = NormalMixture(weights=[0.7, 0.3], locs=[1.0, -4.0], scales=[2.0, 1.0], **off)
    data, st, tdata, tg = _both_fits(X, bhat, se, f0, f1, sweeps=3)
    _assert_same_fit(data, st, tdata, tg, 1e-7)
    np.testing.assert_allclose(NT.cell_posterior(data, st)[:, 1],
                               TG.compute_Ez(tg, data=tdata), atol=1e-5)


def test_weights_that_move_with_the_fit():
    """The default two-group fit (point-mass f0, f1's ash weights estimated each sweep): the
    rows and the ELBO read the state's weights, not the data's."""
    X, bhat, se = _twogroup_sim(seed=4)
    data, st, tdata, tg = _both_fits(X, bhat, se, None, None, sweeps=3)
    assert not np.allclose(st.family_state.logw, data.noisy.logw)
    _assert_same_fit(data, st, tdata, tg, 1e-6)


@pytest.mark.parametrize("method", ["em", "collapsed", "windowed"])
def test_with_logw_is_the_state_built_on_those_weights(method):
    rng = np.random.default_rng(5)
    n = 80
    X = rng.normal(size=(n, 2))
    a, b = rng.normal(size=(n, 2)), rng.normal(size=(n, 2))
    kw = {"method": method, "theta": [0.2], "family_state_kwargs": {"estimate_h": False}}
    da, db = (NT.prep_data(X, NT.NoisyResponse.from_logw(w), "logistic") for w in (a, b))
    moved = NT.with_logw(da, NT.initialize_state(da, "logistic", **kw), b)
    ref = NT.initialize_state(db, "logistic", **kw)
    for state in (moved, ref):  # an empty effect's KL is not finite: the likelihood alone
        assert np.all(np.isfinite(NT.expected_loglik(da if state is moved else db, state)))
    np.testing.assert_allclose(NT.expected_loglik(da, moved), NT.expected_loglik(db, ref),
                               atol=1e-10)


def test_refusals():
    rng = np.random.default_rng(6)
    X, lw = rng.normal(size=(20, 2)), _dip_logw(rng, 20)
    with pytest.raises(ValueError, match="unimodal"):
        NT.fit_latent_ordinal_susie(X, lw, method="collapsed")
    with pytest.raises(ValueError, match="pass theta"):
        NT.fit_latent_ordinal_susie(X, lw, estimate_h=False)
    with pytest.raises(ValueError, match="nondecreasing"):
        NT.fit_latent_ordinal_susie(X, lw, theta=[1.0, 0.0])
    with pytest.raises(ValueError, match="finite entry"):
        NT.fit_latent_ordinal_susie(X, np.full((20, 2), -np.inf))
    with pytest.raises(ValueError, match="two groups"):
        NT.fit_latent_ordinal_susie(X, lw[:, :1])
