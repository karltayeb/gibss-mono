"""Transformation-model SuSiE on noisy observations (`noisy_transformation`): the collapsed
logistic row (roots of the mixture's numerator) and the EM rows against the mixture they
stand for, the two-atom row against the two-group marginal, the EM bound against the
collapsed one, the windowed rows (any law) against the mixture and the collapsed ELBO, and
fits that reduce to the exact ordinal fit when the noise vanishes."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gibss import noisy_transformation as NT
from gibss import transformation as TM
from gibss.monotone_spline import CensoredResponse
from gibss.response import (
    CensoredNormalSumRows,
    HazardSumRows,
    SoftplusSumRows,
    TwoGroupMarginal,
)

jax.config.update("jax_enable_x64", True)

ROWS = {"logistic": SoftplusSumRows(), "gumbel_max": HazardSumRows(),
        "gumbel_min": HazardSumRows(), "normal": CensoredNormalSumRows()}


def _noisy(rng, n=200, K=25, se=(0.2, 1.0)):
    yhat = rng.normal(0.0, 2.0, n)
    se = rng.uniform(*se, n)
    return NT.NoisyResponse.build(yhat, se, atoms=np.linspace(-6.0, 6.0, K))


def _theta(rng, K):
    theta = np.sort(rng.normal(0.0, 3.0, K - 1))
    theta[5:8] = theta[5]  # tied cuts (increments at zero)
    return theta


def test_collapsed_row_is_the_mixture_and_its_theta_gradient():
    """The root form reproduces log sum_m w_m pi_m(eta) (windows reaching either end or
    neither, tied cuts, eta far into both tails), and its theta gradient, through the
    roots' implicit derivative, matches autodiff of the mixture itself."""
    rng = np.random.default_rng(0)
    noisy = _noisy(rng)
    data = NT.prep_data(rng.normal(size=(noisy.n, 2)), noisy, "logistic")
    theta = _theta(rng, noisy.atoms.size)
    row = SoftplusSumRows()
    for centre in (0.0, 4.0, -8.0, 12.0):
        eta = jnp.asarray(rng.normal(centre, 2.0, noisy.n))
        (y, s, c), const = NT.collapsed_rows(data, theta)
        got = row.terms(eta, (y, s, c))[0] + const
        np.testing.assert_allclose(got, NT.direct_loglik(data, theta, eta), atol=1e-11)

    eta = jnp.asarray(rng.normal(0.0, 2.0, noisy.n))

    def form(th):
        (y, s, c), const = NT.collapsed_rows(data, th)
        return jnp.sum(row.terms(eta, (y, s, c))[0] + const)

    th = jnp.asarray(np.sort(rng.normal(0.0, 3.0, noisy.atoms.size - 1)))
    g_form = jax.grad(form)(th)
    g_ref = jax.grad(lambda t: jnp.sum(NT.direct_loglik(data, t, eta)))(th)
    np.testing.assert_allclose(g_form, g_ref, atol=1e-10)


@pytest.mark.parametrize("error", sorted(ROWS))
def test_em_row_is_the_weighted_interval_rows(error):
    """The EM row (one kernel row per observation) moves with eta as sum_m r_m log pi_m
    does, under every law (in the kernel's frame for Gumbel-min)."""
    rng = np.random.default_rng(1)
    noisy = _noisy(rng, n=150)
    data = NT.prep_data(rng.normal(size=(noisy.n, 2)), noisy, error)
    theta = np.sort(rng.normal(0.0, 2.0, noisy.atoms.size - 1))
    live = np.isfinite(noisy.logw)
    r = rng.dirichlet(np.ones(noisy.window), noisy.n) * live
    r = jnp.asarray(r / r.sum(axis=1, keepdims=True))
    h_lo, h_hi = NT._ends(data, theta)
    has_lo, has_hi = NT._masks(data)
    rows = NT.em_rows(error, h_lo, h_hi, has_lo, has_hi, r)
    e1 = jnp.asarray(rng.normal(0.0, 2.0, noisy.n))
    e2 = jnp.asarray(rng.normal(0.0, 2.0, noisy.n))
    ref = jnp.sum(r * (NT._log_pi(error, h_lo, h_hi, has_lo, has_hi, e1)
                       - NT._log_pi(error, h_lo, h_hi, has_lo, has_hi, e2)), axis=1)
    got = ROWS[error].terms(e1, rows)[0] - ROWS[error].terms(e2, rows)[0]
    np.testing.assert_allclose(got, ref, atol=1e-9)


def test_two_atoms_is_the_two_group_marginal():
    """On two atoms the collapsed row is log w_0 + A(eta - theta + llr) - A(eta - theta),
    llr = log w_1 / w_0: the two-group marginal row at intercept -theta."""
    rng = np.random.default_rng(2)
    n = 60
    noisy = NT.NoisyResponse.build(rng.normal(0.0, 1.0, n), 1.5, atoms=[-0.5, 0.5])
    data = NT.prep_data(rng.normal(size=(n, 2)), noisy, "logistic")
    theta = np.array([0.3])
    eta = jnp.asarray(rng.normal(0.0, 2.0, n))
    (y, s, c), const = NT.collapsed_rows(data, theta)
    got = SoftplusSumRows().terms(eta, (y, s, c))[0] + const
    llr = noisy.logw[:, 1] - noisy.logw[:, 0]
    ref = noisy.logw[:, 0] + TwoGroupMarginal().terms(eta - theta[0], jnp.asarray(llr))[0]
    np.testing.assert_allclose(got, ref, atol=1e-11)


def _fit_data(rng, n=250, p=4, se=0.8):
    X = rng.normal(size=(n, p))
    y = 1.2 * X[:, 0] + rng.logistic(size=n)
    return X, y + se * rng.normal(size=n), np.full(n, se)


def test_em_bound_is_tight_at_the_point_law_and_below_the_collapsed_elbo():
    """With eta known (the point law) and r its posterior, EM's bound is the collapsed
    log-likelihood; under the mixture law, at the same q(b) and h, EM's ELBO is below the
    collapsed one (by sum_i E KL(r_i || p(z_i | yhat_i, eta_i)))."""
    rng = np.random.default_rng(3)
    X, yhat, se = _fit_data(rng)
    em = NT.fit_noisy_transformation_susie(X, yhat, se, method="em", L=1, max_iter=3)
    fs = em.family_state
    noisy = NT.NoisyResponse.build(yhat, se)
    data = NT.prep_data(X, noisy, "logistic")
    m = TM._z(em)
    # r at its point-law posterior given the fitted h and the effect's mean
    law = TM.HLaw(offset=TM._point_law(), log_kappa=jnp.zeros(noisy.n))
    r = NT._em_r(data, fs, fs.theta, m, law)
    point = dataclasses.replace(em, family_state=dataclasses.replace(fs, r=r))
    np.testing.assert_allclose(NT.expected_loglik(data, point, "point"),
                               NT.direct_loglik(data, fs.theta, m), atol=1e-9)
    col = dataclasses.replace(em, family_state=NT._with(
        dataclasses.replace(fs, method="collapsed"), data, fs.theta))
    assert NT.compute_elbo(data, em) < NT.compute_elbo(data, col)


def test_vanishing_noise_is_the_exact_ordinal_fit():
    """se -> 0 with the atoms at the levels: every window holds one atom, so both methods
    fit the ordinal (step-basis, logistic) transformation model on the levels."""
    rng = np.random.default_rng(4)
    n, p = 200, 4
    X = rng.normal(size=(n, p))
    z = 1.0 * X[:, 1] + rng.logistic(size=n)
    levels = np.digitize(z, np.quantile(z, [0.2, 0.4, 0.6, 0.8]))
    yhat = levels + 1e-4 * rng.normal(size=n)
    r = CensoredResponse.from_ordinal(levels)
    ref = TM.fit_transformation_susie(X, r.lower, r.upper, error="logistic", basis="step",
                                      L=1, max_iter=3)
    lbf = np.asarray(ref.single_effects[0].feature_log_bf)
    for method in NT.METHODS:
        st = NT.fit_noisy_transformation_susie(X, yhat, 1e-3, method=method, L=1,
                                               atoms=np.arange(5.0), max_iter=3)
        np.testing.assert_allclose(st.family_state.theta, ref.family_state.theta, atol=1e-6)
        np.testing.assert_allclose(st.single_effects[0].feature_log_bf, lbf, atol=1e-6)


@pytest.mark.parametrize("method", NT.METHODS)
def test_fit_recovers_signal_with_monotone_elbo(method):
    rng = np.random.default_rng(5)
    X, yhat, se = _fit_data(rng, se=1.0)
    st = NT.fit_noisy_transformation_susie(X, yhat, se, method=method, L=2, max_iter=8)
    fs = st.family_state
    hit = st.single_effects[int(np.argmax([e.alpha[0] for e in st.single_effects]))]
    assert hit.alpha[0] > 0.99 and hit.mu[0] > 0.5
    assert np.all(np.diff(fs.elbo_history) > -1e-6)


@pytest.mark.parametrize("error", ["gumbel_min", "normal"])
def test_em_fits_the_other_laws(error):
    """EM on a Gumbel law (the Mellin kernel, negated design) and the normal law (the
    Gaussian-VI kernel): the signal comes out with its sign."""
    rng = np.random.default_rng(6)
    n, p = 250, 4
    X = rng.normal(size=(n, p))
    eps = rng.normal(size=n) if error == "normal" else np.log(rng.exponential(size=n))
    y = 1.2 * X[:, 0] + eps
    se = np.full(n, 0.6)
    st = NT.fit_noisy_transformation_susie(X, y + se * rng.normal(size=n), se, error=error,
                                           method="em", L=1, max_iter=4)
    e = st.single_effects[0]
    assert e.alpha[0] > 0.99 and e.mu[0] > 0.5


def test_zero_noise_is_the_exact_fit():
    """se = 0 (or None) fits the exact y: the plain transformation model's fit."""
    rng = np.random.default_rng(10)
    X, yhat, _ = _fit_data(rng, n=120)
    ref = TM.fit_transformation_susie(X, yhat, error="logistic", L=1, max_iter=3)
    st = NT.fit_noisy_transformation_susie(X, yhat, None, error="logistic", L=1, max_iter=3)
    np.testing.assert_allclose(st.single_effects[0].alpha, ref.single_effects[0].alpha)


@pytest.mark.parametrize("error", sorted(ROWS))
def test_windowed_row_is_the_mixture_and_its_theta_gradient(error):
    """The windowed noisy row (logsumexp over the window's cells; the Gumbel rows with the
    dominant cell's rate split off as the exposure term) is log sum_m w_m pi_m(eta) under
    every law, with tied cuts and eta far into both tails, and its theta gradient is the
    mixture's."""
    rng = np.random.default_rng(8)
    noisy = _noisy(rng, n=120)
    data = NT.prep_data(rng.normal(size=(noisy.n, 2)), noisy, error)
    theta = _theta(rng, noisy.atoms.size)
    row = NT._noisy_rows(error, TM.DEFAULT_WINDOW, data.window)
    for centre in (0.0, 6.0, -10.0, 14.0):
        eta = jnp.asarray(rng.normal(centre, 2.0, noisy.n))
        got = row.terms(eta, (data.windowed_params(error, theta),))[0]
        np.testing.assert_allclose(got, NT.direct_loglik(data, theta, eta, error),
                                   atol=1e-10)
    eta = jnp.asarray(rng.normal(0.0, 2.0, noisy.n))
    th = jnp.asarray(np.sort(rng.normal(0.0, 3.0, noisy.atoms.size - 1)))
    g = jax.grad(lambda t: jnp.sum(row.terms(eta, (data.windowed_params(error, t),))[0]))(th)
    g_ref = jax.grad(lambda t: jnp.sum(NT.direct_loglik(data, t, eta, error)))(th)
    assert np.all(np.isfinite(g))
    np.testing.assert_allclose(g, g_ref, atol=1e-9)


def test_windowed_elbo_is_the_collapsed_elbo():
    """At one q(b) and h, the windowed rows' ELBO under the mixture law is the root form's
    (the same exact evidence by two routes)."""
    rng = np.random.default_rng(9)
    X, yhat, se = _fit_data(rng, n=150)
    col = NT.fit_noisy_transformation_susie(X, yhat, se, method="collapsed", L=2,
                                            max_iter=3)
    data = NT.prep_data(X, NT.NoisyResponse.build(yhat, se), "logistic")
    fs = col.family_state
    win = NT.initialize_state(data, "logistic", method="windowed", L=2,
                              family_state_kwargs={"estimate_h": False})
    wfs = NT._with(dataclasses.replace(win.family_state, theta=fs.theta), data, fs.theta)
    st = dataclasses.replace(col, family_state=wfs)
    st = TM._cover_window(data, st)
    np.testing.assert_allclose(NT.compute_elbo(data, st), NT.compute_elbo(data, col),
                               atol=1e-7)


@pytest.mark.parametrize("error", ["gumbel_max", "gumbel_min", "normal"])
def test_windowed_fits_the_other_laws(error):
    """The windowed collapsed fit under a Gumbel law and the normal law: the signal comes
    out with its sign, the exact ELBO ascending."""
    rng = np.random.default_rng(6)
    n, p = 250, 4
    X = rng.normal(size=(n, p))
    eps = {"normal": rng.normal(size=n), "gumbel_max": rng.gumbel(size=n),
           "gumbel_min": -rng.gumbel(size=n)}[error]
    y = 1.2 * X[:, 0] + eps
    se = np.full(n, 0.6)
    st = NT.fit_noisy_transformation_susie(X, y + se * rng.normal(size=n), se, error=error,
                                           method="windowed", L=1, max_iter=4)
    e = st.single_effects[0]
    assert e.alpha[0] > 0.99 and e.mu[0] > 0.5
    assert np.all(np.diff(st.family_state.elbo_history) > -1e-6)


def test_refusals():
    rng = np.random.default_rng(7)
    X, yhat, se = _fit_data(rng, n=40)
    with pytest.raises(ValueError, match="logistic law"):
        NT.fit_noisy_transformation_susie(X, yhat, se, error="normal", method="collapsed")
    with pytest.raises(ValueError, match="method"):
        NT.fit_noisy_transformation_susie(X, yhat, se, method="laplace")
    with pytest.raises(ValueError, match="se must be positive"):
        NT.NoisyResponse.build(yhat, 0.0)
    with pytest.raises(ValueError, match="max_window"):
        NT.NoisyResponse.build(yhat, se, atoms=np.linspace(-5, 5, 400))



def test_root_derivative_is_finite_when_a_root_sits_on_its_pole():
    """A pole of weight 1e-20 next to a pole of the same sign puts the root between them
    on the first pole to roundoff; the implicit derivative stays finite (it was inf / inf
    = NaN, which stalled the collapsed h-step's line search) and the root moves with that
    pole."""
    x = jnp.asarray([[-1.0, 0.0, 1.0]])
    c = jnp.asarray([[1e-20, 1.0, -0.5]])
    kappa = jnp.asarray([0.3])
    pairs = jnp.asarray([[True, False]])
    fin = jnp.ones((1, 3), dtype=bool)
    t, dt = jax.jvp(lambda xx: NT._roots(xx, c, kappa, pairs, fin), (x,),
                    (jnp.asarray([[1.0, 0.0, 0.0]]),))
    assert float(t[0, 0]) == -1.0  # on the pole, to roundoff
    np.testing.assert_allclose(dt[0, 0], 1.0)
