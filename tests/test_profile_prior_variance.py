"""prior_variance_method="profile" off the spectral kernel (`glm.profile_prior_variance`
around the kernel's own solve; Cox-Poisson's around its partial-likelihood read-out), and
warm starts on the Cox and two-group front doors."""

import jax
import numpy as np
import pytest

from gibss import glm
from gibss.beta_twogroup import fit_beta_twogroup_susie
from gibss.cf_spectral import ser_profile_value
from gibss.cox_poisson import fit_cox_susie
from gibss.methods import fit_glm_susie

jax.config.update("jax_enable_x64", True)


def _linear(seed=0, n=300, p=20):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    return X, X[:, [3, 11]] @ np.array([0.5, -0.4]) + rng.standard_normal(n)


def _survival(seed=1, n=300, p=15):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    t = rng.exponential(np.exp(-(X[:, [3, 11]] @ np.array([0.6, -0.5]))))
    c = rng.exponential(2.0, n)
    return X, np.minimum(t, c), (t <= c).astype(float)


def _pip(state):
    return 1 - np.prod([1 - np.asarray(e.alpha) for e in state.single_effects], 0)


def _normal_means_ser(bhat, s2):
    """The SER on independent estimates bhat_j ~ N(b_j, s2_j): exact log BF and
    posterior moments at any sigma^2, the `solve` contract of profile_prior_variance."""
    def solve(pv):
        lbf = 0.5 * np.log(s2 / (s2 + pv)) + 0.5 * bhat**2 * pv / (s2 * (s2 + pv))
        v = 1.0 / (1.0 / s2 + 1.0 / pv)
        m = v * bhat / s2
        a = np.exp(lbf - lbf.max())
        a /= a.sum()
        return (m, v), lbf, float(np.sum(a * (m * m + v)))
    return solve


@pytest.mark.parametrize("scale", [None, 0.5])
def test_profile_search_finds_the_evidence_maximum(scale):
    """The search lands on argmax F(sigma^2) (dense log grid of the exact evidence), from
    a start far on either side; with no signal it returns the boundary sigma^2 = 0."""
    rng = np.random.default_rng(0)
    s2 = rng.uniform(0.02, 0.2, 30)
    bhat = rng.normal(size=30) * np.sqrt(s2)
    bhat[7] = 1.1  # F has a negligible bump near sigma^2 = 1e-3, a dip, then the peak
    if scale is not None:
        bhat[7] = 2.0  # strong enough that the half-normal penalty leaves F > 0
    solve = _normal_means_ser(bhat, s2)
    grid = np.exp(np.linspace(np.log(1e-6), np.log(1e2), 4000))
    F = [float(ser_profile_value(jax.numpy.asarray(solve(v)[1]), v, scale)) for v in grid]
    want = grid[int(np.argmax(F))]
    for start in (1e-5, 1.0, 50.0):
        pv, (m, v) = glm.profile_prior_variance(solve, start, 1e-8, 1e2, scale)
        assert abs(np.log(pv / want)) < 0.02  # the 1% bracket, plus the grid step
    pv, out = glm.profile_prior_variance(_normal_means_ser(bhat * 0.0, s2), 1.0, 1e-8, 1e2)
    assert pv == 0.0 and out is None


def test_linear_profile_reaches_the_em_fixed_point_in_a_few_sweeps():
    """The profile stops where EM's E[b^2] steps head (sigma^2 to ~1%, same PIPs), in a
    few sweeps; EM still crawls on the spare effects. Spare effects switch off (0)."""
    X, y = _linear()
    kw = dict(family="gaussian", method="linear", L=4, tol=1e-6)
    pro = fit_glm_susie(X, y, prior_variance_method="profile", max_iter=20, **kw)
    # EM's real effects settle in 100 sweeps; its spare effects' sigma^2 keep creeping
    # toward the profile's 0, and the PIP gap they leave shrinks with them (5e-3 at 300)
    em = fit_glm_susie(X, y, prior_variance_method="em", max_iter=300, **kw)
    assert pro.converged and pro.n_iter <= 8
    pv_p = sorted(float(e.prior_variance) for e in pro.single_effects)
    pv_e = sorted(float(e.prior_variance) for e in em.single_effects)
    np.testing.assert_allclose(pv_p[-2:], pv_e[-2:], rtol=2e-2)
    assert pv_p[0] == 0.0 and pv_e[0] < 1e-3
    np.testing.assert_allclose(_pip(pro), _pip(em), atol=5e-3)


def test_cox_profile_matches_em():
    X, t, d = _survival()
    kw = dict(event_time=t, event_type=d, L=3, tol=1e-6)
    pro = fit_cox_susie(X, prior_variance_method="profile", max_iter=20, **kw)
    # EM's real effects' sigma^2 match to 0.3% by 30 sweeps; its spare effects creep on
    # (unconverged at 400), and their PIP gap shrinks with them (1e-2 at 60, 2e-3 at 400)
    em = fit_cox_susie(X, prior_variance_method="em", max_iter=60, **kw)
    assert pro.converged and pro.n_iter <= 8
    pv_p = sorted(float(e.prior_variance) for e in pro.single_effects)
    pv_e = sorted(float(e.prior_variance) for e in em.single_effects)
    np.testing.assert_allclose(pv_p[-2:], pv_e[-2:], rtol=1e-2)
    np.testing.assert_allclose(_pip(pro), _pip(em), atol=1e-2)


def test_profile_option_guards():
    X, y = _linear(n=50, p=15)
    with pytest.raises(ValueError, match="grid"):
        fit_glm_susie(X, y, family="gaussian", method="linear", prior_variance_method="grid")
    with pytest.raises(NotImplementedError, match="sampled"):
        fit_glm_susie(X, (y > 0).astype(float), method="sampled_cavi",
                      prior_variance_method="profile")
    Xs, t, d = _survival(n=50, p=15)
    with pytest.raises(ValueError, match="poisson"):
        fit_cox_susie(Xs, event_time=t, event_type=d, method="partial",
                      prior_variance_method="profile")


def test_cox_warm_start_resumes_at_the_fixed_point():
    """Seeded with its own converged fit, the refit stops within two sweeps on the same
    posterior (the seeded q is the fixed point; only the baseline is rebuilt)."""
    X, t, d = _survival()
    kw = dict(event_time=t, event_type=d, L=3, prior_variance_method="profile", tol=1e-6)
    cold = fit_cox_susie(X, max_iter=50, **kw)
    warm = fit_cox_susie(X, initial_state=cold, max_iter=50, **kw)
    assert warm.n_iter <= 2
    np.testing.assert_allclose(_pip(warm), _pip(cold), atol=1e-6)
    with pytest.raises(ValueError, match="auto"):
        fit_cox_susie(X, event_time=t, event_type=d, L="auto", initial_state=cold)


def test_beta_twogroup_warm_start_resumes_at_the_fixed_point():
    rng = np.random.default_rng(2)
    n, p = 600, 10
    X = (rng.random((n, p)) < 0.15).astype(float)
    z = rng.random(n) < 1 / (1 + np.exp(-(-2.0 + 2.5 * X[:, 4])))
    u = np.where(z, rng.beta(0.15, 1.0, n), rng.random(n))
    """The seeded effects are the converged fit's; the refit (which re-settles the
    nuisance pi and f1 from their covariate-free start, as a cold fit does) returns to
    the same posterior. An L -> L + 1 refit keeps the seeded effects and adds one."""
    cold = fit_beta_twogroup_susie(X, u, L=2, max_iter=50)
    assert cold.converged
    warm = fit_beta_twogroup_susie(X, u, L=2, max_iter=50, initial_state=cold)
    assert warm.converged
    np.testing.assert_allclose(_pip(warm), _pip(cold), atol=1e-4)
    grown = fit_beta_twogroup_susie(X, u, L=3, max_iter=1, initial_state=cold)
    strongest = max(cold.single_effects, key=lambda e: float(e.ser_log_bf))
    np.testing.assert_allclose(grown.single_effects[0].alpha, strongest.alpha, atol=1e-3)
