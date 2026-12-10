"""The spectral kernel through the front door: the offset law as an axis of
offset_integration="cf_spectral", and the profiled prior variance."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import sparse as jsparse

from gibss import cox_poisson, glm
from gibss.elbo import compute_elbo
from gibss.methods import fit_glm_susie

jax.config.update("jax_enable_x64", True)

METHOD = "cf_cavi_spectral"


def _sim(seed=0, n=300, p=30, continuous=False):
    rng = np.random.default_rng(seed)
    if continuous:
        X = rng.normal(size=(n, p)) * (rng.random((n, p)) < 0.3)  # sparse continuous
    else:
        X = rng.binomial(1, 0.2, (n, p)).astype(float)
    eta = -0.5 + 1.5 * X[:, 2] - 1.2 * X[:, 11]
    y = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    return X, y


def _elbo(X, y, state):
    return float(compute_elbo(glm.prep_data(X, y, center=True), state))


def test_legacy_spectral_integrations_are_the_law_axis():
    X, y = _sim(seed=1)
    kw = {"L": 3, "max_iter": 8}
    for alias, law in [("spectral_point", "point"), ("spectral_gaussian", "gaussian")]:
        a = fit_glm_susie(X, y, method=METHOD, offset_law=law, **kw)
        b = fit_glm_susie(X, y, variational_family="gaussian", offset_integration=alias, **kw)
        assert a.family_state.response.smoother.offset_law == law
        for ea, eb in zip(a.single_effects, b.single_effects):
            np.testing.assert_array_equal(ea.alpha, eb.alpha)


def test_mixture_is_the_default_law():
    X, y = _sim(seed=1)
    st = fit_glm_susie(X, y, method=METHOD, L=2, max_iter=2)
    assert st.family_state.response.smoother.offset_law == "mixture"
    assert st.family_state.prior_variance_method == "profile"


def test_profile_switches_spare_effects_off_in_fewer_sweeps():
    # two real effects, L = 4: the profile puts the spare effects at sigma^2 = 0 exactly
    # and stops in a few sweeps; the E[b^2] step crawls toward 0 and ends lower.
    X, y = _sim(seed=2)
    kw = {"L": 4, "method": METHOD, "max_iter": 40}
    prof = fit_glm_susie(X, y, prior_variance_method="profile", **kw)
    em = fit_glm_susie(X, y, prior_variance_method="em", **kw)
    pv = sorted(float(e.prior_variance) for e in prof.single_effects)
    assert pv[:2] == [0.0, 0.0] and pv[2] > 0.1
    assert prof.converged and prof.n_iter < em.n_iter
    assert _elbo(X, y, prof) >= _elbo(X, y, em) - 1e-6


@pytest.mark.parametrize("law", ["point", "gaussian", "mixture"])
def test_profiled_chebyshev_fit_bcoo_matches_dense(law):
    X, y = _sim(seed=3, n=150, p=12, continuous=True)
    kw = {"L": 2, "method": METHOD, "offset_law": law, "max_iter": 3}
    a = fit_glm_susie(jnp.asarray(X), y, **kw)
    b = fit_glm_susie(jsparse.BCOO.fromdense(jnp.asarray(X)), y, **kw)
    for ea, eb in zip(a.single_effects, b.single_effects):
        np.testing.assert_allclose(ea.alpha, eb.alpha, atol=1e-6)
        assert float(ea.prior_variance) == pytest.approx(float(eb.prior_variance), rel=1e-6)


def test_validation():
    X, y = _sim()
    with pytest.raises(ValueError, match="needs the spectral kernel"):
        fit_glm_susie(X, y, method="cf_cavi", prior_variance_method="grid", L=2)
    with pytest.raises(ValueError, match="'profile', 'grid' or 'em'"):
        fit_glm_susie(X, y, method=METHOD, prior_variance_method="newton", L=2)
    with pytest.raises(ValueError, match="'point', 'gaussian' or 'mixture'"):
        fit_glm_susie(X, y, method=METHOD, offset_law="tilted", L=2)
    with pytest.raises(ValueError, match="needs offset_integration='cf_spectral'"):
        fit_glm_susie(X, y, method="cf_cavi", offset_law="mixture", L=2)


@pytest.mark.parametrize("pv_method", ["em", "profile"])
@pytest.mark.parametrize("ties", ["breslow", "exact"])  # "exact": interval rows, grouped
def test_cox_poisson_fits_estimate_the_prior_variance(ties, pv_method):
    """The Cox-Poisson schedules swap glm's effect step for their own, which must still
    estimate sigma^2 (E[b^2] step, or the profile on the profiled-baseline schedule): one
    sweep moves the signal effect's sigma^2 off its start."""
    if ties == "exact" and pv_method == "profile":
        pytest.skip("profile is refused with interval rows")
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 6))
    score = X[:, 2] + 0.5 * rng.standard_normal(120)
    bins = np.digitize(-score, np.quantile(-score, [0.2, 0.4, 0.6, 0.8]))
    st = cox_poisson.fit_cox_susie(X, bins=bins, ties=ties, L=1, max_iter=1,
                                   prior_variance_method=pv_method)
    assert abs(float(st.single_effects[0].prior_variance) - 1.0) > 1e-3
