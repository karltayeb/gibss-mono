"""The fit_glm_susie front door: presets, axis resolution, and override rules.

Presets are partial configs over the axes, so `method=` must be pure sugar --
byte-identical to spelling the same axes explicitly -- and explicit kwargs must
beat preset values. The translation layer only rejects what doesn't translate;
everything else defers to GLMFamilyState/Smoother.validate (checked here only
through the error types that surface).
"""

import numpy as np
import pytest

from gibss.engine import MeanMessage
from gibss.methods import PRESETS, fit_glm_susie
from gibss.response import GH, Bernoulli, JJEnvelope, JJFixed, Smoothed, TaylorFixed


def _feat_pip(state, j):
    return float(max(np.asarray(e.alpha)[j] for e in state.single_effects))


def _tops(state):
    return {int(np.argmax(np.asarray(e.alpha))) for e in state.single_effects}


CAUSAL = 4


def _data(family, n=500, p=12):
    rng = np.random.default_rng(0)
    if family == "poisson":
        X = rng.normal(size=(n, p)) * 0.6
        y = rng.poisson(np.exp(0.2 + 0.8 * X[:, CAUSAL])).astype(float)
    elif family == "negative_binomial":  # gamma-Poisson counts, r = 5
        X = rng.normal(size=(n, p)) * 0.6
        mu = np.exp(0.5 + 0.8 * X[:, CAUSAL])
        y = rng.poisson(mu * rng.gamma(5.0, 1 / 5.0, n)).astype(float)
    elif family == "gaussian":
        X = rng.normal(size=(n, p))
        y = 0.5 + 1.0 * X[:, CAUSAL] + rng.normal(size=n)
    else:
        X = rng.normal(size=(n, p))
        y = rng.binomial(1, 1 / (1 + np.exp(-(-0.5 + 1.5 * X[:, CAUSAL]))), n).astype(float)
    return X, y


@pytest.mark.parametrize("method", sorted(PRESETS))
def test_every_preset_recovers(method):
    # a strong effect (1.5 logit sd) is recovered by every preset well inside 20 sweeps
    X, y = _data(PRESETS[method].get("family", "logistic"), n=200, p=8)
    st = fit_glm_susie(X, y, L=2, method=method, max_iter=20)
    assert _feat_pip(st, CAUSAL) > 0.9
    assert CAUSAL in _tops(st)


def _valid_posterior(state):
    for e in state.single_effects:
        a, mu, var = np.asarray(e.alpha), np.asarray(e.mu), np.asarray(e.var)
        assert np.isfinite(a).all() and (a >= -1e-9).all() and abs(a.sum() - 1) < 1e-4
        assert np.isfinite(mu).all() and np.isfinite(var).all() and (var > 0).all()


@pytest.mark.parametrize("method", ["logistic", "poisson", "globaljj", "irls", "score"])
def test_sparse_center_valid_and_recovers(method):
    # the center=True + sparse path must produce a VALID posterior (finite, alpha a
    # simplex, var>0) and recover a strong causal -- guards against silent corruption
    # from the centered kernels (glm_center_ser / CenteredOperator linear).
    import jax
    from jax.experimental import sparse
    rng = np.random.default_rng(0)
    n, p, causal = 500, 20, 3
    X = (rng.normal(size=(n, p)) + 2.0) * (rng.random((n, p)) < 0.12)  # off-center, sparse
    Xd = X.copy()
    if method == "poisson":
        xb = Xd[:, causal] * 0.8; xb -= xb.mean()
        y = rng.poisson(np.exp(0.3 + xb)).astype(float)
    else:
        xb = Xd[:, causal] * 3.0; xb -= xb.mean()
        y = rng.binomial(1, 1 / (1 + np.exp(-(-1.0 + xb))), n).astype(float)
    Xs = sparse.BCOO.fromdense(jax.numpy.asarray(X))
    st = fit_glm_susie(Xs, y, L=2, method=method, center=True, max_iter=60)
    assert st.family_state.background == "chebyshev"
    _valid_posterior(st)
    assert causal in _tops(st)


def test_preset_is_sugar_for_explicit_kwargs():
    X, y = _data("logistic")
    a = fit_glm_susie(X, y, L=2, method="localjj", max_iter=50)
    b = fit_glm_susie(
        X, y, L=2, variational_family="gaussian", offset_integration="jj", max_iter=50
    )
    np.testing.assert_array_equal(np.asarray(a.alpha), np.asarray(b.alpha))


def test_explicit_kwarg_beats_preset():
    # localjj dispatches to the conjugate jj kernel only with a shared intercept;
    # overriding intercept must also flip the dispatch to vi + JJEnvelope
    # (centered localjj), not error on jj + profiled.
    X, y = _data("logistic")
    shared = fit_glm_susie(X, y, L=2, method="localjj", max_iter=50)
    assert shared.family_state.kernel == "jj"
    assert isinstance(shared.family_state.response.smoother, JJFixed)
    prof = fit_glm_susie(X, y, L=2, method="localjj", intercept="profiled", max_iter=50)
    assert prof.family_state.kernel == "vi"
    assert prof.family_state.intercept == "profiled"
    assert isinstance(prof.family_state.response.smoother, JJEnvelope)
    assert _feat_pip(prof, CAUSAL) > 0.9


def test_score_preset_config():
    X, y = _data("logistic")
    st = fit_glm_susie(X, y, L=2, method="score", max_iter=50)
    fs = st.family_state
    assert fs.kernel == "linear"
    assert fs.intercept == "null"
    assert isinstance(fs.response.smoother, TaylorFixed)
    assert fs.response.smoother.anchor == "null"
    assert _feat_pip(st, CAUSAL) > 0.9


def test_irls_preset_is_mean_message():
    X, y = _data("logistic")
    st = fit_glm_susie(X, y, L=2, method="irls", max_iter=50)
    assert isinstance(st.total_message, MeanMessage)
    assert st.family_state.kernel == "linear"


def test_family_object_passthrough():
    X, y = _data("logistic")
    a = fit_glm_susie(X, y, L=2, family=Smoothed(Bernoulli(), GH(5)), max_iter=50)
    b = fit_glm_susie(
        X, y, L=2, offset_integration="gh", offset_quadrature_points=5, max_iter=50
    )
    np.testing.assert_array_equal(np.asarray(a.alpha), np.asarray(b.alpha))


def test_compress_gaussian_resolves_to_vi_gh():
    # Consolidated: compress + gaussian is a valid Q2 CAVI path (the vi_gh kernel
    # integrates b by GH against the offset-integrated cumulant table). The exact
    # free-form compress_selfnorm, by contrast, has no Gaussian-q meaning and rejects it.
    X, y = _data("logistic")
    st = fit_glm_susie(X, y, L=2, offset_integration="compress",
                       variational_family="gaussian", max_iter=5)
    assert st.family_state.kernel == "vi_gh"
    with pytest.raises(ValueError, match="unconstrained"):
        fit_glm_susie(X, y, L=2, offset_integration="compress_selfnorm",
                      variational_family="gaussian", max_iter=5)


def test_prior_variance_threads_through():
    X, y = _data("logistic")
    st = fit_glm_susie(
        X, y, L=2, prior_variance=0.5, estimate_prior_variance=False, max_iter=5
    )
    assert all(e.prior_variance == 0.5 for e in st.single_effects)


@pytest.mark.parametrize("method", sorted(PRESETS))
def test_every_preset_runs_on_sparse(method):
    # the center=None default is CENTERED wherever the resolved kernel has a sparse
    # centered fold (every preset but the sparse vi kernel), so each preset must fit a
    # BCOO design centered rather than crash (guards the center=True front-door regression).
    import jax
    from jax.experimental import sparse
    fam = PRESETS[method].get("family", "logistic")
    X, y = _data(fam, n=150, p=8)
    X = X * (np.random.default_rng(1).random(X.shape) < 0.4)  # genuinely sparse
    if PRESETS[method].get("offset_integration", "").startswith(("cf_spectral", "spectral_")):
        # the spectral kernel is defined on 0/1 set membership and rejects a sparse design
        # with other stored values (its collapsed two-level form); binarize the support
        X = (X != 0).astype(float)
    Xs = sparse.BCOO.fromdense(jax.numpy.asarray(X))
    st = fit_glm_susie(Xs, y, L=2, method=method, max_iter=2)  # runs centered: 2 sweeps show it
    assert st.family_state.background == "chebyshev"


def test_linear_kernel_sparse_centered_matches_dense():
    # globaljj (kernel='linear') centers a sparse design exactly and row-wise, so the
    # BCOO fit matches the dense (eager-centered) fit to machine precision -- unlike the
    # quad kernel's ~1e-5 chebyshev tolerance, this path has no approximation.
    import jax
    from jax.experimental import sparse
    rng = np.random.default_rng(4)
    n, p, causal = 400, 10, 3
    X = (rng.normal(size=(n, p)) + 2.0) * (rng.random((n, p)) < 0.4)  # off-center, sparse
    y = rng.binomial(1, 1 / (1 + np.exp(-(-3 + 2 * X[:, causal]))), n).astype(float)
    Xs = sparse.BCOO.fromdense(jax.numpy.asarray(X))
    dense = fit_glm_susie(X, y, L=2, method="globaljj", max_iter=50)
    sp = fit_glm_susie(Xs, y, L=2, method="globaljj", max_iter=50)
    assert dense.family_state.kernel == "linear"
    assert causal in _tops(dense)
    np.testing.assert_allclose(np.asarray(dense.alpha), np.asarray(sp.alpha), atol=1e-9)


def test_sparse_vi_centers_by_default_and_matches_dense():
    # kernel='vi' on BCOO used to be the one combination without a centered fold (an
    # explicit center=True raised, the default fell back to uncentered). It now has the
    # 2-D background (glm_vi_center_ser), so the default is centered on both layouts and
    # the BCOO fit equals the dense eagerly-centered fit.
    import jax
    from jax.experimental import sparse
    X, y = _data("logistic")
    Xs = sparse.BCOO.fromdense(jax.numpy.asarray(X))
    kw = {"variational_family": "gaussian", "offset_integration": "gh", "max_iter": 10}
    dense = fit_glm_susie(X, y, **kw)
    sp = fit_glm_susie(Xs, y, **kw)
    assert sp.family_state.kernel == "vi"
    np.testing.assert_allclose(np.asarray(dense.alpha), np.asarray(sp.alpha), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(dense.ser_log_bf), np.asarray(sp.ser_log_bf), atol=1e-6
    )


def test_center_and_adaptive_background_front_door():
    # the front door defaults center=True and resolves background by layout: exact for
    # dense, chebyshev for sparse. center=True makes dense and BCOO the SAME model, so
    # the two fits agree (previously sparse silently skipped centering).
    import jax
    from jax.experimental import sparse
    rng = np.random.default_rng(3)
    n, p, causal = 400, 10, 3
    X = (rng.normal(size=(n, p)) + 2.0) * (rng.random((n, p)) < 0.4)  # off-center, sparse
    y = rng.binomial(1, 1 / (1 + np.exp(-(-3 + 2 * X[:, causal]))), n).astype(float)
    Xs = sparse.BCOO.fromdense(jax.numpy.asarray(X))

    dense = fit_glm_susie(X, y, L=2, max_iter=50)
    sp = fit_glm_susie(Xs, y, L=2, max_iter=50)
    assert dense.family_state.background == "exact"
    assert sp.family_state.background == "chebyshev"
    assert causal in _tops(dense)
    np.testing.assert_allclose(np.asarray(dense.alpha), np.asarray(sp.alpha), atol=1e-5)


def test_explicit_background_beats_adaptive():
    # an explicit background overrides the layout-adaptive default.
    import jax
    from jax.experimental import sparse
    X, y = _data("logistic")
    Xs = sparse.BCOO.fromdense(jax.numpy.asarray(X))
    st = fit_glm_susie(Xs, y, L=1, intercept="profiled", background="exact", max_iter=10)
    assert st.family_state.background == "exact"


def test_invalid_configurations_raise():
    X, y = _data("logistic")
    with pytest.raises(ValueError, match="unknown method"):
        fit_glm_susie(X, y, method="probit-ish")
    with pytest.raises(ValueError, match="unknown family"):
        fit_glm_susie(X, y, family="probit")
    with pytest.raises(ValueError, match="unknown offset_integration"):
        fit_glm_susie(X, y, offset_integration="pg")
    with pytest.raises(ValueError, match="unknown variational_family"):
        fit_glm_susie(X, y, variational_family="cauchy")
    # JJ bound is Bernoulli-specific: rejected downstream by Smoother.validate
    with pytest.raises(TypeError, match="JJ"):
        fit_glm_susie(X, y, family="poisson", offset_integration="jj")
    # Gaussian cumulant is quadratic: offset integration is exact and free
    with pytest.raises(ValueError, match="quadratic cumulant"):
        fit_glm_susie(X, y, family="gaussian", offset_integration="gh")
    # Gaussian q + offset_integration='none' is now VALID (plug-in Q2, gibss_gaussian);
    # but compress_selfnorm (exact free-form Q1) has no Gaussian-q meaning -> rejected.
    fit_glm_susie(X, y, variational_family="gaussian", max_iter=3)  # plug-in: runs
    with pytest.raises(ValueError, match="unconstrained"):
        fit_glm_susie(X, y, variational_family="gaussian",
                      offset_integration="compress_selfnorm")
    # unknown intercept: rejected downstream by GLMFamilyState
    with pytest.raises(ValueError, match="intercept"):
        fit_glm_susie(X, y, intercept="wat")


def test_explicit_table_response_routes_to_vi_gh():
    """An explicit Q2 offset-table response passed as `family` (the object form of
    cf_cavi / compress_cavi) must resolve to the vi_gh kernel: the generic Smoothed
    fallthrough ('vi') hands it a (y, ov) aux the table cannot consume."""
    from gibss.cf_offset import CharFnOffset
    from gibss.methods import _DEFAULTS, _resolve
    from gibss.response import Bernoulli, Smoothed

    resp = Smoothed(Bernoulli(), CharFnOffset(M=32))
    cfg = {**_DEFAULTS, "family": resp, "variational_family": "gaussian"}
    r, kernel = _resolve(cfg)
    assert r is resp and kernel == "vi_gh"
    rng = np.random.default_rng(0)
    n, p = 200, 8
    X = rng.standard_normal((n, p))
    y = (rng.random(n) < 1 / (1 + np.exp(-(X[:, 2] * 1.5 - 0.3)))).astype(float)
    st = fit_glm_susie(X, y, L=2, family=resp, variational_family="gaussian", max_iter=5)
    assert st.family_state.kernel == "vi_gh"
    assert int(np.argmax(np.asarray(st.single_effects[0].alpha))) == 2


@pytest.mark.parametrize("method", ["cf_cavi", "gibss_gaussian", "compress_cavi", "cf_cavi_q1"])
@pytest.mark.parametrize("layout", ["dense", "sparse"])
def test_q2_and_q1_presets_default_to_centered(method, layout):
    # "always center": the CAVI / plug-in Q2 and Q1 presets fit the CENTERED model by default
    # on both layouts (they used to default to uncentered), so the default equals an explicit
    # center=True and differs from center=False on an off-center design.
    import jax
    from jax.experimental import sparse
    rng = np.random.default_rng(7)
    n, p, causal = 200, 8, 2
    X = (rng.normal(size=(n, p)) + 2.0) * (rng.random((n, p)) < 0.4)  # off-center
    y = rng.binomial(1, 1 / (1 + np.exp(-(-2 + 1.5 * X[:, causal]))), n).astype(float)
    if layout == "sparse":
        X = sparse.BCOO.fromdense(jax.numpy.asarray(X))
    kw = dict(L=2, method=method, max_iter=4, tol=-1.0)
    default = fit_glm_susie(X, y, **kw)
    centered = fit_glm_susie(X, y, center=True, **kw)
    uncentered = fit_glm_susie(X, y, center=False, **kw)
    np.testing.assert_allclose(np.asarray(default.alpha), np.asarray(centered.alpha), atol=1e-12)
    assert not np.allclose(np.asarray(default.alpha), np.asarray(uncentered.alpha), atol=1e-6)
