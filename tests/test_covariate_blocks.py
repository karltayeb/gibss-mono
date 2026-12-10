"""Covariate blocks: extra designs Z_b, each its own Gaussian factor q(alpha_b) = N(m_b, V_b)
with its own prior. A SuSiE-inf style dense effect is the block Z = U_K S_K of X."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import sparse as jsparse

from gibss import glm
from gibss.covariate_blocks import CovariateBlock, block_kl, block_prior_em, design_pcs
from gibss.elbo import compute_elbo_gaussian
from gibss.history import History
from gibss.methods import fit_glm_susie

jax.config.update("jax_enable_x64", True)

METHOD = "cf_cavi_spectral"


def _sim(seed=0, n=200, p=30, tau=0.2):
    rng = np.random.default_rng(seed)
    X = rng.binomial(1, 0.3, (n, p)).astype(float)
    Xc = X - X.mean(0)
    eta = -0.3 + 2.0 * X[:, 0] + Xc @ rng.normal(0, tau, p)
    y = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    return X, y


@pytest.mark.parametrize("layout", ["dense", "bcoo"])
def test_design_pcs_reproduces_centered_gram(layout):
    X, _ = _sim()
    Xc = X - X.mean(0)
    F = design_pcs(X if layout == "dense" else jsparse.BCOO.fromdense(jnp.asarray(X)))
    np.testing.assert_allclose(F @ F.T, Xc @ Xc.T, atol=1e-9)
    assert design_pcs(X, rank=5).shape == (200, 5)


def test_block_kl_and_prior_em():
    m, V = jnp.array([0.5, -1.0]), jnp.array([[0.2, 0.05], [0.05, 0.3]])
    tau = jnp.array([1.0, 2.0])
    ref = 0.5 * (jnp.sum(jnp.diag(V) / tau) + jnp.sum(m**2 / tau) - 2
                 + jnp.sum(jnp.log(tau)) - jnp.linalg.slogdet(V)[1])
    assert float(block_kl(m, V, tau)) == pytest.approx(float(ref))
    assert block_prior_em(m, V, 1.0) == pytest.approx((0.25 + 0.2 + 1.0 + 0.3) / 2)
    np.testing.assert_allclose(block_prior_em(m, V, tau), [0.45, 1.3])
    assert block_prior_em(m, V, 1.0, cap=0.1) == pytest.approx(0.1)


def test_tiny_prior_block_is_inert():
    X, y = _sim(seed=1)
    kw = {"L": 3, "method": METHOD, "max_iter": 20}
    ref = fit_glm_susie(X, y, **kw)
    blk = CovariateBlock(design_pcs(X, rank=10), name="pcs", prior_variance=1e-10)
    st = fit_glm_susie(X, y, covariate_blocks=[blk], **kw)
    assert np.max(np.abs(np.asarray(st.family_state.covariate_blocks[0].eta))) < 1e-6
    for a, b in zip(ref.single_effects, st.single_effects):
        np.testing.assert_allclose(a.alpha, b.alpha, atol=1e-6)


def test_cavi_elbo_climbs_with_blocks():
    X, y = _sim(seed=2)
    blocks = [
        CovariateBlock(design_pcs(X, rank=10), name="pcs", prior_variance=0.05),
        CovariateBlock(np.random.default_rng(0).standard_normal((200, 2)), name="other",
                       prior_variance=1.0),
    ]
    rec = History(granularity="sweep")
    fit_glm_susie(X, y, L=3, method=METHOD, covariate_blocks=blocks, max_iter=8, record=rec)
    data = glm.prep_data(X, y, center=True)
    elbo = [compute_elbo_gaussian(data, r.state) for r in rec.records[2:]]
    assert np.all(np.diff(elbo) > -1e-6), np.diff(elbo)


def test_prior_estimated_per_block():
    X, y = _sim(seed=3, tau=0.3)
    blocks = [
        CovariateBlock(design_pcs(X), name="pcs", prior_variance=0.01,
                       estimate_prior_variance=True, max_prior_variance=0.5),
        CovariateBlock(np.arange(200)[:, None] / 200 - 0.5, name="trend", prior_variance=0.3),
    ]
    st = fit_glm_susie(X, y, L=3, method=METHOD, covariate_blocks=blocks, max_iter=15)
    pcs, trend = st.family_state.covariate_blocks
    assert pcs.prior_variance != 0.01 and pcs.prior_variance <= 0.5
    assert trend.prior_variance == 0.3


def test_sparse_matches_dense():
    X, y = _sim(seed=4)
    blk = [CovariateBlock(design_pcs(X, rank=10), name="pcs", prior_variance=0.05)]
    kw = {"L": 3, "method": METHOD, "covariate_blocks": blk, "max_iter": 10}
    a = fit_glm_susie(X, y, **kw)
    b = fit_glm_susie(jsparse.BCOO.fromdense(jnp.asarray(X)), y, **kw)
    np.testing.assert_allclose(
        a.family_state.covariate_blocks[0].eta, b.family_state.covariate_blocks[0].eta,
        atol=1e-6,
    )
    for ea, eb in zip(a.single_effects, b.single_effects):
        np.testing.assert_allclose(ea.alpha, eb.alpha, atol=1e-6)


def test_random_intercept_with_blocks_raises():
    X, y = _sim(seed=5)
    blk = [CovariateBlock(design_pcs(X, rank=3), name="pcs")]
    with pytest.raises(NotImplementedError):
        fit_glm_susie(X, y, L=2, method=METHOD, covariate_blocks=blk, random_intercept=True)


SPECTRAL = ["spectral_point_offset", "spectral_gaussian_offset", "cf_cavi_spectral"]


@pytest.mark.parametrize("method", SPECTRAL)
def test_ones_block_is_the_shared_intercept_under_each_law(method):
    # the shared intercept and a block holding the ones column (shared intercept off) are
    # the same factor under every offset law: both must reach the same fit. The prior
    # variances are fixed: the profiled search stops at 1% in sigma^2, so two fits that
    # take different paths agree only to ~1e-4 in alpha, which is not this question.
    X, y = _sim(seed=6)
    kw = {"L": 3, "method": method, "max_iter": 30, "tol": 1e-8,
          "estimate_prior_variance": False}
    ref = fit_glm_susie(X, y, **kw)
    ones = CovariateBlock(np.ones((200, 1)), name="b0", prior_variance=1e6)
    st = fit_glm_susie(X, y, covariate_blocks=[ones], estimate_intercept=False, **kw)
    blk = st.family_state.covariate_blocks[0]
    assert float(blk.mean[0]) == pytest.approx(ref.family_state.intercept_value, abs=1e-5)
    assert float(blk.cov[0, 0]) == pytest.approx(ref.family_state.intercept_var, rel=1e-4)
    for a, b in zip(ref.single_effects, st.single_effects):
        np.testing.assert_allclose(a.alpha, b.alpha, atol=1e-5)


@pytest.mark.parametrize("method", ["spectral_point_offset", "spectral_gaussian_offset"])
def test_covariates_follow_point_and_gaussian_laws(method):
    # fixed covariates used to raise on these laws; a zero covariate column must leave the
    # intercept where the intercept-only fit puts it.
    X, y = _sim(seed=7)
    kw = {"L": 3, "method": method, "max_iter": 30, "tol": 1e-8}
    ref = fit_glm_susie(X, y, **kw)
    Z = np.random.default_rng(1).standard_normal((200, 1)) * 1e-8
    st = fit_glm_susie(X, y, covariates=Z, **kw)
    assert st.family_state.intercept_value == pytest.approx(
        ref.family_state.intercept_value, abs=1e-5
    )


@pytest.mark.parametrize("reference", ["null", "gaussian"])
def test_row_terms_match_quadrature(reference):
    # the one CF evaluation every Gaussian factor uses: E over eta + N(0, v) + N(0, V) of
    # the logistic loglik, gradient and curvature, against 200-node Gauss-Hermite. The
    # gaussian reference runs under the order-8 probit mixture (~1e-8 from the logistic).
    from gibss.cf_spectral import CharFnSpectral, ones_design, row_terms
    from gibss.response import Bernoulli

    rng = np.random.default_rng(0)
    n = 40
    eta, V, v = rng.normal(0, 2, n), rng.uniform(0, 2, n), rng.uniform(0, 1, n)
    y = rng.binomial(1, 0.4, n).astype(float)
    x, w = np.polynomial.hermite.hermgauss(200)
    w = w / np.sqrt(np.pi)
    z = eta[None, :] + np.sqrt(2 * (V + v))[None, :] * x[:, None]
    sig = 1 / (1 + np.exp(-z))
    ref = [(w[:, None] * a).sum(0) for a in (y * z - np.logaddexp(0, z), y - sig, sig * (1 - sig))]
    sm = CharFnSpectral(offset_law="gaussian", reference=reference)
    aux = sm.build_spectral_aux(
        Bernoulli(), jnp.asarray(y), jnp.ones((n, 1)), [], jnp.asarray(eta), ones_design(n),
        (jnp.zeros(1), jnp.ones(1)), offset_var=jnp.asarray(V),
    )
    out = row_terms(sm.ref, aux, jnp.asarray(eta), jnp.asarray(v))
    tol = 1e-10 if reference == "null" else 1e-7
    for a, b in zip(out, ref):
        np.testing.assert_allclose(a, b, atol=tol)


# Every method outside the spectral kernel: the classic gIBSS (point law, quad kernel), its
# Gaussian-offset form on the quad kernel (GH) and on the vi kernel, plug-in Q2, localjj,
# exact Q2 CAVI; logistic and Poisson.
GIBSS_FAMILY = [
    ("binomial", dict(method="logistic")),
    ("binomial", dict(method="smoothed")),
    ("binomial", dict(variational_family="gaussian", offset_integration="gh",
                      offset_law="gaussian")),
    ("binomial", dict(variational_family="gaussian", offset_law="point")),
    ("binomial", dict(method="gibss_gaussian")),
    ("binomial", dict(method="localjj")),
    ("binomial", dict(method="cf_cavi")),
    ("poisson", dict(method="poisson")),
    ("poisson", dict(method="poisson", offset_integration="gh")),
]


@pytest.mark.parametrize("family,kw", GIBSS_FAMILY,
                         ids=[f"{f}-{'-'.join(map(str, k.values()))}" for f, k in GIBSS_FAMILY])
def test_block_is_the_covariate_factor_in_every_method(family, kw):
    """A block is one more Gaussian term Z_b alpha_b in eta, seen by every other update as
    its mean (point law) or its mean and row variance (Gaussian offset), and fit by the
    strategy the method uses for its shared intercept/covariate factor. So a block holding
    [1 | Z] (shared intercept off) is that factor: the same fit as covariates=Z, in every
    method -- and the same on a dense or BCOO design."""
    rng = np.random.default_rng(3)
    n, p = 400, 15
    X = rng.binomial(1, 0.2, (n, p)).astype(float)
    Z = rng.standard_normal((n, 2))
    eta = -0.5 + 1.0 * X[:, 2] + 0.6 * Z[:, 0] - 0.5 * Z[:, 1]
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float) if family == "binomial" \
        else rng.poisson(np.exp(eta)).astype(float)
    common = dict(L=2, max_iter=50, estimate_prior_variance=False, **kw)
    tau = {f.name: f.default for f in dataclasses.fields(glm.GLMFamilyState)}[
        "intercept_prior_variance"]  # the covariate factor's prior
    blk = [CovariateBlock(np.column_stack([np.ones(n), Z]), "1z", prior_variance=tau)]
    no_icpt = {"estimate_intercept": False}
    st = fit_glm_susie(X, y, covariate_blocks=blk, **no_icpt, **common)
    ref = fit_glm_susie(X, y, covariates=Z, **common)
    sp = fit_glm_susie(jsparse.BCOO.fromdense(jnp.asarray(X)), y, covariate_blocks=blk,
                       **no_icpt, **common)
    assert st.converged and int(np.argmax(st.pip)) == 2
    np.testing.assert_allclose(st.pip, ref.pip, atol=1e-4)
    np.testing.assert_allclose(st.family_state.covariate_blocks[0].eta,
                               glm._nuisance_mean(ref.family_state), atol=2e-3)
    np.testing.assert_allclose(sp.pip, st.pip, atol=1e-10)


def _gaussian_block_solve(Z, y):
    """The exact posterior of alpha in y = Z alpha + e, e ~ N(0, I), alpha ~ N(0, tau I):
    the block factor's `solve` contract, and the exact log marginal in tau."""
    ZtZ, Zty = Z.T @ Z, Z.T @ y
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    s2, Uty = s**2, U.T @ y

    def solve(tau, warm):
        V = np.linalg.inv(ZtZ + np.eye(Z.shape[1]) / tau)
        return V @ Zty, V

    def log_marginal(tau):  # y ~ N(0, I + tau Z Z'): the rank-k part
        d = 1.0 + tau * s2
        return -0.5 * np.sum(np.log(d)) - 0.5 * np.sum(Uty**2 / d) + 0.5 * np.sum(Uty**2)

    return solve, log_marginal


@pytest.mark.parametrize("tau_true", [1e-6, 3e-3, 0.5])
def test_profiled_block_variance_is_the_marginal_likelihood_maximum(tau_true):
    """On a Gaussian block q(alpha) is the exact posterior, so the EM fixed point the
    profile solves for is the maximum of the exact marginal likelihood in tau. A tiny
    tau with strong data still has its interior maximum found (h -> 0 as tau -> 0, so a
    stop on |h| would take any small tau); pure noise shrinks the block to `lo`."""
    from gibss.covariate_blocks import profile_block_variance

    rng = np.random.default_rng(3)
    n, k = 4000, 12
    Z = rng.standard_normal((n, k)) * np.linspace(40.0, 1.0, k)  # PC-like spectrum
    y = Z @ (rng.standard_normal(k) * np.sqrt(tau_true)) + rng.standard_normal(n)
    solve, lm = _gaussian_block_solve(Z, y)
    grid = np.exp(np.linspace(np.log(1e-9), np.log(1e2), 6000))
    want = grid[int(np.argmax([lm(t) for t in grid]))]
    # from 1e-10 at tau_true = 1e-6, |h| = 8e-4: a stop on |h| <= 1e-3 returns the start
    for start in (1e-10, 1e-8, 1.0, 50.0):
        tau, m, V = profile_block_variance(solve, start, k)
        assert abs(np.log(tau / want)) < 5e-3
        np.testing.assert_allclose(m, solve(tau, None)[0], rtol=1e-12)
    noise = rng.standard_normal(n)
    solve0, lm0 = _gaussian_block_solve(Z, noise)
    if lm0(1e-10) >= max(lm0(t) for t in grid):  # the noise draw's maximum is the boundary
        assert profile_block_variance(solve0, 1.0, k)[0] == 1e-10


def test_profiled_block_tau_reaches_em_fixed_point_in_fewer_sweeps():
    """In a logistic fit the profiled block tau lands where EM's crawl heads, in fewer
    sweeps, with the same effects."""
    rng = np.random.default_rng(0)
    n, p = 400, 30
    X = rng.standard_normal((n, p))
    A = rng.standard_normal((n, 40)) @ np.diag(np.linspace(3, 0.2, 40))
    Zpc = np.asarray(design_pcs(A, rank=12))
    eta = -0.3 + X[:, [4, 17]] @ np.array([1.0, -0.9]) + Zpc @ (rng.standard_normal(12) * 0.04)
    y = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    fits = {}
    for pvm in ("em", "profile"):
        blk = CovariateBlock(Zpc, "pc", prior_variance=1.0, estimate_prior_variance=True,
                             prior_variance_method=pvm)
        fits[pvm] = fit_glm_susie(X, y, method="gibss_gaussian", prior_variance_method="profile",
                                  L=3, covariate_blocks=[blk], max_iter=200, tol=1e-6)
    em, pro = fits["em"], fits["profile"]
    assert pro.converged and pro.n_iter < em.n_iter
    tau = [float(f.family_state.covariate_blocks[0].prior_variance) for f in (em, pro)]
    np.testing.assert_allclose(tau[1], tau[0], rtol=2e-2)
    np.testing.assert_allclose(np.asarray(pro.pip), np.asarray(em.pip), atol=1e-3)


def test_block_prior_variance_method_validation():
    Z = np.ones((5, 2))
    with pytest.raises(ValueError, match="'em' or 'profile'"):
        CovariateBlock(Z, prior_variance_method="newton")
    with pytest.raises(ValueError, match="scalar"):
        CovariateBlock(Z, prior_variance=np.ones(2), prior_variance_method="profile")
