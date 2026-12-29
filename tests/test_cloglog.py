"""The complementary log-log cumulant on the spectral kernel (`mellin`, `cf_spectral`).

Every check is against brute force on a small problem: the Mellin kernel against a direct
Fourier transform of G'', the Fourier identity against Gauss-Hermite, the SER kernel on
every design path against a quadrature ELBO maximized by Nelder-Mead, the exact ELBO
against enumeration over the effects' configurations.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import sparse as jsparse
from scipy.optimize import minimize

from gibss.cf_spectral import (
    CharFnSpectral,
    Reference,
    RowSplit,
    cheb_design,
    glm_spectral_ser,
    spectral_null_loglik,
)
from gibss.elbo import compute_elbo
from gibss.glm import prep_data
from gibss.mellin import cloglog_cumulant, cloglog_psi, cloglog_tail_Tmax
from gibss.methods import fit_glm_susie
from gibss.response import Cloglog, HazardRows, log1mexp

GX, GW = np.polynomial.hermite_e.hermegauss(80)
GW = GW / GW.sum()


def _G(z):
    return np.asarray(cloglog_cumulant(jnp.asarray(z))[0])


def test_psi_matches_fourier_transform_of_G2():
    """psi(t) = -t^2 Gamma(-it) zeta(1 - it) is the Fourier transform of G'', which is a
    density with mean 0 (so psi(0) = 1 and psi has no linear term at 0)."""
    h = 0.002
    z = np.arange(-60.0, 6.0, h)
    G2 = np.asarray(cloglog_cumulant(jnp.asarray(z))[2])
    assert abs(G2.sum() * h - 1.0) < 1e-10
    assert abs((z * G2).sum() * h) < 1e-10
    t = np.array([0.05, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0])
    direct = np.array([(G2 * np.exp(-1j * tt * z)).sum() * h for tt in t])
    np.testing.assert_allclose(cloglog_psi(t), direct, atol=1e-11, rtol=0)
    assert cloglog_psi(0.0)[0] == 1.0
    assert abs(cloglog_psi(1e-3)[0] - 1.0) < 1e-5  # 1 + O(t^2)


def test_tail_cutoff():
    """Past `cloglog_tail_Tmax(tol)` the kernel stays below tol; it reaches about twice as
    far as the logistic kernel (decay e^{-pi t / 2} vs e^{-pi t})."""
    for tol in (1e-8, 1e-12):
        T = cloglog_tail_Tmax(tol)
        t = np.linspace(T, T + 20, 2001)
        assert np.max(np.abs(cloglog_psi(t))) <= tol
        assert np.abs(cloglog_psi(T - 0.5)).max() > tol


def test_cumulant_is_stable_and_consistent():
    z = jnp.linspace(-40.0, 6.0, 4001)
    G, G1, G2 = cloglog_cumulant(z)
    direct = z - log1mexp(jnp.exp(z))
    keep = z > -30  # the direct form cancels catastrophically below
    assert float(jnp.max(jnp.abs(G - direct)[keep])) < 1e-13
    dG = jax.vmap(jax.grad(lambda t: cloglog_cumulant(t)[0]))(z)
    dG1 = jax.vmap(jax.grad(lambda t: cloglog_cumulant(t)[1]))(z)
    assert float(jnp.max(jnp.abs(dG - G1))) < 1e-14
    assert float(jnp.max(jnp.abs(dG1 - G2))) < 1e-13
    assert bool(jnp.all(G2 >= 0)) and bool(jnp.all((G1 >= 0) & (G1 <= 1)))


@pytest.mark.parametrize("z, m, s", [(0.0, 0.5, 0.7), (-3.0, 1.0, 1.5), (2.0, -1.0, 0.3),
                                     (-8.0, 2.0, 2.0)])
def test_fourier_identity(z, m, s):
    """E G(z + X) - G(z), X ~ N(m, s^2), by the half-line identity with the complex kernel:
    the logistic identity's t = 0 limit and affine term hold unchanged."""
    gx, gw = np.polynomial.hermite_e.hermegauss(200)
    exact = float(np.sum(gw / gw.sum() * _G(z + m + s * gx)) - _G(np.array([z]))[0])
    tau = np.linspace(0.0, 40.0, 4001)
    dt = tau[1]
    wq = np.full(tau.shape, dt)
    wq[0] = wq[-1] = dt / 2
    t = tau[1:]
    integ = np.real(cloglog_psi(t) * (np.exp(1j * t * m - 0.5 * t**2 * s**2) - 1)
                    * np.exp(1j * t * z)) / t**2
    lim = -0.5 * (m * m + s * s) - m * z
    four = -(np.sum(wq[1:] * integ) + wq[0] * lim) / np.pi + 0.5 * m
    assert abs(four - exact) < 1e-12


def test_rows_agree():
    """`Cloglog` (y log(1 - e^{-mu}) - (n - y) mu) and its `HazardRows` form."""
    y = jnp.array([0.0, 1.0, 1.0, 0.0, 2.0])
    n = jnp.array([1.0, 1.0, 1.0, 1.0, 3.0])
    eta = jnp.array([-2.0, 0.3, 3.0, 1.0, -0.4])
    a = Cloglog().terms(eta, (y, n))
    b = HazardRows().terms(eta, (y, y, jnp.zeros(5), jnp.log(n - y)))
    for u, v in zip(a, b):
        np.testing.assert_allclose(u, v, atol=1e-15)


def test_gaussian_reference_refused():
    with pytest.raises(ValueError, match="gaussian reference"):
        Reference("gaussian", cumulant="cloglog")
    with pytest.raises(ValueError, match="gaussian reference"):
        CharFnSpectral(reference="gaussian").validate(Cloglog())
    sm = CharFnSpectral()
    with pytest.raises(ValueError, match="cumulant"):  # a logistic ref on cloglog rows
        y = jnp.zeros(4)
        aux = sm.build_spectral_aux(Cloglog(), y, jnp.ones((4, 1)), [], jnp.zeros(4),
                                    sm.design(jnp.ones((4, 1))), (jnp.zeros(1), jnp.zeros(1)))
        spectral_null_loglik(aux, jnp.zeros(4), Cloglog(), sm.ref)


# --- the SER kernel against brute force --------------------------------------------------


def _mixture_El(base, yaux, mean, var, X, others):
    """sum_i E log p(y_i | mean_i + N(0, var_i) + the other effects' mixtures), by
    enumerating each other effect's features and Gauss-Hermite within (one other effect)."""
    if not others:
        z = mean[:, None] + np.sqrt(var)[:, None] * GX[None, :]
        ya = jax.tree_util.tree_map(
            lambda a: jnp.asarray(np.broadcast_to(np.asarray(a)[:, None], z.shape)), yaux)
        return float(np.sum(np.asarray(base.terms(jnp.asarray(z), ya)[0]) @ GW))
    (alpha, mu, v), = others
    o_mean = X @ (alpha * mu)
    return sum(
        alpha[k] * _mixture_El(base, yaux, mean - o_mean + X[:, k] * mu[k],
                               var + X[:, k] ** 2 * v[k], X, [])
        for k in range(X.shape[1])
    )


def _brute_ser(X, yaux, eta, V, pv, base, others):
    null = _mixture_El(base, yaux, eta, V, X, others)
    out = []
    for j in range(X.shape[1]):
        x = X[:, j]

        def negF(th, x=x):
            m, ls = th
            s2 = np.exp(2 * ls)
            kl = 0.5 * (np.log(pv / s2) + (s2 + m * m) / pv - 1)
            return -(_mixture_El(base, yaux, eta + x * m, V + x * x * s2, X, others)
                     - null - kl)

        r = minimize(negF, [0.0, 0.5 * np.log(pv)], method="Nelder-Mead",
                     options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 4000})
        out.append((r.x[0], np.exp(2 * r.x[1]), -r.fun))
    return np.array(out), null


def _cloglog_y(rng, eta):
    return (rng.random(eta.shape[0]) < -np.expm1(-np.exp(eta))).astype(float)


def _designs(kind, rng, n, p):
    if kind == "binary":
        return (rng.random((n, p)) < 0.3).astype(float)
    if kind == "dosage":
        return rng.binomial(2, 0.3, (n, p)).astype(float)
    return rng.normal(size=(n, p))


@pytest.mark.parametrize("kind", ["binary", "dosage", "continuous"])
def test_ser_matches_brute_force_gaussian_offset(kind):
    """Every design path (two-level, level, per-entry, Chebyshev; dense and BCOO) and both
    point references reach the quadrature ELBO's optimum, on cloglog rows with a Gaussian
    offset (`offset_law="gaussian"`)."""
    rng = np.random.default_rng(0)
    n, p, V, pv = 150, 3, 0.3, 1.0
    X = _designs(kind, rng, n, p)
    eta = rng.normal(-1.0, 0.8, n)
    y = _cloglog_y(rng, eta + X @ np.array([1.0, -0.7, 0.0]))
    base = Cloglog()
    want, null_want = _brute_ser(X, jnp.asarray(y), eta, np.full(n, V), pv, base, [])
    for Xin in (jnp.asarray(X), jsparse.BCOO.fromdense(jnp.asarray(X))):
        for reference in ("null", "plugin"):
            sm = CharFnSpectral(offset_law="gaussian", reference=reference)
            d = sm.design(Xin)
            aux = sm.build_spectral_aux(base, jnp.asarray(y), Xin, [], jnp.asarray(eta), d,
                                        (jnp.zeros(p), jnp.zeros(p)), offset_var=V)
            kds = [d] if kind != "continuous" else [d, cheb_design(d, 32)]
            for kd in kds:
                m, v, el, _, err = glm_spectral_ser(kd, aux, jnp.asarray(eta), pv, base,
                                                    sm.ref_for(base))
                tag = f"{type(kd).__name__} {reference}"
                np.testing.assert_allclose(m, want[:, 0], atol=1e-6, err_msg=tag)
                np.testing.assert_allclose(v, want[:, 1], atol=1e-6, err_msg=tag)
                np.testing.assert_allclose(el, want[:, 2], atol=1e-9, err_msg=tag)
                assert float(jnp.max(err[0])) < 1e-8
            null = float(spectral_null_loglik(aux, jnp.asarray(eta), base, sm.ref_for(base)))
            assert abs(null - null_want) < 1e-9


def test_ser_hazard_rows_mixture_offset():
    """General hazards rows (exact events, interval events, survival only) under the exact
    mixture law of another effect: the rate term's MGF and the Fourier sum together."""
    rng = np.random.default_rng(1)
    n, p, pv = 200, 3, 0.5
    X = rng.normal(size=(n, p))
    eta = rng.normal(-0.5, 0.5, n)
    others = [(np.array([0.7, 0.2, 0.1]), np.array([0.8, -0.3, 0.2]),
               np.array([0.05, 0.1, 0.2]))]
    lin = eta + X @ (others[0][0] * others[0][1])
    kind = rng.integers(0, 3, n)  # 0 exact event, 1 interval event, 2 survival only
    y = np.where(kind < 2, 1.0, 0.0)
    s = np.where(kind == 1, 1.0, 0.0)
    c = np.where(kind == 1, rng.normal(-1.0, 0.5, n), 0.0)
    lw = rng.normal(-0.5, 0.5, n)
    rows = tuple(jnp.asarray(a) for a in (y, s, c, lw))
    base = HazardRows()
    want, null_want = _brute_ser(X, rows, lin, np.zeros(n), pv, base, others)
    for Xin in (jnp.asarray(X), jsparse.BCOO.fromdense(jnp.asarray(X))):
        sm = CharFnSpectral(offset_law="mixture")
        d = sm.design(Xin)
        eff = [tuple(jnp.asarray(a) for a in others[0])]
        aux = sm.build_spectral_aux(base, rows, Xin, eff, jnp.asarray(lin), d,
                                    (jnp.zeros(p), jnp.zeros(p)))
        m, v, el, _, _ = glm_spectral_ser(d, aux, jnp.asarray(lin), pv, base, sm.ref_for(base))
        np.testing.assert_allclose(m, want[:, 0], atol=1e-6)
        np.testing.assert_allclose(v, want[:, 1], atol=1e-6)
        np.testing.assert_allclose(el, want[:, 2], atol=1e-8)
        null = float(spectral_null_loglik(aux, jnp.asarray(lin), base, sm.ref_for(base)))
        assert abs(null - null_want) < 1e-8


# --- fits ---------------------------------------------------------------------------------


def _fit_data(seed=5, n=300, p=4):
    rng = np.random.default_rng(seed)
    X = (rng.random((n, p)) < 0.4).astype(float)
    y = _cloglog_y(rng, -0.5 + 1.0 * X[:, 0] - 0.7 * X[:, 2])
    return X, y


def test_elbo_matches_enumeration():
    """`compute_elbo` on a cloglog fit is exact: enumerate both effects' features,
    Gauss-Hermite over the Gaussian b's and q(b0)."""
    X, y = _fit_data()
    p = X.shape[1]
    elbos = {}
    for law in ("mixture", "gaussian", "point"):
        st = fit_glm_susie(X, y, family="cloglog", method="cf_cavi_spectral", offset_law=law,
                           L=2)
        data = prep_data(X, y, center=True)
        br = compute_elbo(data, st, return_breakdown=True)
        Xc = np.asarray(data.X)
        fs = st.family_state
        m0, v0 = float(fs.intercept_value), float(fs.intercept_var)
        (a1, mu1, v1), (a2, mu2, v2) = [(np.asarray(e.alpha), np.asarray(e.mu),
                                         np.asarray(e.var)) for e in st.single_effects]
        ll = 0.0
        for j1, j2 in itertools.product(range(p), repeat=2):
            mean = m0 + Xc[:, j1] * mu1[j1] + Xc[:, j2] * mu2[j2]
            var = v0 + Xc[:, j1] ** 2 * v1[j1] + Xc[:, j2] ** 2 * v2[j2]
            ll += a1[j1] * a2[j2] * _mixture_El(Cloglog(), jnp.asarray(y), mean, var, Xc, [])
        assert abs(br.expected_loglik - ll) < 1e-9, law
        elbos[law] = br.elbo
    # CAVI in Q2 maximizes the exact ELBO; the offset approximations sit below it
    assert elbos["mixture"] >= elbos["gaussian"] - 1e-9 >= elbos["point"] - 1e-9


def test_fit_recovers_signal_and_agrees_with_gibss():
    rng = np.random.default_rng(3)
    n, p = 600, 40
    X = (rng.random((n, p)) < 0.25).astype(float)
    b = np.zeros(p)
    b[[3, 17]] = [1.2, -1.0]
    y = _cloglog_y(rng, -1.0 + X @ b)
    pips = {}
    for method in (None, "cf_cavi_spectral"):
        st = fit_glm_susie(X, y, family="cloglog", method=method, L=3)
        a = np.asarray([np.asarray(e.alpha) for e in st.single_effects])
        pips[method] = 1 - np.prod(1 - a, axis=0)
    for pip in pips.values():
        assert set(np.argsort(-pip)[:2]) == {3, 17}
        assert pip[[3, 17]].min() > 0.99
    np.testing.assert_allclose(pips[None], pips["cf_cavi_spectral"], atol=0.05)


def test_binomial_trials_equal_expanded_bernoulli():
    """Cloglog with trials= is the same model as its expansion into Bernoulli rows."""
    rng = np.random.default_rng(7)
    n, p = 120, 5
    X = (rng.random((n, p)) < 0.4).astype(float)
    trials = rng.integers(1, 4, n).astype(float)
    mu = np.exp(-1.0 + 0.9 * X[:, 1])
    y = rng.binomial(trials.astype(int), -np.expm1(-mu)).astype(float)
    Xe = np.repeat(X, trials.astype(int), axis=0)
    ye = np.concatenate([np.r_[np.ones(int(k)), np.zeros(int(t - k))]
                         for k, t in zip(y, trials)])
    kw = {"family": "cloglog", "method": "cf_cavi_spectral", "L": 1, "center": False}
    a = fit_glm_susie(X, y, trials=trials, **kw).single_effects[0]
    b = fit_glm_susie(Xe, ye, **kw).single_effects[0]
    np.testing.assert_allclose(a.alpha, b.alpha, atol=1e-6)
    np.testing.assert_allclose(a.mu, b.mu, atol=1e-6)
    np.testing.assert_allclose(a.var, b.var, atol=1e-6)


@pytest.mark.parametrize("kind", ["binary", "dense"])
def test_row_split_matches_the_unsplit_kernel(kind):
    """One SER on cloglog rows where 30% of rows carry G and the rest only the rate term,
    two other effects and a per-row Gaussian variance in the offset (mixture law): the
    Fourier sums over the G rows alone
    (`RowSplit`) give the plain kernel's q, ELBO and null."""
    rng = np.random.default_rng(7)
    n, p = 120, 5
    X = (rng.random((n, p)) < 0.3) * 1.0 if kind == "binary" else rng.normal(size=(n, p))
    Xj = jnp.asarray(X - X.mean(axis=0))
    s = (rng.random(n) < 0.3) * 1.0
    y = (jnp.asarray(s), jnp.asarray(s), jnp.asarray(rng.normal(size=n)),
         jnp.asarray(np.where(s > 0, -np.inf, rng.normal(size=n))))
    others = [(np.full(p, 1.0 / p), 0.3 * rng.normal(size=p), np.full(p, 0.05))
              for _ in range(2)]
    offset = jnp.asarray(0.5 * rng.normal(size=n))
    ov = jnp.asarray(0.1 * rng.random(n))  # a per-row offset variance (covariate blocks)
    base = HazardRows()
    sm = CharFnSpectral()
    ref = sm.ref_for(base)
    out = {}
    for split in (False, True):
        design = sm.design(Xj)
        if split:
            design = sm.row_split(design, Xj, None, base, y)
            assert isinstance(design, RowSplit)
        aux = sm.build_spectral_aux(base, y, Xj, others, offset, design,
                                    (jnp.zeros(p), jnp.zeros(p)), offset_var=ov,
                                    keys=[0, 1], ntau=129)
        m, v, er, _, _ = glm_spectral_ser(design, aux, offset, 1.0, base, ref)
        out[split] = (m, v, er, spectral_null_loglik(aux, offset, base, ref))
    for a, b in zip(out[False], out[True]):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("cumulant", ["logistic", "cloglog"])
def test_expect_cumulant_cf_law_matches_gauss_hermite(cumulant):
    """`twogroup.expect_cumulant` under the CF form of a Gaussian offset law (no effects,
    the per-row variance alone; on the Mellin grid for cloglog) against 80-node GH, at
    shifts inside the window and far outside it."""
    from gibss.twogroup import OffsetLaw, expect_cumulant

    rng = np.random.default_rng(2)
    n = 40
    X = jnp.asarray(rng.normal(size=(n, 3)))
    sm = CharFnSpectral()
    V = 0.8
    law = OffsetLaw(**sm.sigmoid_law(X, [], sm.design(X), offset_var=V, cumulant=cumulant))
    c = jnp.asarray(np.r_[np.linspace(-8.0, 8.0, n - 2), 60.0, -80.0])
    nodes, wts = np.polynomial.hermite.hermgauss(80)
    gh = OffsetLaw(jnp.sqrt(2.0 * V), jnp.asarray(nodes)[:, None],
                   jnp.asarray(wts / np.sqrt(np.pi))[:, None])
    np.testing.assert_allclose(expect_cumulant(law, c, cumulant),
                               expect_cumulant(gh, c, cumulant), atol=1e-9)
