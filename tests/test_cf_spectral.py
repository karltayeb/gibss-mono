"""Spectral CAVI-in-Q2 effect update (`cf_spectral`): Newton in (m, s) on the fixed-grid
Fourier surrogate, under the null / plug-in / Gaussian reference, collapsed on two-level
designs, on the levels of few-valued designs (0/1/2 dosages) and the Chebyshev-in-x
collapse, per entry on general dense designs.

Ground truth is independent of every CF code path: the leave-one-out offset is a product
of small Gaussian mixtures, so enumerating its components and adding the effect's own
Gaussian gives each row's shift law as an explicit Gaussian mixture, and a high-order GH
rule integrates the cumulant against each component (the logistic softplus, or the
probit mixture the Gaussian reference runs under). The kernel's objective, its (m, s)
derivatives, its fixed point and the null must all match that enumeration, for every
reference.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import sparse as jsparse

from gibss._numerics import _ndtr
from gibss.cf_offset import CharFnOffset, _effect_cf
from gibss.cf_spectral import (
    MAX_LEVELS,
    CharFnSpectral,
    ChebDesign,
    DenseDesign,
    LevelDesign,
    TwoLevelDesign,
    Reference,
    SparseChebDesign,
    SparseDesign,
    _prepare,
    _spectral_terms,
    cheb_design,
    cheb_error,
    glm_spectral_ser_profiled,
    ser_profile_value,
    cheb_factor,
    cheb_factor_tail,
    dense_design,
    glm_spectral_ser,
    ladder_ntau,
    level_design,
    level_factor,
    ones_design,
    sparse_design,
    spectral_null_loglik,
    two_level_design,
)
from gibss import glm
from gibss.methods import fit_glm_susie
from gibss.response import (
    _PROBIT_MIXTURES,
    Bernoulli,
    Binomial,
    Poisson,
    Smoothed,
    TwoGroupMarginal,
)

jax.config.update("jax_enable_x64", True)

# E f(N(mu, var)) = sum_k GH_W_k f(mu + sqrt(2 var) GH_NODES_k): the trapezoid rule on
# e^{-z^2}, exponentially accurate for the analytic integrands here (120-node GH was 9e-8
# off at a sparse column's x^2 v ~ 13)
GH_NODES = np.linspace(-14.0, 14.0, 2001)
GH_W = np.exp(-GH_NODES**2) * (GH_NODES[1] - GH_NODES[0]) / np.sqrt(np.pi)
OV = 0.1  # homogeneous zero-mean Gaussian offset (the shared intercept's variance)

REFS = [Reference("null"), Reference("plugin"), Reference("gaussian", 8)]
REF_IDS = [r.kind for r in REFS]


def _gauss_A(mean, var, order=None):
    """E A(N(mean, var)): softplus by 120-node GH (exact to ~1e-13 for these scales), or
    the order-K probit mixture's closed form."""
    if order is None:
        z = mean[..., None] + np.sqrt(2.0 * var)[..., None] * GH_NODES
        return np.logaddexp(0.0, z) @ GH_W
    s, pi, _ = _PROBIT_MIXTURES[order]
    out = 0.0
    for sk, pk in zip(s, pi):
        r = np.sqrt(1.0 + sk**2 * var)
        zh = sk * mean / r
        cdf = np.asarray(_ndtr(jnp.asarray(zh)))
        pdf = np.exp(-0.5 * zh * zh) / np.sqrt(2.0 * np.pi)
        out = out + pk * (r / sk) * (zh * cdf + pdf)
    return out


def _problem(rng, layout, n=14, p=4, L=2):
    B = (rng.uniform(size=(n, p)) < 0.4).astype(float)
    B[0, :] = 1.0  # no empty column
    if layout in ("dense_continuous", "dense_cheb"):  # every entry distinct: no collapse
        B = rng.normal(size=(n, p)) * np.exp(rng.normal(size=p) * 0.5)
    if layout.startswith(("bcoo_continuous", "bcoo_cheb")):  # sparse, continuous values
        B = B * rng.normal(size=(n, p)) * np.exp(rng.normal(size=p) * 0.5)
    if "levels" in layout:  # a dosage: 0/1/2, one column 0/2 only, one column 0/1 only
        B = rng.integers(0, 3, size=(n, p)).astype(float)
        B[:, 1] = 2.0 * (B[:, 1] > 0)
        B[:, 2] = (B[:, 2] > 1) * 1.0
        B[:3, 0] = [0.0, 1.0, 2.0]  # every level present in column 0
    c = B.mean(0)
    others = []
    for _ in range(L):
        a = np.exp(rng.normal(size=p))
        others.append((a / a.sum(), rng.normal(size=p) * 1.2, np.exp(rng.normal(size=p)) * 0.3))
    centered = layout.endswith("centered")
    Xt = B - c if centered else B  # the design as the model sees it
    if layout.startswith("bcoo"):
        X = jsparse.BCOO.fromdense(jnp.asarray(B))
        colmean = jnp.asarray(c) if centered else None
    else:
        X, colmean = jnp.asarray(Xt), None
    eta = rng.normal(size=n) * 1.5 - 0.5
    return X, colmean, Xt, others, eta


def _brute(Xt, others, eta, s, m, sd, order=None):
    """sum_i s_i E A(eta_i - mean_i + o'_i + xt_ij b) per column j, b ~ N(m_j, sd_j^2),
    with o' the enumerated product mixture (+ N(0, OV)); eta carries the offset mean. `s`
    a list of `(s_r, c_r)` row components sums `s_r E A(... + c_r)` over them."""
    if isinstance(s, list):
        return sum(_brute(Xt, others, eta + c, sr, m, sd, order) for sr, c in s)
    n, p = Xt.shape
    mean = sum(Xt @ (a * mu) for a, mu, _ in others)
    out = np.zeros(p)
    for combo in itertools.product(*[range(p) for _ in others]):
        w, cm, cv = 1.0, np.zeros(n), np.full(n, OV)
        for (a, mu, var), cidx in zip(others, combo):
            w *= a[cidx]
            cm = cm + Xt[:, cidx] * mu[cidx]
            cv = cv + Xt[:, cidx] ** 2 * var[cidx]
        mu_tot = (eta - mean + cm)[:, None] + Xt * m[None, :]
        var_tot = cv[:, None] + Xt**2 * sd[None, :] ** 2
        out += w * (s[:, None] * _gauss_A(mu_tot, var_tot, order)).sum(0)
    return out


def _order(ref):
    return None if ref.logistic else ref.order


def _setup(layout, family, ref, seed=0):
    rng = np.random.default_rng(seed)
    X, colmean, Xt, others, eta = _problem(rng, layout)
    n, p = Xt.shape
    if family == "binomial":
        ntr = rng.integers(1, 5, size=n).astype(float)
        y = np.minimum(rng.poisson(1.0, size=n), ntr).astype(float)
        base, yleaf, s = Binomial(), (jnp.asarray(y), jnp.asarray(ntr)), ntr
    elif family == "twogroup":
        # llr = log f1/f0: A(eta + llr) - A(eta), with one row past the cut each way
        # (their logistic limit, y = 1 / y = 0)
        llr = rng.normal(0.5, 2.0, size=n)
        llr[1], llr[2] = 45.0, -45.0
        base, yleaf = TwoGroupMarginal(), jnp.asarray(llr)
        y_, comps = base.softplus_terms(yleaf)
        y = np.asarray(y_)
        s = [(np.broadcast_to(np.asarray(sr, dtype=float), (n,)),
              np.zeros(n) if cr is None else np.asarray(cr)) for sr, cr in comps]
    else:
        y = (rng.uniform(size=n) < 0.4).astype(float)
        base, yleaf, s = Bernoulli(), jnp.asarray(y), np.ones(n)
    sm = CharFnSpectral(reference=ref.kind, mixture_order=ref.order)
    design = sm.design(X, colmean)
    if "cheb" in layout:  # the Chebyshev-in-x collapse, converged
        design = cheb_design(design, 64)
    law = (jnp.full(p, 3.0), jnp.full(p, 2.0))  # generous reach for the grid
    aux = sm.build_spectral_aux(
        base, yleaf, X, [tuple(jnp.asarray(t) for t in e) for e in others],
        jnp.asarray(eta), design, law, offset_var=OV, colmean=colmean,
    )
    return {"Xt": Xt, "others": others, "eta": eta, "y": y, "s": s, "base": base,
            "design": design, "aux": aux, "sm": sm, "ref": ref}


LAYOUTS = ["dense01", "dense_centered", "bcoo", "bcoo_centered", "dense_continuous",
           "dense_cheb", "dense_levels", "dense_levels_centered", "bcoo_levels",
           "bcoo_levels_centered", "bcoo_continuous", "bcoo_continuous_centered",
           "bcoo_cheb", "bcoo_cheb_centered"]


def _skip_kink(layout, ref):
    """The Gaussian reference anchored at a centered sparse column's nonzero baseline has
    a kink in x (b floored at 0): the Chebyshev collapse is not used there
    (`CharFnSpectral.kernel_design` keeps the exact kernel)."""
    if layout == "bcoo_cheb_centered" and ref.kind == "gaussian":
        pytest.skip("kernel_design keeps the exact kernel here")


@pytest.mark.parametrize("ref", REFS, ids=REF_IDS)
@pytest.mark.parametrize("family", ["bernoulli", "binomial", "twogroup"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_terms_match_enumerated_mixture(layout, family, ref):
    """The surrogate (relative to its own b = 0 value) and all five (m, s)-derivative
    channels match the enumerated mixture, under every reference."""
    _skip_kink(layout, ref)
    P = _setup(layout, family, ref)
    rng = np.random.default_rng(1)
    p = P["Xt"].shape[1]
    m, sd = rng.normal(size=p) * 1.5, np.exp(rng.normal(size=p) * 0.5) * 0.7
    eta = jnp.asarray(P["eta"])
    pre, _ = _prepare(ref, P["design"], P["aux"], eta, P["base"])
    T = np.asarray(_spectral_terms(ref, P["design"], P["aux"], pre, jnp.asarray(m), jnp.asarray(sd)))
    T00 = np.asarray(_spectral_terms(ref, P["design"], P["aux"], pre, jnp.zeros(p), jnp.zeros(p)))[0]
    def F(mm, ss):
        return _brute(P["Xt"], P["others"], P["eta"], P["s"], mm, ss, _order(ref))
    base0 = F(np.zeros(p), np.zeros(p))
    np.testing.assert_allclose(T[0] - T00, F(m, sd) - base0, atol=1e-9)
    h = 1e-4
    d_m = (F(m + h, sd) - F(m - h, sd)) / (2 * h)
    d_s = (F(m, sd + h) - F(m, sd - h)) / (2 * h)
    d_mm = (F(m + h, sd) - 2 * F(m, sd) + F(m - h, sd)) / (h * h)
    d_ms = (F(m + h, sd + h) - F(m + h, sd - h) - F(m - h, sd + h) + F(m - h, sd - h)) / (4 * h * h)
    d_ss = (F(m, sd + h) - 2 * F(m, sd) + F(m, sd - h)) / (h * h)
    np.testing.assert_allclose(T[1], d_m, atol=1e-7)
    np.testing.assert_allclose(T[2], d_s, atol=1e-7)
    np.testing.assert_allclose(T[3], d_mm, atol=1e-5)
    np.testing.assert_allclose(T[4], d_ms, atol=1e-5)
    np.testing.assert_allclose(T[5], d_ss, atol=1e-5)


@pytest.mark.parametrize("ref", REFS, ids=REF_IDS)
@pytest.mark.parametrize("family", ["bernoulli", "binomial", "twogroup"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_kernel_is_the_q2_cavi_optimum(layout, family, ref):
    """The solved (m, s) is stationary for the brute-force ELBO, elbo_rel equals it, and
    the null matches the enumeration."""
    _skip_kink(layout, ref)
    P = _setup(layout, family, ref, seed=2)
    pv = 1.7
    eta = jnp.asarray(P["eta"])
    m, v, elbo_rel, _kl, err = glm_spectral_ser(P["design"], P["aux"], eta, pv, P["base"], ref)
    m, sd = np.asarray(m), np.sqrt(np.asarray(v))
    ytil = P["y"] @ P["Xt"]
    p = m.shape[0]
    def F(mm, ss):
        return _brute(P["Xt"], P["others"], P["eta"], P["s"], mm, ss, _order(ref))
    base0 = F(np.zeros(p), np.zeros(p))

    def elbo(mm, ss):
        kl_ = 0.5 * (np.log(pv / ss**2) + (ss**2 + mm**2) / pv - 1.0)
        return mm * ytil - (F(mm, ss) - base0) - kl_

    np.testing.assert_allclose(np.asarray(elbo_rel), elbo(m, sd), atol=1e-9)
    h = 1e-5
    np.testing.assert_allclose((elbo(m + h, sd) - elbo(m - h, sd)) / (2 * h), 0.0, atol=1e-6)
    np.testing.assert_allclose((elbo(m, sd + h) - elbo(m, sd - h)) / (2 * h), 0.0, atol=1e-6)
    assert P["sm"].grid_ok(err, v)  # the generous grid is converged
    want = P["y"] @ P["eta"] - base0[0]
    got = float(spectral_null_loglik(P["aux"], eta, P["base"], ref))
    assert abs(got - want) < 1e-8  # the absolute null rides the same grid (not ladder-checked)


@pytest.mark.parametrize("layout", ["bcoo_centered", "dense_continuous"])
def test_references_share_the_fixed_point(layout):
    """Null and plug-in references are two accountings of the same logistic surrogate:
    same (m, v) and log BF. The Gaussian reference runs under the order-8 probit mixture,
    which differs from the logistic by its table error (~1e-7 on the mean), no more."""
    sols = {}
    for ref in REFS:
        P = _setup(layout, "bernoulli", ref, seed=5)
        m, v, lbf, _, _ = glm_spectral_ser(P["design"], P["aux"], jnp.asarray(P["eta"]), 1.7,
                                           P["base"], ref)
        sols[ref.kind] = (np.asarray(m), np.asarray(v), np.asarray(lbf))
    for k in range(3):
        np.testing.assert_allclose(sols["plugin"][k], sols["null"][k], atol=1e-9)
        np.testing.assert_allclose(sols["gaussian"][k], sols["null"][k], atol=2e-5)


def _brute_gaussian(Xt, others, eta, s, m, sd):
    """The Gaussian-offset counterpart of `_brute`: each row's offset is N(0, V_i), V_i the
    product mixture's variance (+ OV)."""
    V = np.full(Xt.shape[0], OV)
    for a, mu, var in others:
        mean = Xt @ (a * mu)
        V = V + (Xt**2) @ (a * (mu**2 + var)) - mean**2
    mu_tot = eta[:, None] + Xt * m[None, :]
    return (s[:, None] * _gauss_A(mu_tot, V[:, None] + Xt**2 * sd[None, :] ** 2)).sum(0)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_gaussian_offset_law_matches_moment_matched_gaussian(layout):
    """offset_law="gaussian": the kernel optimizes the ELBO with each row's offset replaced
    by its moment-matched Gaussian, and its null is that Gaussian's."""
    rng = np.random.default_rng(8)
    X, colmean, Xt, others, eta = _problem(rng, layout)
    n, p = Xt.shape
    y = (rng.uniform(size=n) < 0.4).astype(float)
    sm = CharFnSpectral(offset_law="gaussian")
    design = sm.design(X, colmean)
    if "cheb" in layout:
        design = cheb_design(design, 64)
    aux = sm.build_spectral_aux(
        Bernoulli(), jnp.asarray(y), X, [tuple(jnp.asarray(t) for t in e) for e in others],
        jnp.asarray(eta), design, (jnp.full(p, 3.0), jnp.full(p, 2.0)), offset_var=OV,
        colmean=colmean,
    )
    pv = 1.7
    m, v, elbo_rel, _, _ = glm_spectral_ser(design, aux, jnp.asarray(eta), pv)
    m, sd = np.asarray(m), np.sqrt(np.asarray(v))
    s = np.ones(n)
    def F(mm, ss):
        return _brute_gaussian(Xt, others, eta, s, mm, ss)
    base0 = F(np.zeros(p), np.zeros(p))

    def elbo(mm, ss):
        kl = 0.5 * (np.log(pv / ss**2) + (ss**2 + mm**2) / pv - 1.0)
        return mm * (y @ Xt) - (F(mm, ss) - base0) - kl

    np.testing.assert_allclose(np.asarray(elbo_rel), elbo(m, sd), atol=1e-9)
    h = 1e-5
    np.testing.assert_allclose((elbo(m + h, sd) - elbo(m - h, sd)) / (2 * h), 0.0, atol=1e-6)
    null = float(spectral_null_loglik(aux, jnp.asarray(eta)))
    assert abs(null - (y @ eta - base0[0])) < 1e-9


@pytest.mark.parametrize("layout", LAYOUTS)
def test_sigmoid_law_matches_enumerated_mixture(layout):
    """`sigmoid_law`: E sigma(z + o) and the two-group marginal E[A(z + o + llr) - A(z
    + o)] under the exact product-mixture offset law (+ N(0, OV)) by the CF identity
    against the point-mass reference, at rows inside the window and far outside it."""
    from gibss.twogroup import OffsetLaw, expect_marginal, expect_sigmoid

    rng = np.random.default_rng(4)
    X, colmean, Xt, others, _ = _problem(rng, layout)
    n = Xt.shape[0]
    sm = CharFnSpectral()
    lawd = sm.sigmoid_law(
        X, [tuple(jnp.asarray(t) for t in e) for e in others], sm.design(X, colmean),
        offset_var=OV, colmean=colmean)
    z = np.r_[np.linspace(-9.0, 9.0, n - 3), 35.0, -60.0, 500.0]
    law = OffsetLaw(**lawd)
    got = np.asarray(expect_sigmoid(law, jnp.asarray(z)))
    llr = rng.normal(0.0, 3.0, size=n)
    got_m = np.asarray(expect_marginal(law, jnp.asarray(z), jnp.asarray(llr)))
    mean = sum(Xt @ (a * mu) for a, mu, _ in others)
    want = np.zeros(n)
    want_m = np.zeros(n)
    for combo in itertools.product(*[range(Xt.shape[1]) for _ in others]):
        w, cm, cv = 1.0, np.zeros(n), np.full(n, OV)
        for (a, mu, var), j in zip(others, combo):
            w *= a[j]
            cm = cm + Xt[:, j] * mu[j]
            cv = cv + Xt[:, j] ** 2 * var[j]
        zz = (z - mean + cm)[:, None] + np.sqrt(2.0 * cv)[:, None] * GH_NODES
        want += w * ((1.0 / (1.0 + np.exp(-zz))) @ GH_W)
        ell = np.logaddexp(0.0, zz + llr[:, None]) - np.logaddexp(0.0, zz)
        want_m += w * (ell @ GH_W)
    np.testing.assert_allclose(got, want, atol=1e-11)
    np.testing.assert_allclose(got_m, want_m, atol=1e-10)


def test_twogroup_softplus_terms():
    """The two-group row as softplus components: y eta - sum_r s_r A(eta + c_r) is the
    marginal A(eta + llr) - A(eta) exactly within the cut, and its logistic limit past it
    (the eta-free constant llr dropped)."""
    eta = np.linspace(-6, 6, 25)[:, None]
    base = TwoGroupMarginal()
    llr = np.array([-39.0, -3.0, 0.0, 0.7, 12.0, 39.0, 41.0, -41.0, 300.0])
    y, comps = base.softplus_terms(jnp.asarray(llr))
    rep_ = np.asarray(y) * eta - sum(
        np.asarray(sr) * np.logaddexp(0.0, eta + (0.0 if cr is None else np.asarray(cr)))
        for sr, cr in comps)
    exact = np.asarray(base.terms(jnp.asarray(eta), jnp.asarray(llr))[0])
    const = np.where(llr > base.llr_cut, llr, 0.0)
    np.testing.assert_allclose(rep_ + const, exact, atol=1e-12)
    with pytest.raises(TypeError, match="TwoGroupMarginal"):
        Smoothed(Poisson(), CharFnSpectral())


def test_two_level_design_detection():
    rng = np.random.default_rng(0)
    B = (rng.uniform(size=(20, 5)) < 0.3).astype(float)
    d = two_level_design(jnp.asarray(B - B.mean(0)))
    np.testing.assert_allclose(np.asarray(d.B), B * (B.std(0) > 0))
    assert d.rows.shape[0] == int((B * (B.std(0) > 0)).sum())
    assert two_level_design(jnp.asarray(rng.normal(size=(20, 5)))) is None
    # a column-scaled BCOO (one stored value per column, any sign): B is the 0/1 pattern,
    # the levels (-c_j, s_j - c_j)
    scale = np.array([2.0, -0.5, 1.0, 3.0, 0.25])
    c = (B * scale).mean(0)
    ds = two_level_design(jsparse.BCOO.fromdense(jnp.asarray(B * scale)), jnp.asarray(c))
    np.testing.assert_allclose(np.asarray(ds.B.todense()), B)
    np.testing.assert_allclose(np.asarray(ds.lo), -c)
    np.testing.assert_allclose(np.asarray(ds.hi), np.where(B.any(0), scale, 1.0) - c)
    # two stored values in one column, or a stored zero: not a scaled membership
    Bm = B.copy()
    Bm[np.argmax(B[:, 0]), 0] = 2.0
    assert two_level_design(jsparse.BCOO.fromdense(jnp.asarray(Bm))) is None
    Bz = jsparse.BCOO.fromdense(jnp.asarray(B))
    Bz = jsparse.BCOO((Bz.data.at[0].set(0.0), Bz.indices), shape=Bz.shape)
    assert two_level_design(Bz) is None
    sm = CharFnSpectral()
    assert isinstance(sm.design(jnp.asarray(rng.normal(size=(20, 5)))), DenseDesign)
    assert isinstance(sm.design(jsparse.BCOO.fromdense(jnp.asarray(2.0 * B))), TwoLevelDesign)
    # three values in a column: the level collapse takes it
    assert isinstance(sm.design(jsparse.BCOO.fromdense(jnp.asarray(Bm))), LevelDesign)
    # a continuous BCOO: the sparse per-entry design (no dense fill), baseline 0, or -c_j
    Xc = rng.normal(size=(20, 5)) * B
    ds = sm.design(jsparse.BCOO.fromdense(jnp.asarray(Xc)))
    assert isinstance(ds, SparseDesign) and ds.rows.shape[0] == int((Xc != 0).sum())
    np.testing.assert_allclose(np.asarray(ds.base), 0.0)
    np.testing.assert_allclose(np.asarray(ds.lo), np.minimum(Xc.min(0), 0.0))
    c = Xc.mean(0)
    dc = sparse_design(jsparse.BCOO.fromdense(jnp.asarray(Xc)), jnp.asarray(c))
    dense = np.zeros_like(Xc) + np.asarray(dc.base)[None, :]
    dense[np.asarray(dc.rows), np.asarray(dc.cols)] = np.asarray(dc.vals)
    np.testing.assert_allclose(dense, Xc - c, atol=1e-14)
    np.testing.assert_allclose(np.asarray(dc.hi), (Xc - c).max(0), atol=1e-14)
    one = ones_design(7)
    assert one.rows.shape == (7,) and float(one.lo[0]) == 0.0 and float(one.hi[0]) == 1.0
    assert ladder_ntau(33) == 33 and ladder_ntau(34) == 65 and ladder_ntau(5) == 33


def test_level_design_detection():
    rng = np.random.default_rng(3)
    n, p = 40, 6
    X = rng.integers(0, 3, size=(n, p)).astype(float)
    X[:, 4] = 2.0 * (X[:, 4] > 0)  # {0, 2}: two values, but not 0/1
    X[:, 5] = 0.0
    X[:5, 5] = 1.0  # a sparse 0/1 column: its mode is 0
    d = level_design(X)
    assert d.K == 3 and d.parts is None and d.idx.dtype == jnp.int8
    lev, act = np.asarray(d.levels), np.asarray(d.active).astype(bool)
    for j in range(p):
        vals, counts = np.unique(X[:, j], return_counts=True)
        assert lev[0, j] == vals[np.argmax(counts)]  # baseline = the mode
        assert set(lev[:, j][act[:, j]]) == set(vals)
        assert np.all(lev[:, j][~act[:, j]] == lev[0, j])  # absent slots repeat the base
    # the index matrix reproduces X, and the support set is every off-baseline entry
    idx = np.asarray(d.idx)
    np.testing.assert_allclose(np.take_along_axis(lev, idx, axis=0), X)
    assert d.rows.shape[0] == int((idx != 0).sum())
    np.testing.assert_allclose(np.asarray(d.lo), X.min(0))
    np.testing.assert_allclose(np.asarray(d.hi), X.max(0))
    # BCOO: the stored values are the levels, the implicit zero the baseline; colmean shifts
    c = X.mean(0)
    db = level_design(jsparse.BCOO.fromdense(jnp.asarray(X)), colmean=jnp.asarray(c))
    assert db.K == 3 and db.idx is None and len(db.parts) == 2
    assert sum(int(pt.nse) for pt in db.parts) == int((X != 0).sum())
    np.testing.assert_allclose(np.asarray(db.levels), np.array([0.0, 1.0, 2.0])[:, None] - c[None, :])
    np.testing.assert_allclose(np.asarray(db.parts[0].todense()), X == 1.0)
    np.testing.assert_allclose(np.asarray(db.parts[1].todense()), X == 2.0)
    assert np.asarray(db.active)[2, 5] == 0.0 and np.asarray(db.active)[1, 4] == 0.0
    np.testing.assert_allclose(np.asarray(db.hi), X.max(0) - c)
    # too many values: None (dense falls through to DenseDesign; BCOO raises in design())
    assert level_design(rng.normal(size=(n, p))) is None
    many = np.arange(n * p).reshape(n, p) % (MAX_LEVELS + 1)
    assert level_design(many.astype(float)) is None
    assert level_design(np.where(many < MAX_LEVELS, many, 0).astype(float)) is not None


@pytest.mark.parametrize("centered", [False, True], ids=["raw", "centered"])
@pytest.mark.parametrize("ref", REFS, ids=REF_IDS)
def test_sparse_continuous_kernel_equals_dense(ref, centered):
    """On a sparse continuous design the per-entry sparse kernel (baseline + stored
    entries) is the exact dense kernel, and the sparse Chebyshev collapse (row total +
    stored-entry correction) is the dense collapse at the same N: same solve, log BF and
    aliasing estimate, on the same aux. `kernel_design` picks the sparse collapse, except
    for the Gaussian reference on a centered design (its anchor's kink)."""
    rng = np.random.default_rng(12)
    n, p = 300, 8
    mask = rng.uniform(size=(n, p)) < 0.2
    B = mask * rng.normal(size=(n, p)) * np.exp(rng.normal(size=p) * 0.5)
    c = B.mean(0)
    Xs = jsparse.BCOO.fromdense(jnp.asarray(B))
    Xt = B - c if centered else B
    colmean = jnp.asarray(c) if centered else None
    y = jnp.asarray((rng.uniform(size=n) < 0.3).astype(float))
    eta = jnp.asarray(rng.normal(size=n) * 0.7 - 0.8)
    others = []
    for _ in range(2):
        a = np.exp(rng.normal(size=p))
        others.append((jnp.asarray(a / a.sum()), jnp.asarray(rng.normal(size=p)),
                       jnp.asarray(np.exp(rng.normal(size=p)) * 0.2)))
    # the ladder's mechanics, uncapped (at n = 300 the default cap stops at N = 64)
    sm = CharFnSpectral(reference=ref.kind, mixture_order=ref.order, cheb_min_gain=0)
    ds = sm.design(Xs, colmean)
    dd = dense_design(jnp.asarray(Xt))
    assert isinstance(ds, SparseDesign)
    law = (jnp.full(p, 2.0), jnp.full(p, 1.0))
    aux = sm.build_spectral_aux(Bernoulli(), y, Xs, others, eta, ds, law, offset_var=OV,
                                colmean=colmean)
    pairs = [(ds, dd)]
    if not (centered and ref.kind == "gaussian"):
        pairs.append((cheb_design(ds, 32), cheb_design(dd, 32)))
    for a, b in pairs:
        got = glm_spectral_ser(a, aux, eta, 1.3, Bernoulli(), ref)
        want = glm_spectral_ser(b, aux, eta, 1.3, Bernoulli(), ref)
        for g, w in zip(got[:3], want[:3]):
            np.testing.assert_allclose(np.asarray(g), np.asarray(w), atol=1e-10)
        np.testing.assert_allclose(np.asarray(got[4]), np.asarray(want[4]), atol=1e-12)
    kd = sm.kernel_design(ds, aux, Bernoulli(), law)
    want_type = SparseDesign if (centered and ref.kind == "gaussian") else SparseChebDesign
    assert isinstance(kd, want_type)


def test_sparse_continuous_fit_equals_dense():
    """The front door on a continuous BCOO design (implicitly centered) reaches the dense
    fit of the same matrix (eagerly centered), sweep for sweep: the Chebyshev collapse on
    both, the exact sparse CF factor against the dense Chebyshev factor (within
    `cheb_tol`)."""
    rng = np.random.default_rng(13)
    n, p = 250, 12
    B = (rng.uniform(size=(n, p)) < 0.25) * (1.0 + rng.exponential(size=(n, p)))
    beta = np.zeros(p)
    beta[[3, 7]] = [1.0, -1.2]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(B @ beta - 0.5)))).astype(float)
    # the same 3 sweeps on both (tol 0: no early stop): parity of the iterates answers
    # the layout question without converging either fit
    kw = {"L": 3, "max_iter": 3, "tol": 0.0, "method": "cf_cavi_spectral",
          "prior_variance_method": "em"}  # the layout question, not the sigma^2 search
    dense = fit_glm_susie(jnp.asarray(B), y, **kw)
    sparse = fit_glm_susie(jsparse.BCOO.fromdense(jnp.asarray(B)), y, **kw)

    def flm(st):
        return np.stack([np.asarray(e.feature_log_marginal) for e in st.single_effects])

    np.testing.assert_allclose(flm(sparse), flm(dense), atol=1e-6)
    np.testing.assert_allclose(np.asarray(sparse.pip), np.asarray(dense.pip), atol=1e-7)
    assert sparse.pip[3] > 0.9 and sparse.pip[7] > 0.9


def test_scaled_membership_fit_equals_dense():
    """A column-scaled 0/1 BCOO (`x_ij = s_j B_ij`) takes the two-level collapse and
    reaches the dense fit of the same matrix (also two-level), sweep for sweep."""
    rng = np.random.default_rng(14)
    n, p = 250, 12
    B = (rng.uniform(size=(n, p)) < 0.25).astype(float)
    X = B * np.exp(rng.normal(size=p))  # e.g. 1/sqrt(set size) per column
    beta = np.zeros(p)
    beta[[3, 7]] = [1.5, -1.5] / X.max(0)[[3, 7]]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(X @ beta - 0.5)))).astype(float)
    Xs = jsparse.BCOO.fromdense(jnp.asarray(X))
    assert isinstance(CharFnSpectral().design(Xs), TwoLevelDesign)
    kw = {"L": 3, "max_iter": 3, "tol": 0.0, "method": "cf_cavi_spectral",
          "prior_variance_method": "em"}
    dense = fit_glm_susie(jnp.asarray(X), y, **kw)
    sparse = fit_glm_susie(Xs, y, **kw)

    def flm(st):
        return np.stack([np.asarray(e.feature_log_marginal) for e in st.single_effects])

    np.testing.assert_allclose(flm(sparse), flm(dense), atol=1e-6)
    np.testing.assert_allclose(np.asarray(sparse.pip), np.asarray(dense.pip), atol=1e-7)


@pytest.mark.parametrize("ref", REFS, ids=REF_IDS)
def test_level_collapse_equals_the_exact_dense_kernel(ref):
    """On a 0/1/2 design the level collapse, dense or BCOO, gives the exact per-entry
    kernel's sums (and null) to roundoff; so does the level CF factor."""
    rng = np.random.default_rng(11)
    n, p = 300, 8
    X = rng.integers(0, 3, size=(n, p)).astype(float)
    X[:, 0] = 2.0 * (X[:, 0] > 0)
    y = jnp.asarray((rng.uniform(size=n) < 0.3).astype(float))
    eta = jnp.asarray(rng.normal(size=n) * 0.7 - 0.8)
    a = np.exp(rng.normal(size=p))
    others = [(jnp.asarray(a / a.sum()), jnp.asarray(rng.normal(size=p) * 0.5),
               jnp.asarray(np.exp(rng.normal(size=p)) * 0.1))]
    sm = CharFnSpectral(reference=ref.kind, mixture_order=ref.order, dense_kernel="exact")
    m = jnp.asarray(np.linspace(-1.2, 1.2, p))
    v = jnp.full(p, 3e-2)
    s = jnp.sqrt(v)
    exact = dense_design(jnp.asarray(X))
    aux = sm.build_spectral_aux(Bernoulli(), y, jnp.asarray(X), others, eta, exact, (m, v))
    zero = jnp.zeros(p)

    def rel(d, pre_d):  # the value channel is defined up to the anchor's constant: take
        T = np.array(_spectral_terms(ref, d, aux, pre_d, m, s))  # it relative to the null
        T[0] -= np.asarray(_spectral_terms(ref, d, aux, pre_d, zero, zero))[0]
        return T

    pre, ytil = _prepare(ref, exact, aux, eta, Bernoulli())
    T_exact = rel(exact, pre)
    Xb = jsparse.BCOO.fromdense(jnp.asarray(X))
    for d in (level_design(X), level_design(Xb)):
        assert isinstance(d, LevelDesign)
        pre_l, ytil_l = _prepare(ref, d, aux, eta, Bernoulli())
        np.testing.assert_allclose(rel(d, pre_l), T_exact, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(np.asarray(ytil_l), np.asarray(ytil), rtol=1e-12)
        f = level_factor(d, *others[0], aux.tau)
        np.testing.assert_allclose(np.asarray(f), np.asarray(_effect_cf((jnp.asarray(X),) + others[0], aux.tau)),
                                   rtol=1e-12, atol=1e-12)
    # and the smoother picks the level collapse for both layouts (centered too)
    assert isinstance(sm.design(jnp.asarray(X - X.mean(0))), LevelDesign)
    assert isinstance(sm.design(Xb, jnp.asarray(X.mean(0))), LevelDesign)


def test_dosage_fit_bcoo_equals_dense_and_matches_cf_cavi():
    """The front door on a 0/1/2 dosage: the BCOO and dense designs both collapse over
    levels and give the same fit; it agrees with the generic CF-table CAVI."""
    rng = np.random.default_rng(12)
    n, p, causal = 400, 10, 2
    maf = rng.uniform(0.1, 0.4, size=p)
    X = (rng.binomial(2, maf, size=(n, p))).astype(float)
    y = rng.binomial(1, 1 / (1 + np.exp(-(-1.0 + 1.2 * X[:, causal])))).astype(float)
    kw = dict(L=2, max_iter=8)
    for method in ("cf_cavi_spectral", "spectral_point_offset", "spectral_gaussian_offset"):
        dense = fit_glm_susie(X, y, method=method, **kw)
        bcoo = fit_glm_susie(jsparse.BCOO.fromdense(jnp.asarray(X)), y, method=method, **kw)
        for ea, eb in zip(dense.single_effects, bcoo.single_effects):
            np.testing.assert_allclose(np.asarray(ea.alpha), np.asarray(eb.alpha), atol=1e-9)
            np.testing.assert_allclose(np.asarray(ea.mu), np.asarray(eb.mu), atol=1e-8)
            fa, fb = np.asarray(ea.feature_log_marginal), np.asarray(eb.feature_log_marginal)
            np.testing.assert_allclose(fa, fb, atol=1e-8)
        assert float(dense.single_effects[0].alpha[causal]) > 0.95
    # cf_cavi estimates the prior variance by the E[b^2] step: the same here (the question
    # is the kernel, and the profiled default has its own fixed point)
    spec = fit_glm_susie(jsparse.BCOO.fromdense(jnp.asarray(X)), y, method="cf_cavi_spectral",
                         prior_variance_method="em", **kw)
    cf = fit_glm_susie(X, y, method="cf_cavi", **kw)
    for ea, eb in zip(spec.single_effects, cf.single_effects):
        np.testing.assert_allclose(np.asarray(ea.alpha), np.asarray(eb.alpha), atol=1e-4)
        np.testing.assert_allclose(np.asarray(ea.mu), np.asarray(eb.mu), atol=1e-3)


@pytest.mark.parametrize("ref", REFS, ids=REF_IDS)
def test_dense_blocking_is_exact(ref):
    """Column blocks (with zero padding in the last) give the same sums as one block."""
    P = _setup("dense_continuous", "binomial", ref, seed=9)
    Xt = jnp.asarray(P["Xt"])
    n, p = Xt.shape
    rng = np.random.default_rng(2)
    m, s = jnp.asarray(rng.normal(size=p)), jnp.asarray(np.exp(rng.normal(size=p) * 0.5))
    eta = jnp.asarray(P["eta"])
    outs = []
    for d in (dense_design(Xt), dense_design(Xt, block_elems=3 * n)):
        pre, ytil = _prepare(ref, d, P["aux"], eta, P["base"])
        outs.append((np.asarray(_spectral_terms(ref, d, P["aux"], pre, m, s)), np.asarray(ytil)))
    assert dense_design(Xt, block_elems=3 * n).Xb.shape == (2, n, 2)
    np.testing.assert_allclose(outs[1][0], outs[0][0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(outs[1][1], outs[0][1], rtol=1e-12, atol=1e-12)


def _continuous_problem(seed, ref=Reference(), n=300, p=8):
    """A dense continuous design with the other effects' offset CF and a spread of
    effect sizes, for the Chebyshev collapse."""
    rng = np.random.default_rng(seed)
    X = jnp.asarray(rng.standard_t(5, size=(n, p)))
    y = jnp.asarray((rng.uniform(size=n) < 0.3).astype(float))
    eta = jnp.asarray(rng.normal(size=n) * 0.7 - 0.8)
    others = [(jnp.full(p, 1.0 / p), jnp.zeros(p), jnp.full(p, 0.05))]
    # the ladder's mechanics, uncapped (at n = 300 the default cap stops at N = 64)
    sm = CharFnSpectral(reference=ref.kind, mixture_order=ref.order, cheb_min_gain=0)
    design = sm.design(X)
    m = jnp.asarray(np.linspace(-1.5, 1.5, p))
    v = jnp.full(p, 2e-3)
    aux = sm.build_spectral_aux(Bernoulli(), y, X, others, eta, design, (m, v))
    return sm, design, aux, eta, m, v


@pytest.mark.parametrize("ref", REFS, ids=REF_IDS)
def test_cheb_collapse_converges_and_the_estimate_bounds_its_error(ref):
    """The N-node collapse converges to the per-entry sums, and `cheb_error` bounds the
    actual error of the value, score and s-gradient channels at every N."""
    _sm, design, aux, eta, m, v = _continuous_problem(10, ref)
    s = jnp.sqrt(v)
    pre, ytil = _prepare(ref, design, aux, eta, Bernoulli())
    exact = np.asarray(_spectral_terms(ref, design, aux, pre, m, s))
    sw = jnp.ones(aux.phi.shape[0])
    if ref.kind == "null":
        zeta = jnp.zeros_like(aux.phi.real)
    elif ref.kind == "plugin":
        zeta = jnp.ones_like(aux.phi.real)
    else:
        zeta = jnp.exp(-0.5 * aux.V[:, None] * aux.tau[None, :] ** 2)
    wabs = (jnp.abs(aux.phi) + zeta).T @ sw  # sum_i s_i (|W_ik| + |Z_ik|)
    errs = []
    for N in (8, 16, 32, 64, 96):
        cd = cheb_design(design, N)
        prc, ytc = _prepare(ref, cd, aux, eta, Bernoulli())
        got = np.asarray(_spectral_terms(ref, cd, aux, prc, m, s))
        actual = np.abs(got - exact)[:3]
        est = np.asarray(cheb_error(cd, aux, wabs, m, s))[:3]
        assert np.all(actual <= est + 1e-11), N
        np.testing.assert_allclose(np.asarray(ytc), np.asarray(ytil), rtol=1e-13)  # exact
        errs.append(actual[0].max())
    assert errs[0] > 1e-4 and errs[-1] < 1e-10


def test_cheb_factor_converges_and_the_tail_bounds_its_error():
    """An effect's offset CF factor by the Chebyshev collapse over the features matches the
    exact feature scan, within the tail bound at every N (per row, per frequency), also
    for a near-zero-alpha feature whose phase the series does not resolve."""
    _sm, design, aux, _eta, m, _v = _continuous_problem(12)
    rng = np.random.default_rng(3)
    p = m.shape[0]
    a = np.exp(rng.normal(size=p) * 2.0)
    alpha, mu, var = jnp.asarray(a / a.sum()), jnp.asarray(rng.normal(size=p)), jnp.full(p, 0.02)
    X = design.Xb.transpose(1, 0, 2).reshape(design.Xb.shape[1], -1)[:, :p]
    exact = np.asarray(_effect_cf((X, alpha, mu, var), aux.tau))
    errs = []
    for N in (8, 16, 32, 64):
        cd = cheb_design(design, N)
        err = np.abs(np.asarray(cheb_factor(cd, alpha, mu, var, aux.tau)) - exact).max(0)
        tail = np.asarray(cheb_factor_tail(cd, alpha, mu, var, aux.tau))
        assert np.all(err <= tail + 1e-13)
        errs.append(err.max())
    # feature 1 (alpha ~ 1e-4, mu 3.3 on a wide column) needs ~220 nodes at Tmax, so it
    # still leaves alpha_1 * O(1) at N = 64; the bound above reports it
    assert errs[0] > 1e-1 and 1e-6 < errs[-1] < 1e-3


def test_kernel_design_ladder():
    """N grows with the effect size, never shrinks below the floor, and past the ladder
    (or with dense_kernel="exact") the per-entry kernel runs."""
    sm, design, aux, _eta, m, v = _continuous_problem(11)
    p = m.shape[0]
    small = sm.kernel_design(design, aux, Bernoulli(), (0.05 * m, v))
    big = sm.kernel_design(design, aux, Bernoulli(), (m, v))
    assert isinstance(small, ChebDesign) and isinstance(big, ChebDesign)
    assert small.theta.shape[0] < big.theta.shape[0]
    again = sm.kernel_design(design, aux, Bernoulli(), (0.05 * m, v), floor=big)
    assert again is big  # the same design back: the solve stands
    huge = sm.kernel_design(design, aux, Bernoulli(), (jnp.full(p, 60.0), v))
    assert isinstance(huge, DenseDesign)
    exact = CharFnSpectral(dense_kernel="exact")
    assert exact.kernel_design(design, aux, Bernoulli(), (m, v)) is design
    with pytest.raises(ValueError, match="dense_kernel"):
        CharFnSpectral(dense_kernel="cheb")
    with pytest.raises(ValueError, match="kind"):
        CharFnSpectral(reference="plug-in")


def test_ladder_stops_where_the_collapse_stops_paying():
    """`cheb_min_gain` skips rungs with N > n / cheb_min_gain: a law that needs a fine
    interpolant gets the exact kernel on a small design (the collapse would cost more than
    it saves) and the collapse when the cap is lifted."""
    sm, design, aux, _eta, m, v = _continuous_problem(11)
    n = aux.phi.shape[0]
    uncapped = replace(sm, cheb_min_gain=0).kernel_design(design, aux, Bernoulli(), (m, v))
    N = uncapped.theta.shape[0]
    assert isinstance(uncapped, ChebDesign)
    capped = replace(sm, cheb_min_gain=n / N * 2).kernel_design(design, aux, Bernoulli(),
                                                                 (m, v))
    assert isinstance(capped, DenseDesign)
    with pytest.raises(ValueError, match="cheb_min_gain"):
        CharFnSpectral(cheb_min_gain=-1.0)


def _separated(rng, n=300, p=6):
    B = (rng.uniform(size=(n, p)) < 0.2).astype(float)
    y = (rng.uniform(size=n) < 0.3).astype(float)
    y[B[:, 0] > 0] = 0.0  # column 0 is separated: the data push m_0 toward -inf
    X = jsparse.BCOO.fromdense(jnp.asarray(B))
    eta = jnp.asarray(rng.normal(size=n) - 1.0)
    others = [(jnp.full(p, 1.0 / p), jnp.zeros(p), jnp.full(p, 0.1))]
    return X, y, eta, others


def _solve(X, y, eta, others, law, sm, pv, ntau=None, init=None):
    design = sm.design(X)
    aux = sm.build_spectral_aux(Bernoulli(), jnp.asarray(y), X, others, eta, design, law, ntau=ntau)
    return aux, design, glm_spectral_ser(design, aux, eta, pv, Bernoulli(), sm.ref, init=init)


@pytest.mark.parametrize("ref", REFS, ids=REF_IDS)
def test_separated_column_reaches_the_stationary_point(ref):
    """At a large prior variance the plain Newton map 2-cycles on a separated column (the
    curvature collapses as |m| grows, s jumps toward sqrt(pv), it recovers); the ELBO
    line search must land on the true stationary point, the same one on any adequate
    grid."""
    rng = np.random.default_rng(4)
    X, y, eta, others = _separated(rng)
    pv = 400.0
    p = X.shape[1]
    sols = []
    for law_m in (12.0, 200.0):
        sm = CharFnSpectral(reference=ref.kind, mixture_order=ref.order)
        aux, design, (m, v, lbf, _, _) = _solve(
            X, y, eta, others, (jnp.full(p, law_m), jnp.ones(p)), sm, pv
        )
        s = jnp.sqrt(v)
        pre, ytil = _prepare(ref, design, aux, eta, Bernoulli())
        t = np.asarray(_spectral_terms(ref, design, aux, pre, m, s))
        m, s = np.asarray(m), np.asarray(s)
        np.testing.assert_allclose(np.asarray(ytil) - t[1] - m / pv, 0.0, atol=1e-9)  # d/dm
        np.testing.assert_allclose(-t[2] - s / pv + 1.0 / s, 0.0, atol=1e-9)  # d/ds
        sols.append((m, np.asarray(lbf)))
    assert sols[0][0][0] < -15.0
    np.testing.assert_allclose(sols[0][1], sols[1][1], atol=1e-7)


@pytest.mark.parametrize("ref", REFS, ids=REF_IDS)
def test_grid_ladder_detects_and_cures_aliasing(ref):
    """A grid sized for m = 0 aliases once the separated column's |m| is known: the
    measured aliasing flags it, climbing the ladder (the engine's loop) cures it, and
    the result agrees with a grid sized generously up front. The estimate bounds the
    actual error on every rung."""
    rng = np.random.default_rng(4)
    X, y, eta, others = _separated(rng)
    pv = 400.0
    p = X.shape[1]
    sm = CharFnSpectral(reference=ref.kind, mixture_order=ref.order)
    big = CharFnSpectral(reference=ref.kind, mixture_order=ref.order)
    _, _, (m3, v3, lbf3, _, _) = _solve(X, y, eta, others, (jnp.full(p, 200.0), jnp.ones(p)), big, pv)
    law = (jnp.zeros(p), jnp.full(p, 1e-6))
    aux, design, (m, v, lbf, _, err) = _solve(X, y, eta, others, law, sm, pv)
    assert not sm.grid_ok(err, v)
    first = aux.tau.shape[0]
    ntau = first
    for _ in range(sm.max_refits):  # the engine's ladder (glm._spectral_solve)
        ntau = 2 * (ntau - 1) + 1
        aux, design, (m, v, lbf, _, err) = _solve(X, y, eta, others, (m, v), sm, pv, ntau=ntau, init=(m, v))
        actual = abs(float(lbf[0]) - float(lbf3[0]))
        assert actual <= max(float(jnp.max(err[0])), 1e-9) * 10.0 + 1e-9
        if sm.grid_ok(err, v):
            break
    else:
        raise AssertionError("the ladder never covered the solved reach")
    assert aux.tau.shape[0] > first
    np.testing.assert_allclose(np.asarray(lbf), np.asarray(lbf3), atol=1e-7)
    np.testing.assert_allclose(np.asarray(m), np.asarray(m3), atol=1e-6)


def test_non_null_references_alias_less():
    """The point of a non-null reference: on the same coarse grid the Fourier sum's
    aliasing scales with the residual it carries. At 33 nodes the plug-in residual
    (the gIBSS plug-in error) aliases less than the null residual (the whole evidence),
    and the Gaussian residual (the offset's non-Gaussian part, under a kernel whose
    Gaussian tail shortens Tmax) by orders of magnitude less. The measured estimate
    never under-reports the actual error on a certified rung, and no reference settles
    on a finer rung than the null one."""
    rng = np.random.default_rng(6)
    B, y = _sparse_logit(rng, 400, 30)
    X = jsparse.BCOO.fromdense(jnp.asarray(B))
    eta = jnp.asarray(rng.normal(size=400) * 2.5)
    p = B.shape[1]
    others = [(jnp.full(p, 1.0 / p), jnp.asarray(rng.normal(size=p)), jnp.full(p, 0.2))]
    law = (jnp.zeros(p), jnp.ones(p))
    coarse, settled = {}, {}
    for ref in REFS:
        fresh = lambda: CharFnSpectral(reference=ref.kind, mixture_order=ref.order)  # noqa: E731
        # (the ntau ratchet is per instance: a fixed-rung solve needs a fresh smoother)
        _, _, (_, _, lbf_fine, _, _) = _solve(X, y, eta, others, law, fresh(), 1.0, ntau=2049)
        _, _, (_, _, lbf33, _, _) = _solve(X, y, eta, others, law, fresh(), 1.0, ntau=33)
        coarse[ref.kind] = float(jnp.max(jnp.abs(lbf33 - lbf_fine)))
        sm = fresh()
        ntau = 33
        for _ in range(8):
            aux, _design, (m, v, lbf, _, err) = _solve(X, y, eta, others, law, sm, 1.0, ntau=ntau)
            if sm.grid_ok(err, v):
                break
            ntau = 2 * (ntau - 1) + 1
        settled[ref.kind] = aux.tau.shape[0]
        actual = float(jnp.max(jnp.abs(lbf - lbf_fine)))
        assert actual <= sm.alias_tol + 1e-10, (ref.kind, actual)
    assert coarse["null"] > 1e-6
    assert coarse["plugin"] < 0.5 * coarse["null"]
    assert coarse["gaussian"] < 1e-2 * coarse["null"]
    assert settled["plugin"] <= settled["null"] and settled["gaussian"] <= settled["null"]


def _sparse_logit(rng, n, p, d=0.08):
    B = (rng.uniform(size=(n, p)) < d).astype(float)
    beta = np.zeros(p)
    beta[[3, 7]] = [2.5, -2.2]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(B @ beta - 1.5)))).astype(float)
    return B, y


def _continuous_logit(rng, n, p):
    X = rng.normal(size=(n, p))
    beta = np.zeros(p)
    beta[[3, 7]] = [1.2, -1.0]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(X @ beta - 0.5)))).astype(float)
    return X, y


@pytest.mark.parametrize(
    "layout",
    [
        pytest.param("dense", marks=pytest.mark.slow),
        pytest.param("bcoo", marks=pytest.mark.slow),
        "bcoo_uncentered",
        "dense_continuous",
        pytest.param("dense_continuous_exact", marks=pytest.mark.slow),
    ],
)
def test_fit_matches_high_accuracy_cf_cavi(layout):
    """The same CAVI-in-Q2 map as cf_cavi. At its defaults (M=48 table, GH15) cf_cavi is
    ~1e-4 nats off in the log marginal; refined (M=200, GH51) it is the reference the
    spectral fit must match. Two implementations of one map agree iterate for iterate from
    the same start, so 3 sweeps (tol 0: no early stop) answer the fixed-point question
    without converging either fit -- here to ~1e-11."""
    rng = np.random.default_rng(5)
    if layout.startswith("dense_continuous"):
        B, y = _continuous_logit(rng, 200, 15)
    else:
        B, y = _sparse_logit(rng, 200, 15)
    X = jsparse.BCOO.fromdense(jnp.asarray(B)) if layout.startswith("bcoo") else jnp.asarray(B)
    kw = {"L": 3, "max_iter": 3, "tol": 0.0, "center": layout != "bcoo_uncentered"}
    ref = fit_glm_susie(
        X, y, family=Smoothed(Bernoulli(), CharFnOffset(M=200, residual_order=None)),
        variational_family="gaussian", effect_quadrature_points=51, **kw,
    )
    default = fit_glm_susie(X, y, method="cf_cavi", **kw)
    # the references take the E[b^2] step; so does the spectral fit (same fixed point)
    if layout == "dense_continuous_exact":
        spec = fit_glm_susie(
            X, y, family=Smoothed(Bernoulli(), CharFnSpectral(dense_kernel="exact")),
            variational_family="gaussian", prior_variance_method="em", **kw,
        )
    else:
        spec = fit_glm_susie(X, y, method="cf_cavi_spectral", prior_variance_method="em", **kw)
    def flm(st):
        return np.stack([np.asarray(e.feature_log_marginal) for e in st.single_effects])
    np.testing.assert_allclose(flm(spec), flm(ref), atol=1e-8)
    np.testing.assert_allclose(np.asarray(spec.pip), np.asarray(ref.pip), atol=1e-9)
    np.testing.assert_allclose(
        float(spec.family_state.intercept_value), float(ref.family_state.intercept_value),
        atol=1e-9,
    )
    np.testing.assert_allclose(flm(default), flm(ref), atol=5e-3)  # the default's table error
    assert spec.pip[3] > 0.9


@pytest.mark.parametrize("method", ["cf_cavi_spectral_plugin", "cf_cavi_spectral_gaussref"])
def test_fit_with_non_null_reference_matches_the_null_reference(method):
    """The reference presets reach the null-reference fit: the plug-in one to roundoff,
    the Gaussian one to the probit-mixture table error."""
    rng = np.random.default_rng(5)
    B, y = _sparse_logit(rng, 200, 15)
    X = jsparse.BCOO.fromdense(jnp.asarray(B))
    kw = {"L": 3, "max_iter": 3, "tol": 0.0, "center": True}  # iterate parity, as above
    null = fit_glm_susie(X, y, method="cf_cavi_spectral", **kw)
    other = fit_glm_susie(X, y, method=method, **kw)
    def flm(st):
        return np.stack([np.asarray(e.feature_log_marginal) for e in st.single_effects])
    tol = 1e-6 if method.endswith("plugin") else 5e-4
    np.testing.assert_allclose(flm(other), flm(null), atol=tol)
    np.testing.assert_allclose(np.asarray(other.pip), np.asarray(null.pip), atol=tol)


@pytest.mark.slow
@pytest.mark.parametrize("extra", ["random_intercept", "covariates", "binomial"])
def test_fit_matches_reference_with_model_extras(extra):
    """The extras that change the offset or the cumulant: a random intercept (its per-row
    variance folds into the CF), fixed covariates (the shared factor keeps the table path),
    and Binomial trials (the per-row cumulant scale)."""
    rng = np.random.default_rng(7)
    B, y = _sparse_logit(rng, 400, 40)
    X = jsparse.BCOO.fromdense(jnp.asarray(B))
    kw = {"L": 3, "max_iter": 60, "tol": 1e-7}
    base = Bernoulli()
    if extra == "random_intercept":
        kw.update(random_intercept=True, random_intercept_variance=0.5)
    elif extra == "covariates":
        kw.update(covariates=rng.normal(size=(400, 2)))
    else:
        tr = rng.integers(1, 6, size=400).astype(float)
        y = rng.binomial(tr.astype(int), 0.2 + 0.6 * y).astype(float)
        kw.update(trials=tr)
        base = Binomial()
    ref = fit_glm_susie(
        X, y, family=Smoothed(base, CharFnOffset(M=160, residual_order=None)),
        variational_family="gaussian", effect_quadrature_points=41, **kw,
    )
    spec = fit_glm_susie(X, y, method="cf_cavi_spectral", **kw)
    def flm(st):
        return np.stack([np.asarray(e.feature_log_marginal) for e in st.single_effects])
    # covariates: the intercept factor still runs through the M=48 table (~1e-5)
    np.testing.assert_allclose(flm(spec), flm(ref), atol=5e-5 if extra == "covariates" else 5e-6)
    np.testing.assert_allclose(np.asarray(spec.pip), np.asarray(ref.pip), atol=1e-6)


def test_front_door_guards():
    rng = np.random.default_rng(6)
    B, y = _sparse_logit(rng, 120, 10)
    with pytest.raises(ValueError, match="profiled"):
        fit_glm_susie(B, y, L=2, method="cf_cavi_spectral", intercept="profiled")
    with pytest.raises(ValueError, match="gaussian"):
        fit_glm_susie(B, y, L=2, method="cf_cavi_spectral", variational_family="unconstrained")
    with pytest.raises(ValueError, match="logistic"):
        fit_glm_susie(B, np.round(y * 3), L=2, method="cf_cavi_spectral", family="poisson")


def test_vi_gh_kernel_matches_spectral_on_a_separated_column():
    """The table + GH kernel (`cf_cavi`) shares the spectral kernel's ELBO line search
    (`response_ser._monotone_newton`): on a separated column at a large fixed prior
    variance, where its plain joint Newton used to 2-cycle, both reach the same fixed
    point and the same log Bayes factors."""
    rng = np.random.default_rng(4)
    n, p = 300, 6
    B = (rng.uniform(size=(n, p)) < 0.2).astype(float)
    y = (rng.uniform(size=n) < 0.3).astype(float)
    y[B[:, 0] > 0] = 0.0  # column 0 is separated
    X = jsparse.BCOO.fromdense(jnp.asarray(B))
    kw = {"L": 1, "max_iter": 30, "tol": 1e-8, "prior_variance": 400.0,
          "estimate_prior_variance": False, "center": False}
    table = fit_glm_susie(
        X, y, family=Smoothed(Bernoulli(), CharFnOffset(M=200, residual_order=None)),
        variational_family="gaussian", effect_quadrature_points=51, **kw,
    )
    spec = fit_glm_susie(X, y, method="cf_cavi_spectral", **kw)
    flm = lambda st: np.asarray(st.single_effects[0].feature_log_marginal)  # noqa: E731
    mu = lambda st: np.asarray(st.single_effects[0].mu)  # noqa: E731
    assert mu(spec)[0] < -10.0  # the separated column's effect runs far out
    np.testing.assert_allclose(flm(table)[0], flm(spec)[0], atol=1e-6)
    # the ELBO is flat in m out there (the column is separated): 1e-6 nats is ~1e-3 in m
    np.testing.assert_allclose(mu(table)[0], mu(spec)[0], atol=5e-3)
    # the other columns: at prior variance 400 the GH nodes over b reach past the table's
    # z-range, so the table kernel itself is ~5e-5 off there (its error, not the Newton's)
    np.testing.assert_allclose(flm(table), flm(spec), atol=1e-4)


def test_point_offset_law_is_gibss_q2():
    """offset_law="point" (preset spectral_point_offset) is gIBSS-Q2 in the spectral form:
    every component, the intercept included, enters the others at its mean only, and the
    fixed point is the plain-base Gaussian-VI kernel's (`gibss_gaussian`, GH over b, here
    at 51 nodes so its quadrature is not the limit), with no CF build. Both fit the
    intercept's own factor q(b0) by the Gaussian-VI update (the Q2 update of the b0
    component), so the estimated-intercept fits agree too."""
    rng = np.random.default_rng(5)
    B, y = _sparse_logit(rng, 200, 15)
    X = jsparse.BCOO.fromdense(jnp.asarray(B))
    flm = lambda st: np.stack([np.asarray(e.feature_log_marginal) for e in st.single_effects])  # noqa: E731
    for estimate in (False, True):  # the same map: iterate parity over 3 sweeps
        kw = {"L": 3, "max_iter": 3, "tol": 0.0, "center": True, "estimate_intercept": estimate}
        ref = fit_glm_susie(X, y, method="gibss_gaussian", effect_quadrature_points=51, **kw)
        spec = fit_glm_susie(X, y, method="spectral_point_offset", prior_variance_method="em",
                             **kw)
        np.testing.assert_allclose(flm(spec), flm(ref), atol=1e-6)
        np.testing.assert_allclose(np.asarray(spec.pip), np.asarray(ref.pip), atol=1e-7)
        np.testing.assert_allclose(
            float(spec.family_state.intercept_value), float(ref.family_state.intercept_value),
            atol=1e-7,
        )
    with pytest.raises(ValueError, match="offset_law"):
        CharFnSpectral(offset_law="plugin")


@pytest.mark.parametrize("layout", ["dense01", "bcoo_centered", "dense_levels", "dense_cheb"])
def test_profiled_prior_variance_is_the_profile_maximum(layout):
    """`glm_spectral_ser_profiled` returns the solve at its chosen sigma^2 (equal to
    `glm_spectral_ser` there), and that sigma^2 maximizes the profiled SER ELBO F: no
    nearby value, and not the boundary F(0) = 0, does better."""
    ref = Reference()
    P = _setup(layout, "twogroup", ref, seed=4)
    eta = jnp.asarray(P["eta"])
    args = (P["design"], P["aux"], eta)
    m, v, er, kl, err, pv = glm_spectral_ser_profiled(*args, 1.0, None, 1e-8, 1e3,
                                                      base=P["base"], ref=ref)
    pv = float(pv)
    assert pv > 0

    def F(x):
        return float(ser_profile_value(glm_spectral_ser(*args, x, P["base"], ref)[2], x))

    want = glm_spectral_ser(*args, pv, P["base"], ref)
    for got, w in zip((m, v, er, kl), want[:4]):
        np.testing.assert_allclose(got, w, rtol=1e-6, atol=1e-9)
    F0 = F(pv)
    assert F0 > 0
    for r in (1.05, 1.3, 3.0):  # the maximum over the search range [1e-8, 1e3]
        if pv * r <= 1e3:
            assert F(pv * r) <= F0 + 1e-9
        assert F(pv / r) <= F0 + 1e-9

    # the Python twin (`glm.profile_prior_variance`, tested directly on a two-peaked F)
    # runs the same search: around the same solve it lands on the same sigma^2
    def solve(x):
        mm, vv, ee = glm_spectral_ser(*args, x, P["base"], ref)[:3]
        a = jax.nn.softmax(ee)
        return None, ee, float(jnp.sum(a * (mm * mm + vv)))

    twin, _ = glm.profile_prior_variance(solve, 1.0, 1e-8, 1e3)
    assert abs(np.log(twin / pv)) < 2e-2


def test_profiled_prior_variance_switches_off_a_null_effect():
    """With no signal anywhere (llr = 0: every row's marginal is flat in eta), every
    sigma^2 > 0 costs KL for nothing, so the profile picks the boundary: sigma^2 = 0 and
    the null effect (m = v = elbo_rel = kl = 0)."""
    ref = Reference()
    P = _setup("dense01", "twogroup", ref, seed=4)
    n = P["eta"].shape[0]
    sm = P["sm"]
    aux = sm.build_spectral_aux(
        TwoGroupMarginal(), jnp.zeros(n), jnp.asarray(P["Xt"]),
        [tuple(jnp.asarray(t) for t in e) for e in P["others"]], jnp.asarray(P["eta"]),
        P["design"], (jnp.zeros(P["Xt"].shape[1]), jnp.full(P["Xt"].shape[1], 1.0)),
        offset_var=OV)
    m, v, er, kl, err, pv = glm_spectral_ser_profiled(
        P["design"], aux, jnp.asarray(P["eta"]), 1.0, None, 1e-8, 1e3,
        base=TwoGroupMarginal(), ref=ref)
    assert float(pv) == 0.0
    for x in (m, v, er, kl):
        np.testing.assert_array_equal(np.asarray(x), 0.0)
