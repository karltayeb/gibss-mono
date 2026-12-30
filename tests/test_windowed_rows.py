"""Rows on the CF kernel by their windowed curvature (`windowed_rows`), and the normal
transformation model on them.

The windowed row `g~` agrees with `g` where the window is flat, so every expectation it
gives is checked against the plain row averaged by brute force: under a Gaussian offset
by GH, under the exact mixture law of two effects by enumerating their features. The
effect updates are checked against the old route (the normal rows by GH on the vi
kernel), which integrates the same Gaussian-law objective by other means.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gibss import transformation as TM
from gibss.cf_spectral import Reference
from gibss.monotone_spline import CensoredResponse, Transformation
from gibss.response import CensoredNormalRows
from gibss.windowed_rows import (
    NormalWindowedRows,
    Window,
    expectation_weights,
    gaussian_cf,
    windowed_expectation,
)

jax.config.update("jax_enable_x64", True)

GX, GW = np.polynomial.hermite.hermgauss(120)
GW = GW / np.sqrt(np.pi)


def _rows(rng, n, width=1.0):
    """Bounds of every censoring type: exact, right, left, interval."""
    lo = rng.normal(size=n)
    hi = lo + width * np.abs(rng.normal(size=n)) + 0.01
    kind = np.arange(n) % 4
    exact = (kind == 0) * 1.0
    has_lo = (kind != 2) * 1.0
    has_hi = (kind != 1) * 1.0
    return tuple(jnp.asarray(a) for a in (lo, hi, exact, has_lo, has_hi))


def _gh(params, mean, var):
    """`E g(eta)`, eta ~ N(mean_i, var_i), per row by 120-node GH on the plain row."""
    eta = mean[:, None] + np.sqrt(2.0 * var)[:, None] * GX[None, :]
    full = tuple(jnp.broadcast_to(p[:, None], eta.shape) for p in params)
    ll = CensoredNormalRows().terms(jnp.asarray(eta), full)[0]
    return np.sum(GW * np.asarray(ll), axis=1)


@pytest.mark.parametrize("scale", [1e-3, 1.0])
@pytest.mark.parametrize("width", [0.05, 1.0])
def test_gaussian_expectation_matches_quadrature(scale, width):
    """`E g~(m + o)` under N(0, V) from the curvature samples and one inverse FFT is the
    plain row's expectation by GH, for narrow and wide intervals and small and unit V."""
    rng = np.random.default_rng(0)
    n = 12
    params = _rows(rng, n, width)
    m = jnp.asarray(rng.normal(0.0, 3.0, n))
    V = jnp.asarray(scale * np.exp(rng.normal(size=n)))
    row = NormalWindowedRows(Window(R=12.0, sigma=1.0, Tmax=10.0))
    w = row.window
    tau, wq, _ = Reference("null", cumulant="spectrum", Tmax=w.Tmax).grid(w.Tmax, 257)
    wts = expectation_weights(gaussian_cf(V, tau), V, m, tau, wq, -w.half, w.step, w.size)
    got = windowed_expectation(row._ll(params, m)[0], row.build(params)[1], wts)
    np.testing.assert_allclose(got, _gh(params, np.asarray(m), np.asarray(V)), atol=1e-10)


def _data(rng, n, p, center=True):
    X = (rng.random((n, p)) < 0.4) * 1.0
    X[:, p // 2:] = rng.normal(size=(n, p - p // 2))
    y = np.exp(0.6 * X[:, 0] - 0.5 * X[:, -1] + rng.normal(size=n))
    lo, hi = y.copy(), y.copy()
    c = rng.random(n)
    hi[c < 0.3] = np.inf
    lo[(c > 0.3) & (c < 0.5)] = -np.inf
    iv = (c > 0.5) & (c < 0.7)
    lo[iv], hi[iv] = 0.7 * y[iv], 1.4 * y[iv]
    r = CensoredResponse.from_bounds(lo, hi)
    data = TM.prep_data(X, r, "normal", Transformation.from_response(r, degree=4),
                        center=center)
    return X, lo, hi, data


def test_mixture_expectation_matches_enumeration():
    """The h-step's and the ELBO's rows under the exact mixture law of two effects (the
    `WindowLaw` CF, centered design) are the plain rows averaged over every pair of
    features and each effect's Gaussian, by enumeration."""
    rng = np.random.default_rng(1)
    n, p = 30, 4
    X, _, _, data = _data(rng, n, p)
    st = TM.initialize_state(data, "normal", L=2)
    effects = []
    for e in st.single_effects:
        a = rng.dirichlet(np.ones(p))
        effects.append(dataclasses.replace(e, alpha=a, mu=rng.normal(0.0, 0.8, p),
                                           var=0.1 + 0.2 * rng.random(p), kl=0.0))
    st = dataclasses.replace(st, single_effects=effects)
    # the design as the kernel reads it: centered in place, or with its column means
    cc = data.column_center
    Xc = np.asarray(data.X) - (0.0 if cc is None else np.asarray(cc))
    msg = sum((e.alpha * e.mu * Xc).sum(1) for e in effects)
    st = dataclasses.replace(st, total_message=dataclasses.replace(
        st.total_message, mean=jnp.asarray(msg)))
    fs = st.family_state
    d = data.design
    h_lo, h_hi = d.ends(jnp.asarray(fs.theta))
    params = (h_lo, h_hi, d.exact, d.has_lo, d.has_hi)
    law = TM.h_law(data, st, "mixture")
    got = TM.expected_rows("normal", h_lo, h_hi, TM._z(st), law, d.exact, d.has_lo,
                           d.has_hi, window=fs.window)
    e1, e2 = effects
    want = np.zeros(n)
    for j in range(p):
        for k in range(p):
            mean = Xc[:, j] * e1.mu[j] + Xc[:, k] * e2.mu[k]
            var = Xc[:, j] ** 2 * e1.var[j] + Xc[:, k] ** 2 * e2.var[k]
            want += e1.alpha[j] * e2.alpha[k] * _gh(params, mean, var)
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_windowed_route_matches_the_vi_route():
    """Under the Gaussian law the windowed rows on the CF kernel and the normal rows by GH
    on the vi kernel solve the same objective: the same per-feature log marginals, the
    same h, with exact, right-, left- and interval-censored rows on binary and
    continuous columns."""
    rng = np.random.default_rng(2)
    X, lo, hi, _ = _data(rng, 200, 8)
    kw = dict(error="normal", L=2, offset_law="gaussian", max_iter=4)
    a = TM.fit_transformation_susie(X, lo, hi, **kw)
    b = TM.fit_transformation_susie(X, lo, hi, route="vi", **kw)
    assert a.family_state.route == "spectral" and b.family_state.route == "vi"
    for ea, eb in zip(a.single_effects, b.single_effects):
        np.testing.assert_allclose(ea.feature_log_marginal, eb.feature_log_marginal,
                                   atol=1e-7)
    np.testing.assert_allclose(a.family_state.theta, b.family_state.theta, atol=1e-8)


def test_window_widens_to_cover_the_predictor():
    """A predictor past the window's flat part widens the window and rebuilds the rows;
    one inside it leaves the state as it is."""
    rng = np.random.default_rng(3)
    _, _, _, data = _data(rng, 40, 4)
    st = TM.initialize_state(data, "normal", L=1)
    assert TM._cover_window(data, st) is st
    far = dataclasses.replace(st, total_message=dataclasses.replace(
        st.total_message, mean=jnp.full(40, 30.0)))
    out = TM._cover_window(data, far)
    w = out.family_state.window
    assert w.covers(TM._eta_reach(data, out))
    assert out.family_state.response.base.window == w
    assert out.family_state.rows[1].shape[1] == w.size
