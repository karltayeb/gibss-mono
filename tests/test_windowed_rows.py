"""Rows on the CF kernel by their windowed curvature (`windowed_rows`), and the
transformation model on them (`route="windowed"`).

The windowed row `g~` agrees with `g` where the window is flat, so every expectation it
gives is checked against the plain row averaged by brute force: under a Gaussian offset
by GH, under the exact mixture law of two effects by enumerating their features. The rows
with a closed form elsewhere (logistic, Gumbel, normal by GH) must reproduce those routes'
fits; the rows with none (noisy Gumbel, Student-t) are checked by quadrature, and the
Student-t SER (not log-concave) against a brute-force optimum. The window's upkeep: a row
that drifts is recentred, R widens past a row's reach, Tmax doubles until the spectrum's
tail is negligible, and the ELBO stays monotone across a window change.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from gibss import transformation as TM
from gibss.cf_spectral import CharFnSpectral, Reference, glm_spectral_ser
from gibss.monotone_spline import CensoredResponse, Transformation
from gibss.response import log1mexp
from gibss.windowed_rows import (
    GumbelWindowedRows,
    NormalWindowedRows,
    Window,
    WindowedRows,
    expectation_weights,
    gaussian_cf,
    windowed_expectation,
)

jax.config.update("jax_enable_x64", True)

GX, GW = np.polynomial.hermite.hermgauss(120)
GW = GW / np.sqrt(np.pi)


@dataclass(frozen=True)
class NoisyGumbelRows(WindowedRows):
    """A noisy-y row under the Gumbel-max law: `log sum_j w_ij pi_j(eta)`, `pi_j(eta) =
    F(theta_j - eta) - F(theta_{j-1} - eta)`, F(u) = exp(-e^{-u}), over fixed cuts (the
    end cells open). params = the J log weights, each (n,)."""

    cuts: tuple = (-2.0, -1.0, 0.0, 1.0, 2.0)

    def loglik(self, params, z):
        logF = [-jnp.exp(z - t) for t in self.cuts]  # log F(theta_k - eta)
        cells = [logF[0]]  # the bottom cell, F(theta_1 - eta)
        for lo, hi in zip(logF[:-1], logF[1:]):
            cells.append(hi + log1mexp(lo - hi))
        cells.append(log1mexp(logF[-1]))  # the top cell, 1 - F(theta_K - eta)
        terms = [lw + cell for lw, cell in zip(params, cells)]
        return jax.scipy.special.logsumexp(jnp.stack(terms), axis=0)


@dataclass(frozen=True)
class StudentTRows(WindowedRows):
    """Exact rows under a Student-t error with `nu` degrees of freedom, `log t(h_i -
    eta)` up to a constant: not log-concave, curvature decaying like 1 / eta^2. params =
    `(h,)`."""

    nu: float = 3.0

    def loglik(self, params, z):
        (h,) = params
        return -0.5 * (self.nu + 1.0) * jnp.log1p((h - z) ** 2 / self.nu)


def _gh_full(row, aux, mean, var):
    """`E g(eta)` of the whole row (the exposure term too), eta ~ N(mean_i, var_i), per
    row by 120-node GH."""
    eta = mean[:, None] + np.sqrt(2.0 * var)[:, None] * GX[None, :]
    n, k = eta.shape
    params = tuple(jnp.broadcast_to(jnp.asarray(p)[:, None], (n, k)) for p in aux[0])
    ll = row.terms(jnp.asarray(eta), (params,) + tuple(aux[1:]))[0]
    return np.sum(GW * np.asarray(ll), axis=1)


def _windowed_gaussian(row, aux, m, V, ntau=513):
    """`E g~(m + o)` (+ the exposure term) under o ~ N(0, V) from the windowed samples."""
    w = row.window
    tau, wq, _ = Reference("null", cumulant="spectrum", Tmax=w.Tmax).grid(w.Tmax, ntau)
    params, c, _, x0 = aux
    wts = expectation_weights(gaussian_cf(V, tau), V, m, tau, wq, x0 - w.half, w.step,
                              w.size)
    val = windowed_expectation(row.derivs(params, m)[0], c, wts)
    lr = row.log_rate(params)
    return val if lr is None else val - jnp.exp(m + lr + 0.5 * V)


def _measured(row, params, centre, tol=1e-10):
    """`row` at the smallest doubled Tmax whose tail bound is below `tol`."""
    while row.tail_bound(params, centre) > tol:
        row = dataclasses.replace(row, window=row.window.with_(Tmax=2 * row.window.Tmax))
    return row


def _bounds(rng, n, width=1.0):
    """Bounds of every censoring type: exact, right, left, interval."""
    lo = rng.normal(size=n)
    hi = lo + width * np.abs(rng.normal(size=n)) + 0.01
    kind = np.arange(n) % 4
    return tuple(jnp.asarray(a) for a in (lo, hi, (kind == 0) * 1.0, (kind != 2) * 1.0,
                                          (kind != 1) * 1.0))


@pytest.mark.parametrize("scale", [1e-3, 1.0])
@pytest.mark.parametrize("law", ["normal", "gumbel_max"])
def test_gaussian_expectation_matches_quadrature(law, scale):
    """`E g~(m + o)` under N(0, V) from the curvature samples (one inverse FFT), the
    Gumbel rows' exponential tail by the MGF, is the plain row's expectation by GH, for
    every censoring type, rows centred off their mean, small and unit V."""
    rng = np.random.default_rng(0)
    n = 12
    b = _bounds(rng, n)
    if law == "normal":
        row, params = NormalWindowedRows(), b
    else:
        row, params = GumbelWindowedRows(), TM.windowed_params("gumbel_max", *b)
    m = jnp.asarray(rng.normal(0.0, 3.0, n))
    V = jnp.asarray(scale * np.exp(rng.normal(size=n)))
    centre = m + jnp.asarray(rng.uniform(-2.0, 2.0, n))
    row = _measured(row, params, centre)
    aux = row.build(params, centre)
    np.testing.assert_allclose(_windowed_gaussian(row, aux, m, V),
                               _gh_full(row, aux, np.asarray(m), np.asarray(V)), atol=1e-9)


def test_noisy_gumbel_rows_far_from_zero():
    """Noisy-y Gumbel rows (no closed form, no exposure term: the open top cell bounds
    the row) with the predictor up to 6 from the cuts, at the measured Tmax: the
    expectations match GH."""
    rng = np.random.default_rng(1)
    n, J = 10, 6
    ystar = rng.normal(0.0, 1.5, n)
    atoms = np.linspace(-2.5, 2.5, J)
    s = rng.uniform(0.3, 1.0, n)
    logw = -0.5 * ((ystar[:, None] - atoms[None, :]) / s[:, None]) ** 2
    params = tuple(jnp.asarray(logw[:, j]) for j in range(J))
    m = jnp.asarray(np.linspace(-6.0, 6.0, n))
    V = jnp.asarray(rng.uniform(0.2, 1.0, n))
    row = _measured(NoisyGumbelRows(Window(R=10.0, Tmax=4.0)), params, m)
    aux = row.build(params, m)
    np.testing.assert_allclose(_windowed_gaussian(row, aux, m, V),
                               _gh_full(row, aux, np.asarray(m), np.asarray(V)), atol=1e-9)


def _ser_objective(row, params, eta, V, x, mu, v, prior_variance):
    """The feature's ELBO against b = 0, by GH: `sum_i E g(eta_i + o_i + x_i b) - E g(eta_i
    + o_i) - KL(N(mu, v) || N(0, prior_variance))`."""
    aux = (params, None, None, None)
    gain = (_gh_full(row, aux, eta + x * mu, V + x * x * v) - _gh_full(row, aux, eta, V)).sum()
    kl = 0.5 * (np.log(prior_variance / v) + (v + mu * mu) / prior_variance - 1.0)
    return gain - kl


def test_student_t_ser_matches_brute_force():
    """Student-t rows on the kernel (not log-concave, with outliers), Gaussian offset:
    each feature's (m, v) and ELBO are the brute-force objective's value at a local
    maximum (GH over eta, scipy from the kernel's point finds nothing higher)."""
    rng = np.random.default_rng(2)
    n, p = 60, 3
    X = jnp.asarray(rng.normal(size=(n, p)))
    eta = rng.normal(0.0, 0.5, n)
    h = eta + 1.2 * np.asarray(X[:, 0]) + rng.standard_t(3.0, n)
    h[:4] += 8.0  # outliers
    V = np.full(n, 0.2)
    row = StudentTRows(Window(R=14.0))
    params = (jnp.asarray(h),)
    row = _measured(row, params, jnp.asarray(eta))
    aux = row.build(params, jnp.asarray(eta))
    sm = CharFnSpectral(dense_kernel="exact")
    design = sm.design(X)
    law = (jnp.zeros(p), jnp.full(p, 1.0))
    a = sm.build_spectral_aux(row, aux, X, [], jnp.asarray(eta), design, law,
                              offset_var=jnp.asarray(V))
    pv = 1.0
    m, v, elbo_rel, _, _ = glm_spectral_ser(design, a, jnp.asarray(eta), pv, row,
                                            sm.ref_for(row))
    for j in range(p):
        x = np.asarray(X[:, j])
        val = _ser_objective(row, params, eta, V, x, float(m[j]), float(v[j]), pv)
        assert abs(val - float(elbo_rel[j])) < 1e-7

        def neg(q, x=x):
            return -_ser_objective(row, params, eta, V, x, q[0], np.exp(q[1]), pv)

        best = minimize(neg, [float(m[j]), np.log(float(v[j]))], method="Nelder-Mead",
                        options={"xatol": 1e-10, "fatol": 1e-12})
        assert -best.fun - val < 1e-6


def _data(rng, n, p, center=True, error="normal"):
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
    data = TM.prep_data(X, r, error, Transformation.from_response(r, degree=4),
                        center=center)
    return X, lo, hi, data


def _with_effects(st, rng, p):
    effects = []
    for e in st.single_effects:
        effects.append(dataclasses.replace(e, alpha=rng.dirichlet(np.ones(p)),
                                           mu=rng.normal(0.0, 0.8, p),
                                           var=0.1 + 0.2 * rng.random(p), kl=0.0))
    return dataclasses.replace(st, single_effects=effects)


@pytest.mark.parametrize("error", ["normal", "gumbel_max"])
def test_mixture_expectation_matches_enumeration(error):
    """The h-step's and the ELBO's rows under the exact mixture law of two effects (the
    `WindowLaw` CF and, for the Gumbel rows' exponential tail, the mixture MGF; centered
    design) are the plain rows averaged over every pair of features and each effect's
    Gaussian, by enumeration."""
    rng = np.random.default_rng(3)
    n, p = 30, 4
    _, _, _, data = _data(rng, n, p, error=error)
    st = _with_effects(TM.initialize_state(data, error, L=2, route="windowed"), rng, p)
    cc = data.column_center
    Xc = np.asarray(data.X) - (0.0 if cc is None else np.asarray(cc))
    effects = st.single_effects
    msg = sum((e.alpha * e.mu * Xc).sum(1) for e in effects)
    st = dataclasses.replace(st, total_message=dataclasses.replace(
        st.total_message, mean=jnp.asarray(msg)))
    fs = st.family_state
    d = data.design
    h_lo, h_hi = d.ends(jnp.asarray(fs.theta))
    row = fs.response.base
    got = TM.expected_rows(error, h_lo, h_hi, TM._z(st), TM.h_law(data, st, "mixture"),
                           d.exact, d.has_lo, d.has_hi, row=row)
    aux = (TM.windowed_params(error, h_lo, h_hi, d.exact, d.has_lo, d.has_hi),)
    e1, e2 = effects
    want = np.zeros(n)
    for j in range(p):
        for k in range(p):
            mean = Xc[:, j] * e1.mu[j] + Xc[:, k] * e2.mu[k]
            var = Xc[:, j] ** 2 * e1.var[j] + Xc[:, k] ** 2 * e2.var[k]
            want += e1.alpha[j] * e2.alpha[k] * _gh_full(row, aux, mean, var)
    np.testing.assert_allclose(got, want, atol=1e-9)


@pytest.mark.parametrize("error", ["normal", "logistic", "gumbel_min", "gumbel_max"])
def test_windowed_route_matches_the_default_route(error):
    """The windowed rows reproduce each law's own route, which integrates the same
    objective by other means (the normal rows by GH on the vi kernel under the Gaussian
    law; the logistic and Gumbel rows by their shifted cumulants under the mixture law):
    the same per-feature log BFs and h, with exact, right-, left- and interval-censored
    rows on binary and continuous columns."""
    rng = np.random.default_rng(4)
    X, lo, hi, _ = _data(rng, 150, 6, error=error)
    kw = dict(error=error, L=2, max_iter=4)
    if error == "normal":
        kw["offset_law"] = "gaussian"
    a = TM.fit_transformation_susie(X, lo, hi, route="windowed", **kw)
    b = TM.fit_transformation_susie(X, lo, hi, route="vi" if error == "normal" else None,
                                    **kw)
    assert a.family_state.route == "windowed" and b.family_state.route != "windowed"
    for ea, eb in zip(a.single_effects, b.single_effects):
        np.testing.assert_allclose(ea.feature_log_bf, eb.feature_log_bf, atol=1e-8)
    np.testing.assert_allclose(a.family_state.theta, b.family_state.theta, atol=1e-9)


def test_window_follows_a_drifting_row():
    """A row whose mean drifts past its window's flat part is recentred at its mean; a
    reach past R widens R; rows that fit stay where they are."""
    rng = np.random.default_rng(5)
    n = 40
    _, _, _, data = _data(rng, n, 4)
    st = TM.initialize_state(data, "normal", L=1)
    assert TM._cover_window(data, st) is st
    m = np.zeros(n)
    m[:5] = 30.0
    far = dataclasses.replace(st, total_message=dataclasses.replace(
        st.total_message, mean=jnp.asarray(m)))
    fs = TM._cover_window(data, far).family_state
    np.testing.assert_allclose(fs.centres, m)
    assert fs.window_epoch == 1 and fs.response.base.window.R == st.family_state.response.base.window.R
    wide = dataclasses.replace(far, single_effects=[dataclasses.replace(
        e, mu=np.full(4, 40.0)) for e in far.single_effects])
    fs = TM._cover_window(data, wide).family_state
    reach = TM._row_reach(data, wide)
    assert np.all(np.abs(m - np.asarray(fs.centres)) + np.asarray(reach)
                  <= fs.response.base.window.R)
    assert fs.rows[1].shape[1] == fs.response.base.window.size


def test_tmax_doubles_until_the_tail_is_negligible():
    """Started at Tmax = 1, the windowed Gumbel rows' grid doubles at init until the
    spectrum's tail bound is below `window_tol`."""
    rng = np.random.default_rng(6)
    _, _, _, data = _data(rng, 60, 4, error="gumbel_max")
    st = TM.initialize_state(data, "gumbel_max", L=1, route="windowed",
                             family_state_kwargs={"window": Window(Tmax=1.0)})
    fs = st.family_state
    row = fs.response.base
    assert row.window.Tmax >= 4.0
    d = data.design
    params = TM.windowed_params("gumbel_max", *d.ends(jnp.asarray(fs.theta)), d.exact,
                                d.has_lo, d.has_hi)
    assert row.tail_bound(params, fs.centres) <= fs.window_tol


def test_elbo_stays_monotone_across_window_changes():
    """A fit started on a window too narrow for its effects widens it mid-fit; the ELBO,
    rebased whenever the window moves, still rises every sweep."""
    rng = np.random.default_rng(7)
    X, lo, hi, _ = _data(rng, 80, 4)
    st = TM.fit_transformation_susie(X, lo, hi, error="normal", L=1,
                                     family_state_kwargs={"window": Window(R=3.0)})
    fs = st.family_state
    assert fs.window_epoch >= 1 and fs.response.base.window.R > 3.0
    assert np.all(np.diff(fs.elbo_history) > -1e-8)
