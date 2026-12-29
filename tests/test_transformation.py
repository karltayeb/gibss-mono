"""Transformation-model SuSiE (`transformation`): the kernel rows against the censored
likelihood, the h-step's expectations against GH and an enumerated mixture, the Poisson
route against the Mellin route, the logistic fit against proportional odds, and fits that
recover the signal with the right sign under every law."""

import dataclasses

import censored_rows_reference as LE
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import log_ndtr, logsumexp
from scipy.stats import norm

from gibss import proportional_odds as PO
from gibss import transformation as TM
from gibss import twogroup as TG
from gibss.cf_spectral import (
    CharFnSpectral,
)
from gibss.monotone_spline import (
    CensoredResponse,
    SplineDesign,
    StepTransformation,
    Transformation,
)
from gibss.response import (
    ProportionalOdds,
    SoftplusRows,
)

jax.config.update("jax_enable_x64", True)

LAWS = {"logistic": LE.Logistic(), "gumbel_min": LE.GumbelMin(), "gumbel_max": LE.GumbelMax()}


def _mixed(rng, n):
    """Exact, right-, left- and interval-censored rows, a quarter each."""
    y = np.exp(0.7 * rng.normal(size=n))
    lo, hi = y.copy(), y.copy()
    kind = np.arange(n) % 4
    c = y * np.exp(0.5 * rng.normal(size=n))
    lo[kind == 1], hi[kind == 1] = np.minimum(y, c)[kind == 1], np.inf
    lo[kind == 2], hi[kind == 2] = -np.inf, np.maximum(y, c)[kind == 2]
    w = 0.5 * np.abs(rng.normal(size=n)) + 0.05
    lo[kind == 3], hi[kind == 3] = (y - w)[kind == 3], (y + w)[kind == 3]
    return CensoredResponse.from_bounds(lo, hi)


def _design(rng, n=80):
    r = _mixed(rng, n)
    tr = Transformation.from_response(r, degree=4, n_interior=1)
    D = SplineDesign.build(tr, r)
    theta = jnp.asarray(tr.linear_theta(-1.5, 3.0) + 0.1 * np.arange(tr.size))
    return r, D, D.B_lo @ theta, D.B_hi @ theta


def _frame(error, eta):
    """The kernel frame's predictor: eta~ = -eta for Gumbel-min."""
    return -eta if error == "gumbel_min" else eta


@pytest.mark.parametrize("error", sorted(LAWS))
def test_kernel_rows_are_the_censored_likelihood(error):
    """Each row's kernel form (linear + cumulants + rate + constant) at the point law is
    log P(Y in (L, R] | eta) (log f(h - eta) on exact rows), for every censoring type."""
    rng = np.random.default_rng(0)
    r, D, h_lo, h_hi = _design(rng)
    eta = 1.5 * rng.normal(size=r.n)
    law = TM.HLaw(offset=TM._point_law(), log_kappa=jnp.zeros(r.n))
    got = TM.expected_rows(error, h_lo, h_hi, jnp.asarray(_frame(error, eta)), law, D.exact,
                           D.has_lo, D.has_hi)
    want = LE.row_loglik(LAWS[error], h_lo - eta, h_hi - eta, D.exact, D.has_lo, D.has_hi)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("error", sorted(LAWS))
def test_expected_rows_cf_gaussian_law_match_gauss_hermite(error):
    """Under a Gaussian offset, the CF form (`sigmoid_law(cumulant=)`) and the MGF give the
    rows' expectation that 80-node GH of the censored likelihood gives."""
    rng = np.random.default_rng(1)
    r, D, h_lo, h_hi = _design(rng)
    eta = rng.normal(size=r.n)
    v = 0.3 + rng.random(r.n)
    sm = CharFnSpectral()
    X0 = jnp.zeros((r.n, 1))
    cf = TG.OffsetLaw(**sm.sigmoid_law(X0, [], sm.design(X0, None), offset_var=jnp.asarray(v),
                                       cumulant=TM._cumulant(error)))
    law = TM.HLaw(offset=cf, log_kappa=jnp.asarray(0.5 * v))
    got = TM.expected_rows(error, h_lo, h_hi, jnp.asarray(_frame(error, eta)), law, D.exact,
                           D.has_lo, D.has_hi)
    want = LE.expected_loglik(LAWS[error], h_lo, h_hi, jnp.asarray(eta), LE.gauss_law(v, 80),
                              D.exact, D.has_lo, D.has_hi)
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_expected_rows_mixture_law_match_enumeration():
    """Gumbel-max rows under one effect's exact mixture law (three features): the CF
    cumulant and the mixture MGF against the enumerated mixture, GH within each."""
    rng = np.random.default_rng(2)
    r, D, h_lo, h_hi = _design(rng, 40)
    X = rng.normal(size=(r.n, 3))
    alpha, mu, var = np.array([0.6, 0.3, 0.1]), np.array([1.2, -0.8, 0.4]), np.full(3, 0.2)
    eta = 0.3 * rng.normal(size=r.n)
    sm = CharFnSpectral()
    Xj = jnp.asarray(X)
    cf = TG.OffsetLaw(**sm.sigmoid_law(Xj, [(alpha, mu, var)], sm.design(Xj, None),
                                       cumulant="cloglog"))
    logk = TM.log_kappa_dense([(Xj, alpha, mu, var)], r.n)
    law = TM.HLaw(offset=cf, log_kappa=logk)
    got = TM.expected_rows("gumbel_max", h_lo, h_hi, jnp.asarray(eta), law, D.exact,
                           D.has_lo, D.has_hi)
    mean = X @ (alpha * mu)
    want = sum(a * LE.expected_loglik(LE.GumbelMax(), h_lo, h_hi, eta - mean + X[:, j] * m,
                                      LE.gauss_law(X[:, j] ** 2 * s, 80), D.exact, D.has_lo,
                                      D.has_hi)
               for j, (a, m, s) in enumerate(zip(alpha, mu, var)))
    np.testing.assert_allclose(got, want, atol=1e-9)


def _sim(error, rng, n=300, p=12):
    X = rng.normal(size=(n, p))
    b = np.zeros(p)
    b[[2, p - 1]] = [0.9, -0.8]
    u = rng.random(n)
    eps = {"logistic": np.log(u / (1 - u)), "gumbel_min": np.log(-np.log1p(-u)),
           "gumbel_max": -np.log(-np.log(u))}[error]
    return X, np.exp((X @ b + eps) / 1.5)  # h(y) = 1.5 log y


def _lbf(state):
    return [np.asarray(e.feature_log_marginal) - float(e.null_log_marginal)
            for e in state.single_effects]


def test_poisson_route_matches_the_mellin_route():
    """PH with exact and right-censored rows has no G term: the Poisson kernel and the
    Mellin kernel fit the same model, so they agree (both exact CAVI in Q2), fixed
    covariates included (each route's block step)."""
    rng = np.random.default_rng(3)
    X, y = _sim("gumbel_min", rng, n=200, p=8)
    Z = rng.normal(size=(200, 2))
    y = y * np.exp(Z @ np.array([0.6, -0.4]) / 1.5)
    c = np.exp(rng.normal(size=y.size) + 0.5)
    lo, hi = np.minimum(y, c), np.where(y <= c, y, np.inf)
    a = TM.fit_transformation_susie(X, lo, hi, error="gumbel_min", L=2, covariates=Z)
    b = TM.fit_transformation_susie(X, lo, hi, error="gumbel_min", L=2, covariates=Z,
                                    route="spectral")
    assert a.family_state.route == "poisson" and b.family_state.route == "spectral"
    np.testing.assert_allclose(a.family_state.theta, b.family_state.theta, atol=2e-3)
    for la, lb in zip(_lbf(a), _lbf(b)):
        np.testing.assert_allclose(la, lb, atol=2e-2)
    np.testing.assert_allclose(a.family_state.covariate_blocks[0].mean,
                               b.family_state.covariate_blocks[0].mean, atol=2e-3)


def test_covariates_remove_a_confounded_hit():
    """A feature correlated with a covariate that drives Y takes PIP ~1 without the
    covariate and the uniform 1/p with it; the covariates' coefficients come out on Z's
    scale with their signs (PH fits on -X and -Z)."""
    rng = np.random.default_rng(14)
    n, p = 300, 6
    Z = rng.normal(size=(n, 2))
    X = rng.normal(size=(n, p))
    X[:, 4] += 1.5 * Z[:, 0]
    b = np.zeros(p)
    b[[1, 3]] = [0.8, -0.7]
    u = rng.random(n)
    y = np.exp((X @ b + Z @ np.array([1.0, -0.6]) + np.log(-np.log1p(-u))) / 1.5)
    c = np.exp(rng.normal(size=n) + 0.5)
    lo, hi = np.minimum(y, c), np.where(y <= c, y, np.inf)

    def pip(st):
        return 1.0 - np.prod([1.0 - e.alpha for e in st.single_effects], axis=0)
    bare = TM.fit_transformation_susie(X, lo, hi, error="gumbel_min", L=3)
    adj = TM.fit_transformation_susie(X, lo, hi, error="gumbel_min", L=3, covariates=Z)
    assert pip(bare)[4] > 0.95 and pip(adj)[4] < 0.2
    assert pip(adj)[1] > 0.95 and pip(adj)[3] > 0.95
    g = np.asarray(adj.family_state.covariate_blocks[0].mean)
    assert 0.8 < g[0] < 1.2 and -0.8 < g[1] < -0.4





def test_fit_recovers_signal_with_sign_and_monotone_elbo():
    """Proportional hazards with mixed censoring on the Mellin route, the law that fits on
    -X: both true features carry the PIP with their simulated signs, and the ELBO never
    falls over a sweep."""
    rng = np.random.default_rng(5)
    X, y = _sim("gumbel_min", rng, n=200, p=6)
    c = np.exp(rng.normal(size=y.size) + 0.3)
    left = np.arange(y.size) % 3 == 0  # current status on a third, right-censoring elsewhere
    lo = np.where(left, np.where(y > c, c, -np.inf), np.minimum(y, c))
    hi = np.where(left, np.where(y > c, np.inf, c), np.where(y <= c, y, np.inf))
    st = TM.fit_transformation_susie(X, lo, hi, error="gumbel_min", L=2)
    fs = st.family_state
    assert fs.route == "spectral"
    pip = 1.0 - np.prod([1.0 - e.alpha for e in st.single_effects], axis=0)
    assert pip[2] > 0.95 and pip[5] > 0.95
    means = sum(e.alpha * e.mu for e in st.single_effects)
    assert means[2] > 0.4 and means[5] < -0.4
    assert np.all(np.diff(fs.elbo_history) > -1e-6)


def test_aliases_and_refusals():
    rng = np.random.default_rng(6)
    X, y = _sim("gumbel_min", rng, n=120, p=8)
    st = TM.fit_transformation_susie(X, y, error="proportional_hazards", L=1, max_iter=3)
    assert st.family_state.error == "gumbel_min" and st.family_state.route == "poisson"
    with pytest.raises(ValueError, match="no characteristic-function form"):
        TM.fit_transformation_susie(X, y, error="normal", offset_law="mixture")
    with pytest.raises(ValueError, match="unknown error"):
        TM.fit_transformation_susie(X, y, error="weibull")


# ---------------------------------------------------------------- the row split


def _with_effects(state, rng, p):
    """`state` with two arbitrary effects in place (no fit)."""
    effects = [dataclasses.replace(e, alpha=np.full(p, 1.0 / p), mu=0.4 * rng.normal(size=p),
                                   var=np.full(p, 0.05), kl=0.0)
               for e in state.single_effects]
    return dataclasses.replace(state, single_effects=effects)


def test_h_law_on_cumulant_rows_matches_every_row():
    """The h-step's CF over the rows with a cumulant term only (`cf_rows`) gives the ELBO
    and the h of the CF over every row (PH rows, interval rows the only G rows)."""
    rng = np.random.default_rng(8)
    X, y = _sim("gumbel_min", rng, n=200, p=6)
    c = np.exp(rng.normal(size=y.size) + 0.5)
    lo, hi = np.minimum(y, c), np.where(y <= c, y, np.inf)
    iv = rng.random(y.size) < 0.1
    lo[iv], hi[iv] = 0.7 * y[iv], 1.3 * y[iv]
    r = CensoredResponse.from_bounds(lo, hi)
    data = TM.prep_data(X, r, "gumbel_min", Transformation.from_response(r, degree=4),
                        center=True)
    assert data.cf_rows is not None and len(data.cf_rows) < y.size
    full = dataclasses.replace(data, cf_rows=None, cf_X=None)
    st = _with_effects(TM.initialize_state(data, "gumbel_min", L=2), rng, 6)

    def fresh():
        return dataclasses.replace(st, family_state=dataclasses.replace(st.family_state,
                                                                         law_memo={}))
    assert abs(TM.compute_elbo(data, fresh()) - TM.compute_elbo(full, fresh())) < 1e-9
    np.testing.assert_allclose(TM.maximize_h_at(data, fresh()).theta,
                               TM.maximize_h_at(full, fresh()).theta, atol=1e-10)


# ---------------------------------------------------------------- the normal law


def test_normal_two_bins_is_probit_evidence():
    """Two bins and L = 1 with h fixed: the normal rows are probit regression, and the
    Gaussian-VI SER's log BF sits just below the exact probit evidence (quadrature over
    b), every feature."""
    rng = np.random.default_rng(10)
    n, p = 150, 5
    X = rng.normal(size=(n, p))
    y1 = (X[:, 1] * 0.8 + rng.normal(size=n) > 0.2).astype(int)
    r = CensoredResponse.from_ordinal(y1)
    st = TM.fit_transformation_susie(X, r.lower, r.upper, error="normal", L=1, basis="step",
                                     estimate_h=False, prior_variance=1.0, max_iter=2,
                                     family_state_kwargs={"estimate_prior_variance": False})
    cut = float(np.asarray(st.family_state.theta)[0])  # P(level 0) = Phi(h(1) - eta)
    Xc = X - X.mean(axis=0)
    nodes, wts = np.polynomial.hermite.hermgauss(80)
    sgn = np.where(y1 == 1, 1.0, -1.0)[:, None]
    ll0 = log_ndtr(sgn[:, 0] * (-cut)).sum()
    e = st.single_effects[0]
    for j in range(p):
        # the evidence by GH on N(m_j, 9 v_j), the prior N(0, 1) as importance weight
        m, sd = float(e.mu[j]), 3.0 * float(np.sqrt(e.var[j]))
        bs = m + np.sqrt(2.0) * sd * nodes
        ll = log_ndtr(sgn * (Xc[:, j][:, None] * bs[None, :] - cut)).sum(axis=0) - ll0
        logw = (np.log(wts / np.sqrt(np.pi)) + norm.logpdf(bs) - norm.logpdf(bs, m, sd))
        exact = logsumexp(ll + logw)
        lbf = _lbf(st)[0][j]
        assert lbf <= exact + 1e-8
        assert exact - lbf < 5e-3


def test_normal_fit_recovers_signal():
    """Censored normal rows (right-censored and current-status rows) on the vi kernel,
    with a fixed covariate: both true features with their signs, the covariate's
    coefficient; it stops on parameter movement (no mixture law,
    no exact ELBO)."""
    rng = np.random.default_rng(11)
    n, p = 200, 6
    X = rng.normal(size=(n, p))
    b = np.zeros(p)
    b[[2, 5]] = [0.9, -0.8]
    z = rng.normal(size=n)
    y = np.exp((X @ b + 0.7 * z + rng.normal(size=n)) / 1.5)
    c = np.exp(rng.normal(size=n) + 0.3)
    left = np.arange(n) % 3 == 0
    lo = np.where(left, np.where(y > c, c, -np.inf), np.minimum(y, c))
    hi = np.where(left, np.where(y > c, np.inf, c), np.where(y <= c, y, np.inf))
    st = TM.fit_transformation_susie(X, lo, hi, error="normal", L=2, covariates=z)
    fs = st.family_state
    assert fs.route == "vi" and st.converged and fs.elbo_history == []
    assert 0.4 < float(fs.covariate_blocks[0].mean[0]) < 1.0
    pip = 1.0 - np.prod([1.0 - e.alpha for e in st.single_effects], axis=0)
    assert pip[2] > 0.95 and pip[5] > 0.95
    means = sum(e.alpha * e.mu for e in st.single_effects)
    assert means[2] > 0.4 and means[5] < -0.4


# ---------------------------------------------------------------- the step basis


def test_step_logistic_is_proportional_odds():
    """Eight ordinal levels on the step basis (more than a degree-4 spline could fit): each
    row is the proportional-odds row at thresholds = h at the cuts and eta_PO = -eta, and
    the h-step under the mixture law is PO's threshold step (`maximize_thresholds`), the
    effects arbitrary."""
    rng = np.random.default_rng(12)
    n, p = 160, 5
    X = rng.normal(size=(n, p))
    levels = rng.integers(0, 8, size=n)
    r = CensoredResponse.from_ordinal(levels)
    data = TM.prep_data(X, r, "logistic", StepTransformation.from_response(r), center=True)
    st = _with_effects(TM.initialize_state(data, "logistic", L=2), rng, p)
    theta = jnp.asarray(st.family_state.theta)
    d = data.design
    eta = jnp.asarray(rng.normal(size=n))
    rows, const = TM.kernel_rows("logistic", *d.ends(theta), d.exact, d.has_lo, d.has_hi)
    po_rows = PO.row_aux(theta, levels)
    ours = SoftplusRows().terms(eta, rows)[0] + const
    theirs = ProportionalOdds().terms(-eta, po_rows)[0] + ProportionalOdds.row_constant(po_rows)
    np.testing.assert_allclose(ours, theirs, atol=1e-12)
    # the h-step against PO's threshold step, from the same start at the same effects:
    # the PO frame's offset is -o, the effects' law with mu negated
    h = TM.maximize_h_at(data, st, "mixture").theta
    sm = CharFnSpectral()
    neg = [(e.alpha, -np.asarray(e.mu), e.var) for e in st.single_effects]
    law = TG.OffsetLaw(**sm.sigmoid_law(data.X, neg, sm.design(data.X, None)))
    t = PO.maximize_thresholds(theta, -TM._z(st), law, jnp.asarray(levels))
    np.testing.assert_allclose(h, t, atol=1e-7)

def test_approximate_laws_never_build_the_mixture_law(monkeypatch):
    """A gaussian-law fit stops when the effects and h stop moving: it never builds the
    effects' mixture CF for the h-step or the ELBO, and records no ELBO. Its stop lands
    where a 100x tighter one does, to the scale of the tolerance."""
    rng = np.random.default_rng(13)
    X, y = _sim("gumbel_max", rng, n=150, p=5)
    X = (X > 0.5) * 1.0
    c = np.exp(rng.normal(size=y.size) + 0.5)
    lo, hi = np.minimum(y, c), np.where(y <= c, y, np.inf)
    built = []
    real = CharFnSpectral.sigmoid_law

    def spy(self, X_, effects, *a, **k):
        built.append(len(effects))
        return real(self, X_, effects, *a, **k)

    monkeypatch.setattr(CharFnSpectral, "sigmoid_law", spy)
    st = TM.fit_transformation_susie(X, lo, hi, error="gumbel_max", L=2,
                                     offset_law="gaussian")
    fs = st.family_state
    assert st.converged and fs.elbo_history == [] and len(fs.skl_history) >= 2
    assert built and max(built) == 0  # the Gaussian law has no effect factors
    tight = TM.fit_transformation_susie(
        X, lo, hi, error="gumbel_max", L=2, offset_law="gaussian",
        family_state_kwargs={"skl_tolerance": 1e-6, "h_tolerance": 1e-6})
    np.testing.assert_allclose(fs.theta, tight.family_state.theta, atol=1e-3)
    for a, b in zip(st.single_effects, tight.single_effects):
        np.testing.assert_allclose(a.alpha, b.alpha, atol=1e-3)


def test_normal_expected_rows_match_the_reference():
    """The normal rows' expectation (`CensoredNormalRows` averaged over GH nodes of the
    Gaussian offset) is the reference censored normal likelihood under the same law, at
    the point law and a per-row Gaussian law."""
    rng = np.random.default_rng(3)
    r, D, h_lo, h_hi = _design(rng)
    eta = jnp.asarray(rng.normal(size=r.n))
    v = jnp.asarray(0.2 + rng.random(r.n))
    for off in (TM._point_law(), TM._gauss_law(v, TM.NORMAL_GH_ORDER)):
        law = TM.HLaw(offset=off, log_kappa=jnp.zeros(r.n))
        got = TM.expected_rows("normal", h_lo, h_hi, eta, law, D.exact, D.has_lo, D.has_hi)
        want = LE.expected_loglik(LE.Normal(), h_lo, h_hi, eta, off, D.exact, D.has_lo,
                                  D.has_hi)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
