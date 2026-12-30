"""Per-row Gauss rules for the offset law (`offset_rule`): exact for polynomials to the
degree the construction promises (2K - 1 with every effect's alpha in its top features,
2 REST - 1 in a diffuse rest), dense and sparse-centred, and the degenerate laws."""

import jax
import jax.experimental.sparse as jsparse
import jax.numpy as jnp
import numpy as np
import pytest

from gibss.offset_rule import REST, offset_rule

jax.config.update("jax_enable_x64", True)

GX, GW = np.polynomial.hermite.hermgauss(40)
GX, GW = np.sqrt(2.0) * GX, GW / np.sqrt(np.pi)


def _law(rng, n, p):
    Xb = (rng.random((n, p)) < 0.3) * 1.0
    cm = Xb.mean(0)
    effects = [(rng.dirichlet(np.ones(p) * c), rng.normal(0.0, 1.0, p),
                rng.uniform(1e-3, 0.3, p)) for c in (0.3, 3.0)]
    return Xb, cm, effects


def _exact(Xk, effects, ov, f):
    """E f(o) by enumerating both effects' features, the Gaussian part by GH."""
    (a1, m1, v1), (a2, m2, v2) = effects
    out = np.zeros(Xk.shape[0])
    for j1 in range(Xk.shape[1]):
        for j2 in range(Xk.shape[1]):
            mean = Xk[:, j1] * m1[j1] + Xk[:, j2] * m2[j2]
            sd = np.sqrt(Xk[:, j1] ** 2 * v1[j1] + Xk[:, j2] ** 2 * v2[j2] + ov)
            out += a1[j1] * a2[j2] * (f(mean[:, None] + sd[:, None] * GX) @ GW)
    return out


@pytest.mark.parametrize("p, sparse, deg", [(10, False, 13), (30, False, 2 * REST - 1),
                                            (30, True, 2 * REST - 1)])
def test_rule_is_exact_for_polynomials(p, sparse, deg):
    rng = np.random.default_rng(0)
    Xb, cm, effects = _law(rng, 40, p)
    Xk = Xb - cm
    X = jsparse.BCOO.fromdense(jnp.asarray(Xb)) if sparse else jnp.asarray(Xk)
    nodes, w = offset_rule(X, effects, 0.05, 7, colmean=jnp.asarray(cm) if sparse else None)
    np.testing.assert_allclose(np.sum(w, axis=1), 1.0, atol=1e-13)
    for k in range(1, deg + 1):
        f = lambda o, k=k: o ** k  # noqa: E731
        ref = _exact(Xk, effects, 0.05, f)
        got = np.sum(np.asarray(w) * f(np.asarray(nodes)), axis=1)
        np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-11)


def test_degenerate_laws():
    """No effects: one node at 0. A single feature with a point posterior: its value."""
    rng = np.random.default_rng(1)
    X = jnp.asarray(rng.normal(size=(20, 5)))
    nodes, w = offset_rule(X, [], 0.0, 7)
    assert float(jnp.max(jnp.abs(nodes))) == 0.0
    np.testing.assert_allclose(np.sum(w, axis=1), 1.0)
    eff = [(np.eye(5)[2], np.full(5, 0.7), np.full(5, 1e-12))]
    nodes, w = offset_rule(X, eff, 0.0, 7)
    np.testing.assert_allclose(np.sum(w * nodes, axis=1), 0.7 * np.asarray(X)[:, 2],
                               atol=1e-12)
