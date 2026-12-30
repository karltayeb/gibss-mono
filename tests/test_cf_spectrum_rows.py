"""Rows with their own spectrum (`cf_spectral`, cumulant "spectrum"): a row that hands the
kernel its spectrum `ghat_i(t)` instead of shifted logistic components.

The check is a restatement: the two-group marginal row `A(eta + llr) - A(eta)` written as
a spectrum row, `ghat_i(t) = psi(t) (1 - e^{i t llr_i})` with `psi` the logistic kernel,
must give the kernel's answers for the component row on the same grid (the SER's fixed
point, its log BF and aliasing estimate, `row_terms`, the null), on every design the
kernel collapses differently: two-level, levels, dense per entry, sparse per entry, and
the Chebyshev collapse of a dense continuous design.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import sparse as jsparse

from gibss.cf_offset import _psi_tail_Tmax
from gibss.cf_spectral import (
    CharFnSpectral,
    Reference,
    _offset_extent,
    _scale_abs,
    glm_spectral_ser,
    row_terms,
    spectral_null_loglik,
)
from gibss.response import ResponseModel, TwoGroupMarginal

jax.config.update("jax_enable_x64", True)

TOL = CharFnSpectral().tol


@dataclass(frozen=True)
class SpectrumOf(ResponseModel):
    """`inner`'s softplus-component rows, presented to the kernel as spectrum rows."""

    inner: ResponseModel = field(default_factory=TwoGroupMarginal)
    softplus_rows = True
    spectral_cumulant = "spectrum"
    spectral_Tmax = _psi_tail_Tmax(TOL)

    def _comps(self, y):
        lin, comps = self.inner.softplus_terms(y)
        n = jnp.shape(lin)[0]
        out = []
        for s, c in comps:
            s = jnp.broadcast_to(jnp.asarray(s, dtype=float), (n,))
            c = jnp.zeros(n) if c is None else jnp.broadcast_to(jnp.asarray(c, dtype=float), (n,))
            out.append((s, c))
        return lin, out

    def softplus_terms(self, y):
        lin, _ = self.inner.softplus_terms(y)
        return lin, ()

    def spectral_rows(self, y, tau):
        pt = jnp.pi * tau
        psi = jnp.where(tau > 0, pt / jnp.sinh(jnp.where(tau > 0, pt, 1.0)), 1.0)
        _, comps = self._comps(y)
        mult = psi[None, :] * sum(s[:, None] * jnp.exp(1j * tau[None, :] * c[:, None])
                                  for s, c in comps)
        return mult, sum(s for s, _ in comps), sum(s * c for s, c in comps)

    def spectral_derivs(self, y, z):
        _, comps = self._comps(y)
        g = [jnp.zeros_like(z)] * 3
        for s, c in comps:
            sig = jax.nn.sigmoid(z + c)
            for k, d in enumerate((jax.nn.softplus(z + c), sig, sig * (1.0 - sig))):
                g[k] = g[k] + s * d
        return tuple(g)

    def spectral_scale(self, y):
        _, comps = self._comps(y)
        return sum(jnp.abs(s) for s, _ in comps)

    def spectral_extent(self, y, offset):
        return _offset_extent(self.inner, y, offset)


def _problem(layout, seed=0, n=40, p=6):
    rng = np.random.default_rng(seed)
    if layout == "levels":
        B = rng.integers(0, 3, size=(n, p)).astype(float)
    elif layout.startswith("continuous"):
        B = rng.normal(size=(n, p))
    else:
        B = (rng.uniform(size=(n, p)) < 0.4).astype(float)
    B[0] = 1.0
    X = jsparse.BCOO.fromdense(jnp.asarray(B)) if layout in ("bcoo", "levels") else jnp.asarray(B)
    others = []
    for _ in range(2):
        a = np.exp(rng.normal(size=p))
        others.append(tuple(jnp.asarray(t) for t in (a / a.sum(), rng.normal(size=p),
                                                      0.3 * np.exp(rng.normal(size=p)))))
    llr = jnp.asarray(rng.normal(0.5, 2.0, size=n))
    eta = jnp.asarray(rng.normal(size=n) - 0.3)
    return X, others, llr, eta


@pytest.mark.parametrize("layout", ["dense01", "bcoo", "levels", "continuous",
                                    "continuous_cheb"])
def test_spectrum_row_is_the_component_row(layout):
    X, others, llr, eta = _problem(layout)
    p = X.shape[1]
    # "continuous_cheb": the Chebyshev collapse in x, which reads the rows only through W
    sm = CharFnSpectral(dense_kernel="chebyshev" if layout.endswith("cheb") else "exact")
    inner, spec = TwoGroupMarginal(), SpectrumOf()
    design = sm.design(X)
    law = (jnp.full(p, 2.0), jnp.full(p, 1.5))
    a0 = sm.build_spectral_aux(inner, llr, X, others, eta, design, law, offset_var=0.1)
    a1 = sm.build_spectral_aux(spec, llr, X, others, eta, design, law, offset_var=0.1,
                               ntau=a0.tau.shape[0])
    np.testing.assert_allclose(a1.tau, a0.tau, rtol=0, atol=0)
    want = glm_spectral_ser(design, a0, eta, 1.3, inner, sm.ref_for(inner))
    got = glm_spectral_ser(design, a1, eta, 1.3, spec, sm.ref_for(spec))
    for w, g in zip(want, got):
        np.testing.assert_allclose(np.asarray(g), np.asarray(w), rtol=1e-9, atol=1e-11)
    v = jnp.full(eta.shape, 0.2)
    for w, g in zip(row_terms(sm.ref_for(inner), a0, eta, v, inner),
                    row_terms(sm.ref_for(spec), a1, eta, v, spec)):
        np.testing.assert_allclose(np.asarray(g), np.asarray(w), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        float(spectral_null_loglik(a1, eta, spec, sm.ref_for(spec))),
        float(spectral_null_loglik(a0, eta, inner, sm.ref_for(inner))), rtol=1e-12)
    np.testing.assert_allclose(_scale_abs(spec, llr, llr.shape[0]),
                               _scale_abs(inner, llr, llr.shape[0]))


def test_spectrum_rows_take_the_null_reference_only():
    with pytest.raises(ValueError, match="null reference"):
        Reference("plugin", cumulant="spectrum", Tmax=10.0)
    with pytest.raises(ValueError, match="Tmax"):
        Reference("null", cumulant="spectrum")
    with pytest.raises(ValueError, match="null reference"):
        CharFnSpectral(reference="plugin").ref_for(SpectrumOf())
