"""Expectations over the zero-mean offset o_i (the other effects, the covariate blocks, the
intercept's spread) for the nuisance steps: `E sigma(z + o)`, `E A(c + o)` and the two-group
marginal, under Gauss-Hermite nodes or the exact law's characteristic function
(`CharFnSpectral.sigmoid_law`). Shared by the two-group, transformation and noisy families."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .mellin import cloglog_cumulant

__all__ = ["OffsetLaw", "cumulant_fn", "expect_cumulant", "expect_marginal",
           "expect_sigmoid", "expect_softplus", "law_plus"]


class OffsetLaw(NamedTuple):
    """How the nuisance E-steps average over the zero-mean offset o: `E sigma(z + o)`
    (`expect_sigmoid`). GH form, `sum_k wts_k sigma(z + sd nodes_k)` (`sd` (n,) or a
    scalar; one node at sd = 0 is the plug-in); or, with `phi` set, the CF form of the
    exact law (`CharFnSpectral.sigmoid_law`): `sigma(z)` plus the Fourier residual on the
    grid `tau` with weights `w1`, for `|z| <= zmax` (beyond, the residual is below
    roundoff). A pytree, so it passes through jitted objectives."""

    sd: Any = None
    nodes: Any = None
    wts: Any = None
    phi: Any = None
    tau: Any = None
    w1: Any = None
    zmax: Any = None
    cv: Any = None
    edge: Any = None
    w2: Any = None
    wq0: Any = None


def expect_sigmoid(law, z):
    """`E sigma(z_i + o_i)` per row under `law` (`OffsetLaw`); `z` (n,)."""
    z = jnp.asarray(z)
    if law.phi is None:
        return jnp.sum(law.wts * jax.nn.sigmoid(z + law.sd * law.nodes), axis=0)
    zc = jnp.clip(z, -law.zmax, law.zmax)  # keeps the phases bounded off the window
    phase = jnp.exp(1j * law.tau[None, :] * zc[:, None])
    resid = (jnp.imag(phase * (law.phi - 1.0)) @ law.w1) / jnp.pi
    return jax.nn.sigmoid(z) + jnp.where(jnp.abs(z) <= law.zmax, resid, 0.0)


def expect_marginal(law, z, llr):
    """`E[A(z_i + o_i + llr_i) - A(z_i + o_i)]` per row under `law`: the two-group
    marginal log-likelihood (log f0 dropped) averaged over the offset, the term of the
    collapsed ELBO the nuisance parameters (b0, f1) enter. Its llr-derivative is
    `expect_sigmoid(law, z + llr)`, so maximizing it over f1 is the EM step with weights
    E[sigmoid(psi + llr)] (not sigmoid(E psi + llr), the mean-field step). CF form: the
    cumulant's residual `E A(c + o) - A(c)` at `c = z + llr` and at `c = z`, each zero
    beyond the window."""
    z = jnp.asarray(z)
    llr = jnp.asarray(llr)
    if law.phi is None:
        zz = z + law.sd * law.nodes
        return jnp.sum(law.wts * (jax.nn.softplus(zz + llr) - jax.nn.softplus(zz)), axis=0)
    return ((jax.nn.softplus(z + llr) - jax.nn.softplus(z))
            + _softplus_resid(law, z + llr) - _softplus_resid(law, z))


def _softplus_resid(law, c):
    """CF form of `E A(c_i + o_i) - A(c_i)` (n,), zero beyond the window `|c| > zmax`.
    The cloglog law's weights `cv` are complex: the real part then comes after the sum."""
    cc = jnp.clip(c, -law.zmax, law.zmax)
    terms = jnp.exp(1j * law.tau[None, :] * cc[:, None]) * (1.0 - law.phi)
    s = jnp.real(terms @ law.cv) if jnp.iscomplexobj(law.cv) else jnp.real(terms) @ law.cv
    r = (s + law.edge) / jnp.pi
    return jnp.where(jnp.abs(c) <= law.zmax, r, 0.0)


def cumulant_fn(cumulant):
    """The cumulant A by name: "logistic" (softplus) or "cloglog" (G(z) = z - log(1 -
    exp(-e^z)), `mellin.cloglog_cumulant`)."""
    if cumulant == "logistic":
        return jax.nn.softplus
    if cumulant == "cloglog":
        return lambda z: cloglog_cumulant(z)[0]
    raise ValueError(f"unknown cumulant {cumulant!r}; 'logistic' or 'cloglog'")


def expect_cumulant(law, c, cumulant="logistic"):
    """`E A(c_i + o_i)` per row under `law` (`OffsetLaw`); `c` (n,). A is softplus
    ("logistic") or the cloglog cumulant G ("cloglog"; the CF form then needs the law
    built on the Mellin grid, `sigmoid_law(cumulant="cloglog")`). GH form: `sum_k w_k A(c
    + sd x_k)`; CF form: `A(c)` plus the Fourier residual within the window."""
    c = jnp.asarray(c)
    A = cumulant_fn(cumulant)
    if law.phi is None:
        return jnp.sum(law.wts * A(c + law.sd * law.nodes), axis=0)
    return A(c) + _softplus_resid(law, c)


def expect_softplus(law, c):
    """`E A(c_i + o_i)`, `A = softplus` (`expect_cumulant`). The single-cumulant form of
    `expect_marginal`, for families whose nuisance enters as a shift (the
    proportional-odds thresholds)."""
    return expect_cumulant(law, c, "logistic")


def law_plus(law, v):
    """`law` with an independent zero-mean `N(0, v)` added to the offset (the intercept's
    own spread, for its update and the ELBO). GH form: the variances add; the plug-in
    (one node) becomes a 32-node GH rule; CF form: `phi e^{-t^2 v / 2}` and the t = 0
    limit `wq_0 (V + v) / 2`. Traceable in `v` (the CF grid was sized with headroom,
    `sigmoid_law(reach_var=)`)."""
    if law.phi is not None:
        g = jnp.exp(-0.5 * v * law.tau**2)
        return law._replace(phi=law.phi * g[None, :], edge=law.edge + 0.5 * law.wq0 * v)
    if law.nodes.shape[0] == 1:
        nodes, wts = np.polynomial.hermite.hermgauss(32)
        return OffsetLaw(jnp.sqrt(2.0 * v) + 0.0 * law.sd, jnp.asarray(nodes)[:, None],
                         jnp.asarray(wts / np.sqrt(np.pi))[:, None])
    return law._replace(sd=jnp.sqrt(law.sd**2 + 2.0 * v))
