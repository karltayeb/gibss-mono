"""Reference censored-row log-likelihoods for the transformation-model tests, written
straight from each error law's F and f (checked against scipy in `test_monotone_spline`),
independent of the kernel rows `gibss.transformation` fits with.

Model: P(Y <= y | x) = F(h(y) - eta). A row Y in (L, R] contributes log(F(b) - F(a)) with
a = h(L) - eta, b = h(R) - eta (a = -inf left-censored, b = +inf right-censored); an exact
row log f(h(y) - eta), the Jacobian log h' left out. `expected_loglik` averages the rows
over eta + o under a GH-form `twogroup.OffsetLaw`; `row_terms` wraps it as the
`monotone_spline.maximize_h` hook.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import log_ndtr

from gibss import twogroup as TG
from gibss.monotone_spline import elementwise_terms
from gibss.response import log1mexp

_HALF_LOG_2PI = 0.5 * np.log(2.0 * np.pi)


def _log1mexp_exp(u):
    """log(1 - exp(-e^u)), stable for all real u: u - e^u / 2 far below 0 (where e^u
    underflows the direct form), 0 far above (e^u > e^40 makes exp(-e^u) = 0)."""
    u = jnp.asarray(u)
    small = u < -20.0
    us = jnp.where(small, u, 0.0)
    ul = jnp.minimum(jnp.where(small, 0.0, u), 40.0)
    return jnp.where(small, us - 0.5 * jnp.exp(us), log1mexp(jnp.exp(ul)))


@dataclass(frozen=True)
class Normal:
    name: str = "normal"

    def log_cdf(self, z):
        return log_ndtr(z)

    def log_sf(self, z):
        return log_ndtr(-z)

    def log_pdf(self, z):
        return -0.5 * z * z - _HALF_LOG_2PI

    def log_interval(self, a, b):
        """log(Phi(b) - Phi(a)), a < b, from the tail the interval sits in."""
        upper = a + b > 0.0
        p = jnp.where(upper, log_ndtr(-a), log_ndtr(b))
        q = jnp.where(upper, log_ndtr(-b), log_ndtr(a))
        return p + log1mexp(p - q)


@dataclass(frozen=True)
class Logistic:
    name: str = "logistic"

    def log_cdf(self, z):
        return -jax.nn.softplus(-z)

    def log_sf(self, z):
        return -jax.nn.softplus(z)

    def log_pdf(self, z):
        return -jax.nn.softplus(z) - jax.nn.softplus(-z)

    def log_interval(self, a, b):
        """sigma(b) - sigma(a) = sigma(b) (1 - sigma(a)) (1 - e^{a - b})."""
        return -jax.nn.softplus(-b) - jax.nn.softplus(a) + log1mexp(b - a)


@dataclass(frozen=True)
class GumbelMax:
    """F(z) = exp(-e^{-z})."""

    name: str = "gumbel_max"

    def log_cdf(self, z):
        return -jnp.exp(-z)

    def log_sf(self, z):
        return _log1mexp_exp(-z)

    def log_pdf(self, z):
        return -z - jnp.exp(-z)

    def log_interval(self, a, b):
        """F(b) - F(a) = F(b) (1 - exp(-(e^{-a} - e^{-b}))), log(e^{-a} - e^{-b}) =
        -a + log(1 - e^{a - b})."""
        return -jnp.exp(-b) + _log1mexp_exp(-a + log1mexp(b - a))


@dataclass(frozen=True)
class GumbelMin:
    """F(z) = 1 - exp(-e^z): `GumbelMax` of -z."""

    name: str = "gumbel_min"

    def log_cdf(self, z):
        return GumbelMax().log_sf(-z)

    def log_sf(self, z):
        return GumbelMax().log_cdf(-z)

    def log_pdf(self, z):
        return GumbelMax().log_pdf(-z)

    def log_interval(self, a, b):
        return GumbelMax().log_interval(-b, -a)


ERRORS = {e.name: e for e in (Normal(), Logistic(), GumbelMax(), GumbelMin())}


def row_loglik(law, z_lo, z_hi, exact, has_lo, has_hi):
    """Per row: log f(z_lo) on exact rows, log F(z_hi) left-censored, log(1 - F(z_lo))
    right-censored, log(F(z_hi) - F(z_lo)) interval. The masks are 0/1 (n,); every
    branch is evaluated at safe inputs so a masked branch adds no NaN gradient."""
    ex = exact > 0
    left = (has_lo <= 0) & (has_hi > 0)
    right = (has_lo > 0) & (has_hi <= 0)
    iv = (has_lo > 0) & (has_hi > 0) & ~ex
    lp = law.log_pdf(jnp.where(ex, z_lo, 0.0))
    lc = law.log_cdf(jnp.where(left, z_hi, 0.0))
    ls = law.log_sf(jnp.where(right, z_lo, 0.0))
    li = law.log_interval(jnp.where(iv, z_lo, 0.0), jnp.where(iv, z_hi, 1.0))
    return jnp.where(ex, lp, jnp.where(left, lc, jnp.where(right, ls, li)))


def point_law():
    """The plug-in: eta at its mean (one GH node at sd 0)."""
    return TG.OffsetLaw(jnp.zeros(()), jnp.zeros((1, 1)), jnp.ones((1, 1)))


def gauss_law(var, order=32):
    """The Gaussian law o_i ~ N(0, var_i), by `order`-node GH."""
    nodes, wts = np.polynomial.hermite.hermgauss(order)
    sd = jnp.sqrt(2.0 * jnp.maximum(jnp.asarray(var, dtype=float), 0.0))
    return TG.OffsetLaw(sd, jnp.asarray(nodes)[:, None],
                        jnp.asarray(wts / np.sqrt(np.pi))[:, None])


@partial(jax.jit, static_argnums=0)
def expected_loglik(law, h_lo, h_hi, eta, offset_law, exact, has_lo, has_hi):
    """`E row_loglik` per row over eta_i + o_i, o under a GH-form `offset_law`."""
    o = offset_law.sd * offset_law.nodes  # (k, n) or (k, 1)
    e = eta[None, :] + o
    ll = row_loglik(law, h_lo[None, :] - e, h_hi[None, :] - e, exact, has_lo, has_hi)
    return jnp.sum(offset_law.wts * ll, axis=0)


@partial(jax.jit, static_argnums=0)
def _terms(law, h_lo, h_hi, eta, offset_law, masks):
    def fn(u, v):
        return expected_loglik(law, u, v, eta, offset_law, *masks)
    return elementwise_terms(fn, h_lo, h_hi)


def row_terms(law, design, eta, offset_law):
    """The `maximize_h` hook: `(h_lo, h_hi) -> RowTerms` of the rows' expected
    log-likelihood under `law`, eta's mean `eta` and a GH-form `offset_law`."""
    eta = jnp.asarray(eta, dtype=float)
    masks = (design.exact, design.has_lo, design.has_hi)
    return lambda h_lo, h_hi: _terms(law, h_lo, h_hi, eta, offset_law, masks)
