r"""Rows on the spectral CF kernel by their windowed curvature.

A row's log-likelihood `g_i(eta)` enters the kernel (`cf_spectral`, cumulant "spectrum")
through the Fourier transform of a curvature. `g_i''` itself need not have one: a normal
row's tails are quadratic (`g'' -> -1`), a Gumbel row's exponential. The windowed
curvature always does:

    c_i(eta) = -omega(eta) g_i''(eta),    psi_i(t) = INT c_i(eta) e^{-it eta} d eta,

with `omega` a smooth window, 1 wherever eta_i has non-negligible probability. `g~_i`, the
function with `g~'' = -c` that agrees with `g` where `omega = 1`, has linear tails: slope
`a_i` on the left and `a_i - S_i` on the right, `S_i = psi_i(0)`. As a kernel row it is
`a_i eta - G_i(eta)` with `G_i'' = c_i` (left slope 0, right slope S_i): the kernel reads
`psi_i`, `S_i` and `mu_i = -INT eta c_i`, and in the kernel's collapse over rows, its
Newton loop and its grid ladder nothing else changes. Every offset law the kernel offers
(mixture, Gaussian, point) and every design collapse (two-level, levels, Chebyshev in x,
sparse) apply as they stand.

The window is fixed in absolute eta (not centred on a row), so `psi_i` changes only when
the row does (after an h-step). It is flat to 1e-12 on `|eta| <= R` and falls as an erf of
width `sigma` past it; the error is the mass of eta_i outside `[-R, R]` times `g - g~`
there, so `R` must cover the linear predictors and their offsets' reach (`Window.covers`).

Numerics. `c_i` is sampled on one grid shared by every row, spacing `pi / Tmax`, which is
the kernel grid's dual: on a kernel grid `t_k = k Tmax / (ntau - 1)`, `psi_i(t_k)` is an
FFT of length `2 (ntau - 1)` of the samples (`windowed_spectrum`). `Tmax` must pass the
decay of `psi_i`, set by the distance from the real axis to the nearest complex zero of the
row's likelihood (pi for the logistic law, less for the others).

The left slope comes from a smooth average, not a one-sided sum: with `kappa` a density
inside the flat part and `K` its CDF, `a_i = INT kappa g_i' + INT c_i (1 - K)`.

The h-step. With the law of eta_i fixed, `E g~_i(m_i + o_i)` is linear in `c_i`:

    E g~_i = g_i(m_i) + sum_g w_ig c_ig,
    w_ig = (h / pi) [sum_{k>0} (wq_k / t_k^2) Re((phi_ik - 1) e^{i t_k (m_i - x_g)})
                     - wq_0 V_i / 2],

the module identity against the point mass at m_i. The weights depend on the law only, so
they are built once per h-step (`expectation_weights`, one inverse FFT), and each row's
expectation is then an elementwise function of the row's own parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax.scipy.special import erf

from .response import CensoredNormalRows, ResponseModel

__all__ = [
    "NormalWindowedRows",
    "Window",
    "expectation_weights",
    "gaussian_cf",
    "windowed_expectation",
    "windowed_spectrum",
]

# the window's erf edge sits this many sigma past R (flat to Phi(-7) ~ 1e-12 inside R)
_EDGE = 7.0
# and the sample grid runs this many sigma past the edge (the window below 1e-16 there)
_TAIL = 9.0


@dataclass(frozen=True)
class Window:
    """The window `omega` and the sample grid of the windowed curvature (module
    docstring). `R`: the flat half-width; `sigma`: the erf edge's width; `Tmax`: the
    frequency cutoff (the kernel grid's top and the samples' spacing `pi / Tmax`)."""

    R: float = 12.0
    sigma: float = 1.0
    Tmax: float = 32.0

    def __post_init__(self):
        if not (self.R > 0 and self.sigma > 0 and self.Tmax > 0):
            raise ValueError(f"Window: R, sigma and Tmax must be positive; got {self}.")

    @property
    def half(self) -> float:
        """Half-width of the sample grid."""
        return self.R + (_EDGE + _TAIL) * self.sigma

    @property
    def step(self) -> float:
        return math.pi / self.Tmax

    @property
    def size(self) -> int:
        return int(math.ceil(2.0 * self.half / self.step)) + 1

    def grid(self):
        """The sample nodes `x_g` (S,), from `-half` at spacing `pi / Tmax`."""
        return -self.half + self.step * jnp.arange(self.size)

    def omega(self, x):
        edge = self.R + _EDGE * self.sigma
        s = math.sqrt(2.0) * self.sigma
        return 0.5 * (erf((edge - x) / s) + erf((edge + x) / s))

    def covers(self, reach) -> bool:
        """Is `|eta| <= reach` inside the flat part?"""
        return float(reach) <= self.R

    def widened(self, reach, factor=1.25):
        """A window whose flat part covers `reach` with headroom."""
        return Window(max(self.R, factor * float(reach)), self.sigma, self.Tmax)


def _kappa(x):
    """The averaging density for the left slope: N(0, 1), well inside any flat part."""
    return jnp.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _kappa_cdf(x):
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def windowed_spectrum(c, x0, step, tau):
    """`psi(t_k) = step sum_g c_g e^{-i t_k (x0 + g step)}` (n, ntau) on the kernel grid
    `tau` (`t_k = k dt`, `dt step = 2 pi / N`, `N = 2 (ntau - 1)`): one FFT of length N
    (samples past N fold onto the period, as the kernel's own sums do)."""
    ntau = tau.shape[0]
    N = 2 * (ntau - 1)
    n, S = c.shape
    if S > N:
        k = -(-S // N)
        c = jnp.pad(c, ((0, 0), (0, k * N - S))).reshape(n, k, N).sum(axis=1)
    else:
        c = jnp.pad(c, ((0, 0), (0, N - S)))
    F = jnp.fft.fft(c, axis=1)[:, :ntau]
    return step * jnp.exp(-1j * tau[None, :] * x0) * F


def expectation_weights(phi, V, m, tau, wq, x0, step, S):
    """`w_ig` (n, S) of `E g~_i(m_i + o_i) = g_i(m_i) + sum_g w_ig c_ig` for the
    zero-mean offset with CF `phi` (n, ntau) on the grid `(tau, wq)` and variance `V`
    (n,) (module docstring): one inverse FFT over the grid."""
    ntau = tau.shape[0]
    N = 2 * (ntau - 1)
    pos = tau > 0
    cv = jnp.where(pos, wq / jnp.where(pos, tau, 1.0) ** 2, 0.0)
    A = cv[None, :] * (phi - 1.0) * jnp.exp(1j * tau[None, :] * (m[:, None] - x0))
    # sum_k A_k e^{-i t_k g step} = sum_k A_k e^{-2 pi i k g / N}: an FFT over k
    F = jnp.fft.fft(jnp.pad(A, ((0, 0), (0, N - ntau))), axis=1)
    idx = jnp.arange(S) % N
    w = (step / jnp.pi) * jnp.real(F[:, idx])
    return w - (step / jnp.pi) * 0.5 * wq[0] * V[:, None]


def windowed_expectation(g_at_m, c, w):
    """`E g~_i(m_i + o_i)` (n,) from the row's value at its mean, its windowed curvature
    samples and the law's weights (`expectation_weights`)."""
    return g_at_m + jnp.sum(w * c, axis=1)


@dataclass(frozen=True)
class _WindowedBase(ResponseModel):
    """A spectrum row (`cf_spectral`) given by its log-likelihood `g_i` and the window.
    Subclasses supply `_ll(params, z) -> (g, g', g'')` (elementwise, z broadcast against
    the per-row params). aux = `(params, c, a)`: the row's params, its windowed curvature
    samples (n, S) and left slope (n,) (`build`)."""

    window: Window = field(default_factory=Window)
    softplus_rows = True
    spectral_cumulant = "spectrum"

    @property
    def spectral_Tmax(self) -> float:
        return float(self.window.Tmax)

    def _ll(self, params, z):
        raise NotImplementedError

    def build(self, params):
        """The kernel aux for rows `params` (each leaf (n,)): the curvature sampled on the
        window's grid and the left slope. Differentiable in the params."""
        x = self.window.grid()
        p2 = jax.tree_util.tree_map(lambda a: jnp.asarray(a)[:, None], params)
        _, g1, g2 = self._ll(p2, x[None, :])
        c = -self.window.omega(x)[None, :] * g2
        step = self.window.step
        a = step * jnp.sum(_kappa(x)[None, :] * g1 + c * (1.0 - _kappa_cdf(x))[None, :], axis=1)
        return (params, c, a)

    # --- the spectrum-row contract (`cf_spectral`) ---------------------------------------

    def softplus_terms(self, aux):
        return aux[2], ()

    def spectral_rows(self, aux, tau):
        _, c, _ = aux
        w = self.window
        x = w.grid()
        psi = windowed_spectrum(c, -w.half, w.step, tau)
        S = w.step * jnp.sum(c, axis=1)
        mu = -w.step * jnp.sum(c * x[None, :], axis=1)
        return psi, S, mu

    def spectral_derivs(self, aux, z):
        params, _, a = aux
        g, g1, g2 = self._ll(params, z)
        return a * z - g, a - g1, -g2

    def spectral_scale(self, aux):
        return self.window.step * jnp.sum(jnp.abs(aux[1]), axis=1)

    def spectral_extent(self, aux, offset):
        return float(jnp.max(jnp.abs(jnp.asarray(offset)))) + self.window.half

    def terms(self, eta, aux):
        g, g1, g2 = self._ll(aux[0], eta)
        return g, g1, -g2


@dataclass(frozen=True)
class NormalWindowedRows(_WindowedBase):
    """The normal transformation model's rows (`response.CensoredNormalRows`: exact,
    left-, right- and interval-censored at `(h_lo, h_hi)`) as windowed spectrum rows.
    params = `(h_lo, h_hi, exact, has_lo, has_hi)`."""

    def _ll(self, params, z):
        h_lo, h_hi, exact, has_lo, has_hi = params
        shape = jnp.broadcast_shapes(jnp.shape(z), jnp.shape(h_lo))
        b = lambda a: jnp.broadcast_to(a, shape)  # noqa: E731
        ll, g1, w = CensoredNormalRows().terms(
            b(z), (b(h_lo), b(h_hi), b(exact), b(has_lo), b(has_hi)))
        return ll, g1, -w


def gaussian_cf(V, tau):
    """The CF of N(0, V_i) on the grid, (n, ntau)."""
    return jnp.exp(-0.5 * jnp.asarray(V)[:, None] * tau[None, :] ** 2)

