r"""Rows on the spectral CF kernel by their windowed curvature.

Any row whose log-likelihood `g_i(eta)` is smooth in eta enters the kernel (`cf_spectral`,
cumulant "spectrum") through the Fourier transform of a curvature. `g_i''` itself need not
have one: a normal row's tails are quadratic (`g'' -> -1`), a Student-t row's curvature
decays like `1 / eta^2` (a kink in the transform at 0). The windowed curvature always does:

    c_i(eta) = -omega(eta - x0_i) g_i''(eta),    psi_i(t) = INT c_i(eta) e^{-it eta} d eta,

`omega` a smooth window, flat on `|eta - x0_i| <= R` around the row's own centre `x0_i`.
The row `g~_i` with `g~'' = -c` that agrees with `g` on the flat part has linear tails:
slope `a_i` on the left and `a_i - S_i` on the right, `S_i = psi_i(0)`. As a kernel row it
is `a_i eta - G_i(eta)` with `G_i'' = c_i`: the kernel reads `psi_i`, `S_i` and `mu_i = -INT
eta c_i`, and nothing downstream of its per-row multiplier changes. Every offset law the
kernel offers (mixture, Gaussian, point) and every design collapse (two-level, levels,
Chebyshev in x, sparse) apply as they stand.

A row may also carry an exposure term `- w_i e^eta` (`log_rate`), which the kernel
integrates in closed form by the offset's MGF: a Gumbel row's exponential tail goes there,
and only the remainder is windowed (its curvature stays O(1) where the tail's would reach
e^R).

The window. `x0_i` and `R` are fixed between rebuilds, so `psi_i` changes only when the
row does. The error is the mass of eta_i outside the flat part times `g - g~` there, so the
caller must keep each row's reach inside it (`transformation._cover_window`: recentre a
row that drifts, widen R when a row's reach exceeds it).

Numerics. `c_i` is sampled at `x0_i - half + g step`, `step = pi / Tmax`, the kernel grid's
dual: on a kernel grid `t_k = k Tmax / (ntau - 1)`, `psi_i(t_k)` is an FFT of length
`2 (ntau - 1)` of the samples times the phase `e^{-i t_k (x0_i - half)}`. `Tmax` must pass
the decay of `psi_i`, which depends on how close the row's likelihood has complex zeros to
the real axis: `tail_bound` measures `sum_i INT_T^2T 2 |psi_i| / t^2 dt`, which bounds the
truncation of every effect update and expectation (`|phi| <= 1`, `|chi - 1| <= 2`), and the
caller doubles T until it is negligible.

The left slope comes from a smooth average, not a one-sided sum: with `kappa` a density
inside the flat part and `K` its CDF, `a_i = INT kappa g_i' + INT c_i (1 - K)`.

Expectations (the h-step and the ELBO). With the law of eta_i fixed, `E g~_i(m_i + o_i)` is
linear in `c_i`:

    E g~_i = g_i(m_i) + sum_g w_ig c_ig,
    w_ig = (h / pi) [sum_{k>0} (wq_k / t_k^2) Re((phi_ik - 1) e^{i t_k (m_i - x_ig)})
                     - wq_0 V_i / 2],

the module identity against the point mass at m_i (`expectation_weights`, one inverse FFT
per law); the exposure term adds `- exp(m_i + log w_i + log E e^{o_i})`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.special import erf

from .mellin import cloglog_cumulant
from .response import CensoredNormalRows, ResponseModel

__all__ = [
    "GumbelWindowedRows",
    "LogisticWindowedRows",
    "NormalWindowedRows",
    "Window",
    "WindowedRows",
    "autodiff_derivs",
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
    docstring). `R`: the flat half-width around each row's centre; `sigma`: the erf
    edge's width; `Tmax`: the frequency cutoff (the kernel grid's top and the samples'
    spacing `pi / Tmax`)."""

    R: float = 12.0
    sigma: float = 1.0
    Tmax: float = 8.0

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
        """The sample offsets from a row's centre (S,), from `-half` at `pi / Tmax`."""
        return -self.half + self.step * jnp.arange(self.size)

    def omega(self, x):
        """The window at offset `x` from the centre."""
        edge = self.R + _EDGE * self.sigma
        s = math.sqrt(2.0) * self.sigma
        return 0.5 * (erf((edge - x) / s) + erf((edge + x) / s))

    def with_(self, R=None, Tmax=None):
        return Window(self.R if R is None else float(R), self.sigma,
                      self.Tmax if Tmax is None else float(Tmax))


def _kappa(x):
    """The averaging density for the left slope: N(0, 1) about the centre."""
    return jnp.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _kappa_cdf(x):
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def windowed_spectrum(c, x0, step, tau):
    """`psi_i(t_k) = step sum_g c_ig e^{-i t_k (x0_i + g step)}` (n, ntau) on the kernel
    grid `tau` (`t_k = k dt`, `dt step = 2 pi / N`, `N = 2 (ntau - 1)`); `x0` (n,) or a
    scalar, the first sample's position. One FFT of length N (samples past N fold onto the
    period, which leaves `psi` at the grid's frequencies exact)."""
    ntau = tau.shape[0]
    N = 2 * (ntau - 1)
    n, S = c.shape
    if S > N:
        k = -(-S // N)
        c = jnp.pad(c, ((0, 0), (0, k * N - S))).reshape(n, k, N).sum(axis=1)
    else:
        c = jnp.pad(c, ((0, 0), (0, N - S)))
    F = jnp.fft.fft(c, axis=1)[:, :ntau]
    x0 = jnp.broadcast_to(jnp.asarray(x0, dtype=float), (n,))
    return step * jnp.exp(-1j * tau[None, :] * x0[:, None]) * F


def expectation_weights(phi, V, m, tau, wq, x0, step, S):
    """`w_ig` (n, S) of `E g~_i(m_i + o_i) = g_i(m_i) + sum_g w_ig c_ig` for the
    zero-mean offset with CF `phi` (n, ntau) on the grid `(tau, wq)` and variance `V`
    (n,), the samples at `x0_i + g step` (module docstring): one inverse FFT."""
    ntau = tau.shape[0]
    N = 2 * (ntau - 1)
    pos = tau > 0
    cv = jnp.where(pos, wq / jnp.where(pos, tau, 1.0) ** 2, 0.0)
    shift = jnp.asarray(m) - jnp.asarray(x0)
    A = cv[None, :] * (phi - 1.0) * jnp.exp(1j * tau[None, :] * shift[:, None])
    # sum_k A_k e^{-i t_k g step} = sum_k A_k e^{-2 pi i k g / N}: an FFT over k
    F = jnp.fft.fft(jnp.pad(A, ((0, 0), (0, N - ntau))), axis=1)
    idx = jnp.arange(S) % N
    w = (step / jnp.pi) * jnp.real(F[:, idx])
    return w - (step / jnp.pi) * 0.5 * wq[0] * jnp.asarray(V)[:, None]


def windowed_expectation(g_at_m, c, w):
    """`E g~_i(m_i + o_i)` (n,) from the row's value at its mean, its windowed curvature
    samples and the law's weights (`expectation_weights`)."""
    return g_at_m + jnp.sum(w * c, axis=1)


def gaussian_cf(V, tau):
    """The CF of N(0, V_i) on the grid, (n, ntau)."""
    return jnp.exp(-0.5 * jnp.asarray(V)[:, None] * tau[None, :] ** 2)


def autodiff_derivs(loglik, params, z):
    """`(g, g', g'')` of an elementwise `loglik(params, z)` by autodiff, `z` and the
    params broadcast to one shape first (each entry its own scalar function)."""
    shape = jnp.broadcast_shapes(jnp.shape(z), *(jnp.shape(p) for p in params))
    p = tuple(jnp.broadcast_to(a, shape) for a in params)
    z = jnp.broadcast_to(jnp.asarray(z, dtype=float), shape)

    def g1(zz):
        return jax.grad(lambda u: jnp.sum(loglik(p, u)))(zz)

    return loglik(p, z), g1(z), jax.grad(lambda u: jnp.sum(g1(u)))(z)


@partial(jax.jit, static_argnums=0)
def _samples_jit(row, params, centre):
    return row._samples(params, centre, row.window)


@dataclass(frozen=True)
class WindowedRows(ResponseModel):
    """A spectrum row (`cf_spectral`) given by its log-likelihood and the window.

    Subclasses give `loglik(params, z)`, elementwise in z broadcast against the per-row
    params, smooth in z on the flat part: the row minus its exposure term, if it has one.
    `derivs(params, z) -> (g, g', g'')` defaults to autodiff (`autodiff_derivs`); a
    closed form can override it. `log_rate(params)` (n,) is the exposure term's `log w`
    (`-inf` where a row has none), or None for no exposure term.

    aux = `(params, c, a, x0)` (`build`): the params (each (n,)), the windowed curvature
    samples (n, S), the left slope (n,) and the centres (n,)."""

    window: Window = field(default_factory=Window)
    softplus_rows = True
    spectral_cumulant = "spectrum"
    # None, or the fraction of Tmax past which the spectrum is tapered to 0 (`taper`)
    taper_from = None

    @property
    def spectral_Tmax(self) -> float:
        return float(self.window.Tmax)

    def taper(self, tau):
        """The spectrum's taper on the frequencies `tau`: 1 below `taper_from` Tmax, then
        a C-infinity step to 0 at Tmax (every derivative vanishing at both ends). A row
        whose spectrum still has content at Tmax (a sharp row, its Tmax set by a measured
        error) otherwise ends the frequency integrals with a jump, and the trapezoid
        ladder then converges only as dtau^2 (`cf_spectral`'s aliasing check never
        passes); tapered, it converges geometrically. The taper drops the band
        [taper_from Tmax, Tmax] smoothly, which the Tmax check measures with the rest. 1
        everywhere when `taper_from` is None."""
        tau = jnp.asarray(tau)
        if self.taper_from is None:
            return jnp.ones_like(tau)
        a = float(self.taper_from)
        x = jnp.clip((tau / self.window.Tmax - a) / (1.0 - a), 0.0, 1.0)

        def f(u):
            pos = u > 0.0
            return jnp.where(pos, jnp.exp(-1.0 / jnp.where(pos, u, 1.0)), 0.0)

        return 1.0 - f(x) / (f(x) + f(1.0 - x))

    def loglik(self, params, z):
        raise NotImplementedError

    def derivs(self, params, z):
        return autodiff_derivs(self.loglik, params, z)

    def log_rate(self, params):
        return None

    def _samples(self, params, centre, window):
        x = window.grid()
        z = jnp.asarray(centre)[:, None] + x[None, :]
        p2 = tuple(jnp.asarray(a)[:, None] for a in params)
        _, g1, g2 = self.derivs(p2, z)
        c = -window.omega(x)[None, :] * g2
        a = window.step * jnp.sum(_kappa(x)[None, :] * g1
                                  + c * (1.0 - _kappa_cdf(x))[None, :], axis=1)
        return c, a

    def build(self, params, centre):
        """The kernel aux for rows `params` (a tuple of (n,) leaves) windowed about
        `centre` (n,). Differentiable in the params."""
        params = tuple(jnp.asarray(p, dtype=float) for p in params)
        centre = jnp.asarray(centre, dtype=float)
        c, a = _samples_jit(self, params, centre)
        return (params, c, a, centre)

    def tail_bound(self, params, centre, ntau=257):
        """`sum_i INT_T^{2T} 2 |psi_i(t)| / t^2 dt` at `T = Tmax`, from samples at twice
        the resolution: the truncation bound on every expectation and effect update at
        this Tmax (module docstring)."""
        w2 = self.window.with_(Tmax=2.0 * self.window.Tmax)
        params = tuple(jnp.asarray(p, dtype=float) for p in params)
        c, _ = self._samples(params, jnp.asarray(centre, dtype=float), w2)
        tau = jnp.linspace(0.0, w2.Tmax, ntau)
        psi = windowed_spectrum(c, 0.0, w2.step, tau)
        top = tau >= self.window.Tmax
        f = jnp.where(top, 2.0 * jnp.abs(psi) / jnp.where(top, tau, 1.0) ** 2, 0.0)
        dt = tau[1] - tau[0]
        wts = jnp.where(top, dt, 0.0)
        wts = wts.at[jnp.argmax(top)].mul(0.5).at[-1].mul(0.5)
        return float(jnp.sum(f * wts[None, :]))

    # --- the spectrum-row contract (`cf_spectral`) ---------------------------------------

    def softplus_terms(self, aux):
        return aux[2], ()

    def exposure(self, aux):
        lr = self.log_rate(aux[0])
        return None if lr is None else jnp.asarray(lr, dtype=jnp.float64)

    def spectral_rows(self, aux, tau):
        _, c, _, x0 = aux
        w = self.window
        x = x0[:, None] + w.grid()[None, :]
        psi = windowed_spectrum(c, x0 - w.half, w.step, tau) * self.taper(tau)[None, :]
        S = w.step * jnp.sum(c, axis=1)
        mu = -w.step * jnp.sum(c * x, axis=1)
        return psi, S, mu

    def spectral_derivs(self, aux, z):
        params, _, a, _ = aux
        g, g1, g2 = self.derivs(params, z)
        return a * z - g, a - g1, -g2

    def spectral_scale(self, aux):
        return self.window.step * jnp.sum(jnp.abs(aux[1]), axis=1)

    def spectral_extent(self, aux, offset):
        dev = jnp.max(jnp.abs(jnp.asarray(offset) - aux[3]))
        return float(dev) + self.window.half

    def terms(self, eta, aux):
        """The whole row (the exposure term included) at eta: `(ll, grad, weight)`."""
        params = aux[0]
        g, g1, g2 = self.derivs(params, eta)
        lr = self.log_rate(params)
        if lr is None:
            return g, g1, -g2
        r = jnp.exp(eta + lr)
        return g - r, g1 - r, -g2 + r


@dataclass(frozen=True)
class NormalWindowedRows(WindowedRows):
    """The normal transformation model's rows (`response.CensoredNormalRows`: exact,
    left-, right- and interval-censored at `(h_lo, h_hi)`) as windowed rows.
    params = `(h_lo, h_hi, exact, has_lo, has_hi)`."""

    def _full(self, params, z):
        shape = jnp.broadcast_shapes(jnp.shape(z), *(jnp.shape(p) for p in params))
        b = tuple(jnp.broadcast_to(a, shape) for a in params)
        return CensoredNormalRows().terms(jnp.broadcast_to(z, shape), b)

    def loglik(self, params, z):
        return self._full(params, z)[0]

    def derivs(self, params, z):
        ll, g1, w = self._full(params, z)
        return ll, g1, -w


@dataclass(frozen=True)
class LogisticWindowedRows(WindowedRows):
    """The logistic transformation rows (`transformation.logistic_rows`) as windowed
    rows: `y eta - s1 A(eta + c1) - s2 A(eta + c2) + const`, A = softplus. params =
    `(y, s1, c1, s2, c2, const)`."""

    def loglik(self, params, z):
        return self.derivs(params, z)[0]

    def derivs(self, params, z):
        y, s1, c1, s2, c2, const = params
        g, g1, g2 = y * z + const, y + 0.0 * z, 0.0 * z
        for s, c in ((s1, c1), (s2, c2)):
            sig = jax.nn.sigmoid(z + c)
            g = g - s * jax.nn.softplus(z + c)
            g1 = g1 - s * sig
            g2 = g2 - s * sig * (1.0 - sig)
        return g, g1, g2


@dataclass(frozen=True)
class GumbelWindowedRows(WindowedRows):
    """The Gumbel-max transformation rows (`transformation.gumbel_rows`, Gumbel-min in
    its flipped frame) as windowed rows: the remainder `y eta - s G(eta + c) + const`
    windowed, G the cloglog cumulant, and the exponential tail `- w e^eta` as the
    exposure term. params = `(y, s, c, log_w, const)`, `log_w = -inf` for no tail."""

    def loglik(self, params, z):
        return self.derivs(params, z)[0]

    def derivs(self, params, z):
        y, s, c, _, const = params
        G0, G1, G2 = cloglog_cumulant(z + c)
        return y * z - s * G0 + const, y - s * G1, -s * G2

    def log_rate(self, params):
        return params[3]
