r"""The complementary log-log cumulant and its Fourier kernel, from a Mellin transform.

Every proportional-hazards likelihood with censoring is built from two functions of the
linear predictor: the rate `e^eta` (an exact event, survival past a time) and the
probability of an event inside a window, `log(1 - exp(-e^eta))` (left or interval
censoring under proportional hazards, right censoring under reverse proportional hazards,
a cloglog binary response). The rate integrates against any Gaussian-mixture offset in
closed form (the log-normal MGF). The second does not, and this module puts it in the form
the spectral CF kernel (`cf_spectral`) integrates exactly.

The cumulant
------------
Write the window term as `log(1 - exp(-e^z)) = z - G(z)` with

    G(z) = z - log(1 - exp(-e^z)),    G'(z) = 1 - x / (e^x - 1),    x = e^z.

`G` is convex and increasing with tail slopes 0 (z -> -inf, where G ~ x/2) and 1 (z ->
+inf, where G - z decays like e^{-x}): the same tails as the logistic cumulant softplus,
so a cloglog row `y eta - y G(eta) - w e^eta` is the logistic row with `G` in place of
`A` plus a closed-form rate term. `G''` is a probability density on the real line.

The kernel, from the Mellin transform
-------------------------------------
The spectral identity needs `psi(t) = INT G''(z) e^{-itz} dz`, the Fourier transform of
`G''` (logistic: `pi t / sinh(pi t)`). In `x = e^z` a Fourier transform in `z` is a
Mellin transform in `x`, and the window term has a classical one: for Re s > 0,

    INT_0^inf x^{s-1} log(1 - e^{-x}) dx = -Gamma(s) zeta(s + 1)

(expand `log(1 - e^{-x}) = -sum_k e^{-kx} / k`, each term a Gamma integral). Two
integrations by parts move the transform to `g'' = -G''` (the boundary terms vanish for Re
s > 0), giving `INT e^{sz} G''(z) dz = s^2 Gamma(s) zeta(s + 1)`. That is analytic up to
the line Re s = 0 because `G''` is integrable, and on it, at `s = -it`,

    psi(t) = -t^2 Gamma(-it) zeta(1 - it).

The double pole of `Gamma(s) zeta(s + 1)` at s = 0 (the linear tail of the window term) is
what the `t^2` cancels: `psi(0) = 1`, the total mass of `G''`. Unlike the logistic
kernel `psi` is complex (G'' is skewed: a long e^z tail on the left, a doubly
exponential one on the right), with `psi(-t) = conj(psi(t))`, so the half-line form of
the identity holds with `Re[psi(t) (...)]`. Its linear term at 0 vanishes, because the
mean of `G''` is 0 (the `1/eps` terms of `Gamma(eps) zeta(1 + eps) = 1/eps^2 + (gamma -
gamma)/eps + O(1)` cancel), so `psi(t) = 1 + O(t^2)`. The t = 0 limit and the affine term of
the identity are then the logistic ones: the tail slopes are the same 0 and 1.

`|Gamma(-it)| = sqrt(pi / (t sinh(pi t)))`, so `|psi(t)| ~ sqrt(2 pi) t^{3/2} e^{-pi t/2}
|zeta(1 - it)|`: half the logistic kernel's decay rate, so the grid reaches about twice
as far in t at the same tolerance and needs twice the nodes for the same period.

Numerics: `Gamma` by SciPy's complex `loggamma`; `zeta(1 - it)` by Euler-Maclaurin with
N = 30 terms and 12 Bernoulli corrections (abs. error < 1e-16 on the |t| <= 60 the grids
use; `tests/test_cloglog.py` checks it against a direct Fourier transform of `G''`). Both
run once per grid in NumPy and are cached.
"""

from __future__ import annotations

import math
from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from scipy.special import loggamma

__all__ = [
    "cloglog_cumulant",
    "cloglog_frequency_grid",
    "cloglog_psi",
    "cloglog_tail_Tmax",
]

# B_2, B_4, ..., B_24
_BERNOULLI = (
    1 / 6, -1 / 30, 1 / 42, -1 / 30, 5 / 66, -691 / 2730, 7 / 6, -3617 / 510,
    43867 / 798, -174611 / 330, 854513 / 138, -236364091 / 2730,
)


def _zeta(s, N=30):
    """Riemann zeta at complex `s` (1-D array, `s != 1`) by Euler-Maclaurin summation."""
    s = np.asarray(s, dtype=complex)
    k = np.arange(1, N, dtype=float)
    out = np.sum(k[None, :] ** (-s[:, None]), axis=1)
    out = out + N ** (1.0 - s) / (s - 1.0) + 0.5 * N ** (-s)
    rising = s.copy()  # s (s + 1) ... (s + 2j - 2)
    power = N ** (-s - 1.0)  # N^{-s - 2j + 1}
    for j, b in enumerate(_BERNOULLI, start=1):
        out = out + b / math.factorial(2 * j) * rising * power
        rising = rising * (s + 2 * j - 1) * (s + 2 * j)
        power = power / N**2
    return out


def cloglog_psi(t):
    """`psi(t) = -t^2 Gamma(-it) zeta(1 - it)` (complex NumPy array), the Fourier
    transform of `G''`; `psi(0) = 1`."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    pos = t != 0.0
    tt = np.where(pos, t, 1.0)
    val = -(tt**2) * np.exp(loggamma(-1j * tt)) * _zeta(1.0 - 1j * tt)
    return np.where(pos, val, 1.0 + 0.0j)


@lru_cache(maxsize=None)
def cloglog_tail_Tmax(tol: float) -> float:
    """Smallest `Tmax` past which `|psi(t)| <= tol` (the cutoff rule of the logistic
    kernel's `cf_offset._psi_tail_Tmax`), from `|psi|` on a fine grid: `|zeta(1 - it)|`
    oscillates, so the rule takes the last crossing."""
    t = np.linspace(0.0, 80.0, 16001)
    big = np.nonzero(np.abs(cloglog_psi(t)) > float(tol))[0]
    return float(t[min(big[-1] + 1, t.shape[0] - 1)]) if big.size else 1.0


@lru_cache(maxsize=64)
def _psi_on_grid(Tmax: float, ntau: int):
    return cloglog_psi(np.linspace(0.0, Tmax, ntau))


def cloglog_frequency_grid(Tmax, ntau):
    """Half-line grid `[0, Tmax]` with trapezoid weights and the cloglog kernel `psi`
    (complex), the counterpart of `cf_offset._frequency_grid`."""
    tau = jnp.linspace(0.0, Tmax, ntau)
    dtau = Tmax / (ntau - 1)
    wq = jnp.full((ntau,), dtau).at[0].set(0.5 * dtau).at[-1].set(0.5 * dtau)
    psi = jnp.asarray(_psi_on_grid(float(Tmax), int(ntau)), dtype=jnp.complex128)
    return tau, wq, psi


def cloglog_cumulant(z):
    """`(G, G', G'')` at `z`, `G(z) = z - log(1 - exp(-e^z))`, stable everywhere: series in
    `x = e^z` below 1e-5 (where `z - log(...)` cancels), `log1p` above 1, and `G'' = x (x
    e^x - e^x + 1) / (e^x - 1)^2` (`response.cloglog_curv`)."""
    from .response import cloglog_curv, cloglog_phi  # circular-import guard

    z = jnp.asarray(z)
    x = jnp.exp(z)
    tiny = x < 1e-5
    big = x > 1.0
    xm = jnp.where(tiny | big, 0.5, x)
    xb = jnp.where(big, x, 2.0)
    G = jnp.where(
        tiny,
        x * (0.5 - x / 24.0),
        jnp.where(big, z - jnp.log1p(-jnp.exp(-xb)), -jnp.log(-jnp.expm1(-xm) / xm)),
    )
    G1 = jnp.where(tiny, x * (0.5 - x / 12.0), 1.0 - cloglog_phi(jnp.where(tiny, 1.0, x)))
    return G, G1, cloglog_curv(x)
