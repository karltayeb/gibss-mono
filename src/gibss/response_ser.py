"""Response-model per-column SER kernel.

One kernel for every family: per-feature MAP (Newton/MM on the response's working
residual + curvature) + Laplace scale + a Gauss-Hermite tail over the effect `b`.
The family enters only through a `ResponseModel.terms(eta, aux) -> (loglik, grad,
weight)`. `order=1` recovers the Laplace evidence.

This is the generic form of the logistic `quadrature_ser`: with `Bernoulli` it
reproduces it. Offset integration is NOT a kernel option: wrap the family in
`response.Smoothed` and pass `aux = (y, offset_var)`. `aux` may therefore be any
pytree of per-row arrays; the kernels broadcast it leaf-wise and never look inside. The
observation `y` is itself a leaf-wise pytree (a bare array, or `(y, n_trials)` for the
Binomial family), so the kernels that unpack `(y, ov)` still broadcast `y` with `_tmap`.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from .engine import BaseSERState
from .operators import DesignOperator
from .response import GH, Bernoulli, JJFixed, ResponseModel, Smoothed
from ._numerics import (
    _cheb_fit_matrix,
    _clenshaw,
    _clenshaw_batched,
    _gh_rule,
    _normal_logpdf,
)

__all__ = [
    "glm_ser",
    "glm_ser_nodes",
    "glm_center_ser",
    "glm_center_ser_nodes",
    "build_ser_state",
    "glm_profile_map",
    "glm_profile_ser",
    "glm_profile_ser_nodes",
    "glm_jj_ser",
    "glm_vi_ser",
    "glm_vi_gh_ser",
    "glm_vi_profile_ser",
    "glm_linear_ser",
    "glm_linear_profile_ser",
]

_tmap = jax.tree_util.tree_map


def _posterior_moments(logint, b_nodes, dll_nodes):
    """Posterior summaries from GH node integrands (shared by the SER tails).

    Returns (mu, var, log_norm, coefficient_kl): the normalized node weights give the
    per-feature posterior moments of b, the log normalizer is the feature evidence,
    and `coefficient_kl = E_q[dll] - log_norm` is the per-feature KL term.
    """
    log_norm = jax.nn.logsumexp(logint, axis=0)
    pw = jnp.exp(logint - log_norm)
    mu = jnp.sum(pw * b_nodes, axis=0)
    var = jnp.sum(pw * b_nodes**2, axis=0) - mu**2
    coefficient_kl = jnp.sum(pw * dll_nodes, axis=0) - log_norm
    return mu, var, log_norm, coefficient_kl


def _laplace_var_at_order_one(var, precision, order):
    """The per-feature variance the quad kernels report at `order == 1`.

    One GH node sits at the mode, so the node-measure moments (`_posterior_moments`) give
    `var = 0`: a degenerate quadrature, not a posterior variance. The kernel already has the
    Laplace precision `H = sum_i x^2 A''(eta_mode) + 1/pv` (it placed the node with it), and
    `1/H` is the variance the order-1 kernel MEANS -- the Laplace approximation N(mode, 1/H),
    the m=1 arm of the quadrature family. It matters downstream: `var` feeds the message
    variance every Smoothed offset scheme integrates, the ELBO, and the Q1 -> Q2 moment
    reduction (`glm.to_gaussian_family`). At `order >= 2` the quadrature variance is the
    posterior variance estimate and is returned unchanged. `order` is static."""
    if int(order) == 1:
        return 1.0 / precision
    return var


def _stein_sums(W, u, w):
    """Gauss-Hermite node sums that give the v-derivatives of the Gaussian expectation
    for free (no extra likelihood pass), for the joint (m, v) Newton of the vi_gh kernels.

    For `b ~ N(m, v)` written as `b = m + sqrt(2 v) u` on the GH nodes `u` with weights
    `W`, Stein's identities `E[(b - m)/v f(b)] = E[f'(b)]` and
    `E[((b - m)^2/v^2 - 1/v) f(b)] = E[f''(b)]` applied to `f(b) = A''(offset + x b)` give

        x   E[A'''(.)]  = sqrt(2 / v) * T3,   T3 = sum_k W_k u_k        w_k
        x^2 E[A''''(.)] = T4 / v,             T4 = sum_k W_k (2 u_k^2 - 1) w_k

    from the weights `w_k = A''` already evaluated at the nodes. (A caller that places its
    nodes at `|x| sqrt(2v) u` rather than `x sqrt(2v) u` has `b - m = sign(x) sqrt(2v) u`
    and must put `sign(x)` on the odd sum `T3`.) `W` and `u` are the (order,)
    weights/nodes and `w` is (order, *entry); returns `(E[w], T3, T4)`, each with
    the node axis reduced, as ONE variadic reduction so the (expensive, table-Clenshaw)
    producer of `w` is fused and evaluated once: three separate reductions let XLA
    duplicate it into each consumer (doubling the per-iteration cost), and a contraction
    against a (3, order) weight matrix materializes the (order, *entry) tensor instead."""
    lead = (-1,) + (1,) * (jnp.ndim(w) - 1)
    W, u = W.reshape(lead), u.reshape(lead)
    zero = jnp.zeros((), w.dtype)
    return jax.lax.reduce(
        (W * w, W * u * w, W * (2.0 * u**2 - 1.0) * w),
        (zero, zero, zero),
        lambda a, b: tuple(ai + bi for ai, bi in zip(a, b)),
        (0,),
    )


class _TermsView:
    """A response-like view exposing one half of a split scheme (`plugin_terms` or
    `residual_terms`, see `Smoother.residual_order`) as `.terms(eta, aux)`, so helpers
    written against `response.terms` (e.g. `_background`) can integrate each half on its
    own GH node set."""

    __slots__ = ("_fn",)

    def __init__(self, fn):
        self._fn = fn

    def terms(self, eta, aux):
        return self._fn(eta, aux)


def _gh_split(response, order, closed=False):
    """`(rules, views)` for integrating `response.terms` over b ~ N(m, v) by GH: one
    (nodes, weights, view) per part. A split scheme (a Chebyshev offset table with
    `residual_order` below `order`) gets its exact plug-in base on the kernel's `order`
    nodes and its tabulated residual on `residual_order` nodes -- the residual carries the
    per-entry Clenshaw cost, so this is the CAVI kernel's dominant saving -- and the two
    GH sums add (E[.] is linear). Anything else is one part on `order` nodes.

    `closed=True` (for kernels that integrate per entry, like `glm_vi_gh_ser`) lets a
    smoother whose plug-in half has a closed-form Gaussian integral over b
    (`plugin_integrated_terms`, e.g. `CharFnGaussRef`) skip GH for that half: its part is
    `(None, None, fn)` and the kernel calls `fn(eta, ve, aux)` once per entry."""
    sm = getattr(response, "smoother", None)
    ro = getattr(sm, "residual_order", None)
    if ro == "auto":
        # The residual is ~100x smaller than the base, and the GH error is geometric in
        # the node count, so it reaches the base's ABSOLUTE accuracy with ~8 fewer nodes
        # (a few for the smooth small-variance columns, ~10 at the hard large-x^2 v end).
        # Tied to the kernel's order so a caller asking for a high order gets it on both
        # halves. Floor of 5: below that the residual's own shape is under-resolved.
        ro = max(5, int(order) - 8)
    if closed and isinstance(response, Smoothed) and hasattr(sm, "plugin_integrated_terms"):
        # the plug-in half integrates over b in closed form (a Gaussian-offset reference:
        # the effect only widens its variance), so it is one evaluation per entry, not
        # `order`; the tabulated residual keeps its GH rule. A closed part is
        # `(None, None, fn(eta, ve, aux) -> (E ll, E g, E w, T3, T4))`.
        base = response.base
        ro = order if ro is None else min(ro, order)
        nodes_np, logw_np = _gh_rule(ro)
        return [
            (None, None, lambda eta, ve, aux: sm.plugin_integrated_terms(base, eta, ve, aux)),
            (jnp.asarray(nodes_np), jnp.exp(jnp.asarray(logw_np)) / jnp.sqrt(jnp.pi),
             _TermsView(lambda eta, aux: sm.residual_terms(base, eta, aux))),
        ]
    if isinstance(response, Smoothed) and ro is not None and ro < order:
        base = response.base
        parts = [
            (order, _TermsView(lambda eta, aux: sm.plugin_terms(base, eta, aux))),
            (ro, _TermsView(lambda eta, aux: sm.residual_terms(base, eta, aux))),
        ]
    else:
        parts = [(order, response)]
    out = []
    for o, view in parts:
        nodes_np, logw_np = _gh_rule(o)
        out.append((jnp.asarray(nodes_np), jnp.exp(jnp.asarray(logw_np)) / jnp.sqrt(jnp.pi), view))
    return out


def _joint_newton_step(m, v, G, W, S3, S4, inv_pv, max_step: float = 4.0):
    """One safeguarded joint Newton step on the per-feature Gaussian-VI stationarity
    conditions, in `(m, lambda = 1/v)`:

        r1 = G - m/pv = 0             (score:     G = sum_i x E_b[g])
        r2 = lambda - 1/pv - W = 0    (Price:     W = sum_i x^2 E_b[w])

    with the exact Jacobian from the third/fourth cumulant sums `S3 = sum_i x^3 E[A''']`,
    `S4 = sum_i x^4 E[A'''']` (`_stein_sums`):

        dr1/dm = -(1/pv + W)      dr1/dlambda =  v^2 S3 / 2
        dr2/dm = -S3              dr2/dlambda =  1 + v^2 S4 / 2

    The classic alternation (Newton on m at fixed v, then v <- 1/(1/pv + W)) is a Jacobi
    iteration on this system whose error contracts at rate ~sqrt(v^3/2) |S3|: it is fast for
    well-supported columns but crawls (alternating-sign steps, rate ~0.4) on weakly supported
    ones (v ~ prior variance), and the max-over-features tolerance makes the whole batch pay
    for them. The joint step removes the coupling, so every feature converges quadratically.

    Safeguards: the joint step is used only where the 2x2 system is a well-posed descent
    system (`d > 0`, `det < 0`, i.e. the same sign structure as at the optimum), keeps
    lambda within [1/4, 4] of its current value, and climbs the ELBO: its directional
    derivative along the ELBO gradient in (m, log v), (r1, (1 - v (1/pv + W)) / 2) by
    Price, is >= 0. Elsewhere the plain alternation step is taken, which always climbs
    (its m-step has r1's sign, its log v-step the gradient's). The sign test alone is not
    enough: a root-finding step need not ascend, and on a sparse centered Poisson column
    (x up to 6.7, v near the prior) it pointed m against the score; the line search
    halved it 30 times, accepted nothing, and the solve sat 25 nats below the optimum. The m-step is clipped to +-`max_step` (the undamped Newton step overshoots to
    +-inf on a (near-)separated column at large prior variance). Both branches share the
    fixed point. Returns `(m_new, v_new, resid)` with `resid = max_j max(|dm|, |dlambda|/lambda)`."""
    lam = 1.0 / v
    prec = inv_pv + W
    r1 = G - inv_pv * m
    r2 = lam - prec
    a = -prec
    b = 0.5 * v**2 * S3
    c = -S3
    d = 1.0 + 0.5 * v**2 * S4
    det = a * d - b * c
    det_safe = jnp.where(det != 0.0, det, -1.0)
    dm = -(d * r1 - b * r2) / det_safe
    dl = -(-c * r1 + a * r2) / det_safe
    lam_j = prec  # the alternation's v-update (Price at the current iterate)
    dm_j = r1 / prec  # the alternation's Newton m-step at fixed v
    ok = (d > 0.0) & (det < 0.0) & (lam + dl > 0.25 * lam) & (lam + dl < 4.0 * lam)
    dlogv = -jnp.log(jnp.where(ok, lam + dl, lam) / lam)
    ok = ok & (r1 * dm + 0.5 * (1.0 - v * prec) * dlogv >= 0.0)
    dm = jnp.where(ok, dm, dm_j)
    lam_new = jnp.where(ok, lam + dl, lam_j)
    dm = jnp.clip(dm, -max_step, max_step)
    resid = jnp.maximum(jnp.max(jnp.abs(dm)), jnp.max(jnp.abs(lam_new - lam) / lam))
    return m + dm, 1.0 / lam_new, resid


def _monotone_newton(evaluate, m0, v0, inv_pv, n_iter, tol, noise):
    """Joint (m, 1/v) Newton (`_joint_newton_step`) with a per-column backtracking line
    search in (m, log v) on the ELBO, for the Gaussian-VI kernels.

    `evaluate(m, v) -> (f, G, W, S3, S4)`: the per-column ELBO (any per-column constant
    dropped) and the score, Price weight and Stein sums the Newton step reads. A proposal
    is accepted only where it does not lower `f` (within `noise`, the roundoff floor of
    the row sums), else its step is halved; the accepted candidate's sums feed the next
    proposal, so a converging solve costs one evaluation per iteration as before. Without
    the line search the Newton map 2-cycles on a (near-)separated column at large prior
    variance: the curvature collapses as |m| grows, v jumps toward the prior variance, the
    curvature recovers, and the iterates never settle (the cycle loses O(1) nats per
    step, far above the floor). Returns `(m, v)`.

    Stops when every column's step is below `tol` in m and log v -- or when the steps have
    reached the evaluation noise of the cumulant: below `_FLOOR_STEP` and no longer
    shrinking (not halved against the smallest step yet, `_FLOOR_PATIENCE` iterations
    running). A converging Newton shrinks its step every iteration (quadratically), so it
    never trips this; at the noise floor (a Chebyshev/CF table over a wide offset puts it
    near 1e-7 in m) the steps only bounce, and the line search, which accepts moves within
    the roundoff floor, lets the iterates random-walk further the longer it runs (1e-5 in
    m after 100 iterations on a random intercept's per-row spread, at 40x the time of
    stopping at the floor)."""
    m0 = jnp.asarray(m0)
    v0 = jnp.asarray(v0)

    def body(state):
        m, v, f, G, W, S3, S4, _, it, best, stall = state
        m_n, v_n, _ = _joint_newton_step(m, v, G, W, S3, S4, inv_pv)
        dm, dlv = m_n - m, jnp.log(v_n) - jnp.log(v)

        def shrink(ls):
            a, done, acc, k = ls
            mc, vc = m + a * dm, v * jnp.exp(a * dlv)
            cand = evaluate(mc, vc)
            fc = cand[0]
            take = (~done) & jnp.isfinite(fc) & (fc >= f - noise * (1.0 + jnp.abs(f)))
            new = tuple(jnp.where(take, c, o) for c, o in zip((mc, vc) + tuple(cand), acc))
            return jnp.where(take | done, a, 0.5 * a), done | take, new, k + 1

        one = jnp.ones_like(m)
        _, _, (m_new, v_new, f_new, G_new, W_new, S3_new, S4_new), _ = jax.lax.while_loop(
            lambda ls: (ls[3] < 30) & ~jnp.all(ls[1]),
            shrink,
            (one, jnp.zeros_like(m, dtype=bool), (m, v, f, G, W, S3, S4), 0),
        )
        resid = jnp.maximum(
            jnp.max(jnp.abs(m_new - m)), jnp.max(jnp.abs(jnp.log(v_new) - jnp.log(v)))
        )
        stall = jnp.where(resid < 0.5 * best, 0, stall + 1)
        best = jnp.minimum(best, resid)
        floor = (resid < _FLOOR_STEP) & (stall >= _FLOOR_PATIENCE)
        return (m_new, v_new, f_new, G_new, W_new, S3_new, S4_new,
                jnp.where(floor, 0.0, resid), it + 1, best, stall)

    f0, G0, W0, S30, S40 = evaluate(m0, v0)
    m, v, *_ = jax.lax.while_loop(
        lambda st: (st[8] < n_iter) & (st[7] > tol),
        body,
        (m0, v0, f0, G0, W0, S30, S40, jnp.inf, 0, jnp.inf, 0),
    )
    return m, v


# `_monotone_newton`'s noise-floor stop: steps below `_FLOOR_STEP` that have not halved
# for `_FLOOR_PATIENCE` iterations are bouncing in the cumulant's evaluation noise.
# TODO: both constants are hand-picked, and the rule infers the floor from step sizes
# instead of measuring it. A solve on the alternation fallback that contracts linearly at
# rate > ~0.8 halves its step more slowly than every 3 iterations, so the rule can stop it
# while it still converges (error ~ step * rate / (1 - rate), ~4e-5 in m against tol
# 1e-8); no test covers such a column. A principled stop: quit when the Newton step's
# predicted gain 0.5 g' H^-1 g falls below the evaluation error of f (the roundoff
# `noise` here; the Chebyshev `cheb_tol` / CF aliasing estimate for table cumulants,
# passed through `evaluate`).
_FLOOR_STEP = 1e-5
_FLOOR_PATIENCE = 3


def _background(response, offset, aux, c, mode: str = "exact", degree: int = 40):
    """All-rows sums (W, G, L) of (weight, grad, loglik) at eta = offset + c, per c_j.

    The x-free (intercept) part of a profiled per-column fit: it depends only on the
    scalar intercept `c` (a (p,) vector, one per feature), NOT on the design column, so
    it is shared across features/nodes. `mode="exact"` sums directly O(n*p); "chebyshev"
    fits a 1-D surrogate of c -> sum_i f(offset_i + c) once (O(n*D)) then evaluates at c
    (O(D*p)) -- the win when the intercept is re-profiled per feature/node on sparse.
    A response with a closed form for these sums (`ResponseModel.shift_sums`, e.g. the
    log link, where `e^{offset_i + c}` factors) uses it regardless of `mode`: exact, and
    O(n) once plus O(1) per c.
    """
    offset = jnp.asarray(offset)
    aux = _tmap(jnp.asarray, aux)
    c = jnp.asarray(c)
    shift_sums = getattr(response, "shift_sums", None)  # a _TermsView has none
    closed = shift_sums(offset, aux, None) if shift_sums is not None else None
    if closed is not None:
        return closed(c)
    if mode == "chebyshev":
        xnodes_np, P_np = _cheb_fit_matrix(degree)
        xnodes, P = jnp.asarray(xnodes_np), jnp.asarray(P_np)
        c_lo, c_hi = jnp.min(c) - 0.5, jnp.max(c) + 0.5
        c_nodes = 0.5 * (c_hi + c_lo) + 0.5 * (c_hi - c_lo) * xnodes  # (D+1,)
        eta = offset[:, None] + c_nodes[None, :]  # (n, D+1)
        ll, g, w = response.terms(eta, _tmap(lambda a: a[:, None], aux))
        aw, ag, al = P @ jnp.sum(w, 0), P @ jnp.sum(g, 0), P @ jnp.sum(ll, 0)
        t = (2.0 * c - (c_hi + c_lo)) / (c_hi - c_lo)  # map to [-1, 1]
        return _clenshaw(aw, t), _clenshaw(ag, t), _clenshaw(al, t)
    # exact: sum over rows at eta = offset + c, for c of any shape ((p,) or (order, p))
    lead = (-1,) + (1,) * c.ndim
    eta0 = offset.reshape(lead) + c[None, ...]  # (n, *c.shape)
    # Insert c.ndim singletons after the row axis but KEEP each leaf's trailing axes,
    # so a per-row mixture leaf (n, K) stays (n, 1.., K) instead of flattening n*K.
    reshape_row = lambda a: a.reshape((a.shape[0],) + (1,) * c.ndim + a.shape[1:])  # noqa: E731
    ll, g, w = response.terms(eta0, _tmap(reshape_row, aux))
    return jnp.sum(w, 0), jnp.sum(g, 0), jnp.sum(ll, 0)


def _profile_null(response, offset, aux, n_iter: int = 80):
    """Profiled null intercept c0 = argmax_c sum_i loglik(offset_i + c) at b = 0, and
    the all-rows null loglik there. Generic Newton on the response score/curvature."""
    offset = jnp.asarray(offset)
    aux = _tmap(jnp.asarray, aux)

    def body(state):
        c, it = state
        _, g, w = response.terms(offset + c, aux)
        step = jnp.sum(g) / jnp.maximum(jnp.sum(w), 1e-8)
        return c + jnp.clip(step, -4.0, 4.0), it + 1

    c0, _ = jax.lax.while_loop(lambda s: s[1] < n_iter, body, (0.0, 0))
    ll0 = jnp.sum(response.terms(offset + c0, aux)[0])
    return c0, ll0


@partial(jax.jit, static_argnames=("response", "n_iter", "background", "degree"))
def glm_profile_map(
    op,
    aux,
    offset,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    n_iter: int = 60,
    tol: float = 1e-8,
    background: str = "exact",
    degree: int = 40,
):
    """Per-column MAP with a PROFILED per-feature intercept (b0_j, b_j): a 2-D Newton
    on (b0, b) per feature, split into the all-rows intercept background + the
    support-only correction. Generic over `response`; reduces to `local_irls_centered`
    for Bernoulli. Returns (b, b0, var, laplace_log_bf).

    Only the x^0 terms (intercept score g0, curvature H00, evidence ll) use the
    background; everything with an x factor (gb, H0b, Hbb) is support-only, so on a
    sparse `op` the correction is O(nnz) and only the background sees all rows.
    """
    aux = _tmap(jnp.asarray, aux)
    offset = jnp.asarray(offset)
    aux_e = _tmap(op.broadcast_rows, aux)
    off_e = op.broadcast_rows(offset)
    inv_pv = 1.0 / prior_variance

    def _bg(b0):
        return _background(response, offset, aux, b0, background, degree)

    def newton(b, b0):
        b0_e = op.broadcast_cols(b0)
        eta = off_e + b0_e + op.column_linpred(b)  # support entries carry x*b
        eta0 = off_e + b0_e  # b = 0 background config
        _, g, w = response.terms(eta, aux_e)
        _, g0, w0 = response.terms(eta0, aux_e)
        BGw, BGg, _ = _bg(b0)
        H00 = BGw + op.local_moment(0, w - w0)  # all rows (bg) + support correction
        H0b = op.local_moment(1, w)  # support (x factor)
        Hbb = op.local_moment(2, w) + inv_pv  # support
        gb0 = BGg + op.local_moment(0, g - g0)  # all-rows intercept score
        gb = op.local_moment(1, g) - inv_pv * b  # support effect score
        return H00, H0b, Hbb, gb0, gb

    c0, ll_null = _profile_null(response, offset, aux)

    def body(state):
        b, b0, _, it = state
        H00, H0b, Hbb, gb0, gb = newton(b, b0)
        det = H00 * Hbb - H0b**2
        db0 = jnp.clip((Hbb * gb0 - H0b * gb) / det, -4.0, 4.0)
        db = jnp.clip((H00 * gb - H0b * gb0) / det, -4.0, 4.0)
        resid = jnp.maximum(jnp.max(jnp.abs(db)), jnp.max(jnp.abs(db0)))
        return b + db, b0 + db0, resid, it + 1

    b, b0, _, _ = jax.lax.while_loop(
        lambda s: (s[3] < n_iter) & (s[2] > tol),
        body,
        (jnp.zeros(op.p), jnp.full(op.p, c0), jnp.inf, 0),
    )
    ok = jnp.isfinite(b) & jnp.isfinite(b0)
    b = jnp.where(ok, b, 0.0)
    b0 = jnp.where(ok, b0, c0)

    H00, H0b, Hbb, _, _ = newton(b, b0)
    schur = Hbb - H0b**2 / H00  # profiled curvature (includes the prior in Hbb)
    var = 1.0 / schur
    _, _, BGll = _bg(b0)
    eta = off_e + op.broadcast_cols(b0) + op.column_linpred(b)
    eta0 = off_e + op.broadcast_cols(b0)
    ll_alt = BGll + op.local_moment(
        0, response.terms(eta, aux_e)[0] - response.terms(eta0, aux_e)[0]
    )
    log_bf = (
        (ll_alt - ll_null)
        - 0.5 * b**2 / prior_variance
        - 0.5 * jnp.log(prior_variance * schur)
    )
    return b, b0, var, log_bf


def _glm_profile_ser_impl(
    op,
    aux,
    offset,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    order: int = 15,
    n_iter: int = 30,
    background: str = "exact",
    node_intercept: str = "linear",
    node_newton: int = 4,
):
    """Shared body of `glm_profile_ser` / `glm_profile_ser_nodes`. Per-column
    profiled-intercept SER: glm_profile_map mode + a GH tail over b with per-node
    intercept. Response-generic form of `ser_ops.profile_ser`.

    node_intercept: 'linear' (Cox-Reid one step) or 'newton' (re-profile b0 at each
    node via the row-background -- more accurate in the tails, cheap under chebyshev).
    Returns the 8-tuple (mu, var, feature_log_bf, coefficient_kl, b0_hat, precision,
    b_nodes, log_node_weight): the profiled per-feature Laplace summaries plus the
    adaptive-GH nodes over b and their log-unnormalized weights (each (order, p)). The
    b-posterior the nodes represent is the profile-marginalized one -- the object the
    profiled model's self-normalized offset fold consumes. For a `quadratic` response
    prefer `glm_linear_profile_ser` (closed form; the engine enforces this)."""
    aux = _tmap(jnp.asarray, aux)
    offset = jnp.asarray(offset)
    aux_e = _tmap(op.broadcast_rows, aux)
    off_e = op.broadcast_rows(offset)

    b_hat, b0_hat, var_lap, _ = glm_profile_map(
        op,
        aux,
        offset,
        prior_variance,
        response,
        n_iter,
        background=background,
        degree=40,
    )
    sigma = jnp.sqrt(var_lap)

    def _ll_g_w(b, b0):
        b0e = op.broadcast_cols(b0)
        return response.terms(off_e + b0e + op.column_linpred(b), aux_e)

    def _bg(c):
        return _background(response, offset, aux, c, background, 40)

    # Cox-Reid re-centering slope c = H0b / H00 at the mode
    _, _, w = _ll_g_w(b_hat, b0_hat)
    _, _, w0 = response.terms(off_e + op.broadcast_cols(b0_hat), aux_e)
    BGw, _, _ = _bg(b0_hat)
    H00 = BGw + op.local_moment(0, w - w0)
    c_slope = op.local_moment(1, w) / H00

    c0, ll_null = _profile_null(response, offset, aux)

    nodes_np, log_w_np = _gh_rule(order)
    nodes, log_w = jnp.asarray(nodes_np), jnp.asarray(log_w_np)
    b_nodes = (
        b_hat[None, :] + jnp.sqrt(2.0) * sigma[None, :] * nodes[:, None]
    )  # (order, p)
    b0_nodes = b0_hat[None, :] - c_slope[None, :] * (
        b_nodes - b_hat[None, :]
    )  # Cox-Reid

    def _supp_gw(b, b0):  # per-node support corrections to the intercept score/curv
        _, s, wf = _ll_g_w(b, b0)
        _, s0, w0f = response.terms(off_e + op.broadcast_cols(b0), aux_e)
        return op.local_moment(0, s - s0), op.local_moment(0, wf - w0f)

    if node_intercept == "newton":
        for _ in range(node_newton):  # fully profile b0 at each node
            BGw_n, BGg, _ = _bg(b0_nodes)
            sg, sw = jax.vmap(_supp_gw)(b_nodes, b0_nodes)
            b0_nodes = b0_nodes + jnp.clip((BGg + sg) / (BGw_n + sw), -4.0, 4.0)

    _, _, BGll = _bg(b0_nodes)  # (order, p)

    def node_term(node, lw, b, b0, bgll):
        b0e = op.broadcast_cols(b0)
        ll = response.terms(off_e + b0e + op.column_linpred(b), aux_e)[0]
        ll0 = response.terms(off_e + b0e, aux_e)[0]
        supp = op.local_moment(0, ll - ll0)
        dll = bgll + supp - ll_null  # node loglik rel the profiled null
        logint = (
            lw
            + node**2
            + dll
            + _normal_logpdf(b, prior_variance)
            + jnp.log(jnp.sqrt(2.0) * sigma)
        )
        return logint, dll

    logint, dll_nodes = jax.vmap(node_term)(nodes, log_w, b_nodes, b0_nodes, BGll)
    mu, var, log_norm, coefficient_kl = _posterior_moments(logint, b_nodes, dll_nodes)
    var = _laplace_var_at_order_one(var, 1.0 / var_lap, order)
    return mu, var, log_norm, coefficient_kl, b0_hat, 1.0 / var_lap, b_nodes, logint


@partial(
    jax.jit,
    static_argnames=(
        "response",
        "order",
        "n_iter",
        "background",
        "node_intercept",
        "node_newton",
    ),
)
def glm_profile_ser(
    op,
    aux,
    offset,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    order: int = 15,
    n_iter: int = 30,
    background: str = "exact",
    node_intercept: str = "linear",
    node_newton: int = 4,
):
    """Per-column profiled-intercept SER: `(mu, var, feature_log_bf, coefficient_kl,
    b0_hat, precision)`. See `_glm_profile_ser_impl` for the method and
    `glm_profile_ser_nodes` for the raw quadrature nodes the self-normalized offset
    fold consumes."""
    return _glm_profile_ser_impl(
        op, aux, offset, prior_variance, response, order, n_iter,
        background, node_intercept, node_newton,
    )[:6]


@partial(
    jax.jit,
    static_argnames=(
        "response",
        "order",
        "n_iter",
        "background",
        "node_intercept",
        "node_newton",
    ),
)
def glm_profile_ser_nodes(
    op,
    aux,
    offset,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    order: int = 15,
    n_iter: int = 30,
    background: str = "exact",
    node_intercept: str = "linear",
    node_newton: int = 4,
):
    """`glm_profile_ser` plus the raw quadrature representation of the (profiled)
    per-feature posterior: `(mu, var, feature_log_bf, coefficient_kl, b0_hat,
    precision, b_nodes, log_node_weight)`, the last two each (order, p).
    `softmax(log_node_weight)` over all (node, feature) is the SER's joint posterior
    over (node, feature) -- the `(b_nodes, logW)` contract the self-normalized offset
    fold consumes under `intercept='profiled'`."""
    return _glm_profile_ser_impl(
        op, aux, offset, prior_variance, response, order, n_iter,
        background, node_intercept, node_newton,
    )


def build_ser_state(
    mu,
    var,
    feature_log_bf,
    coefficient_kl,
    prior_variance,
    null_log_marginal=0.0,
    b_nodes=None,
    log_node_weight=None,
):
    """Assemble a `BaseSERState` from a kernel's per-feature outputs.

    `feature_log_bf[j]` is the per-feature log Bayes factor RELATIVE to the SER's
    b=0 null at the current offset (what the kernels natively produce and what
    `alpha` needs). `null_log_marginal` is that same b=0 null's log marginal (a
    per-SER scalar, on the kernel's scale). The state stores the ABSOLUTE marginal
    `feature_log_marginal = feature_log_bf + null_log_marginal` plus the null, so
    `BaseSERState.feature_log_bf` recovers the input and the two stored terms are on
    one scale (comparable across kernels). `alpha` is unchanged (softmax is
    shift-invariant, so relative vs absolute makes no difference)."""
    p = feature_log_bf.shape[0]
    log_norm = jax.nn.logsumexp(feature_log_bf)
    alpha = jnp.exp(feature_log_bf - log_norm)
    alpha = alpha / jnp.sum(alpha)
    log_pi = -jnp.log(float(p))
    kl = float(
        jnp.sum(alpha * (jnp.log(alpha + 1e-30) - log_pi))
        + jnp.sum(alpha * coefficient_kl)
    )
    null_log_marginal = float(null_log_marginal)
    feature_log_marginal = jnp.asarray(feature_log_bf) + null_log_marginal
    return BaseSERState(
        mu=mu,
        var=var,
        alpha=alpha,
        pi=jnp.full(p, 1.0 / p),
        prior_variance=float(prior_variance),
        feature_log_marginal=feature_log_marginal,
        marginal_log_likelihood=float(log_norm - jnp.log(float(p)) + null_log_marginal),
        null_log_marginal=null_log_marginal,
        kl=kl,
        b_nodes=b_nodes,
        log_node_weight=log_node_weight,
    )


def _mm_step_size(m_new, m):
    """Scale-aware size of one MM step, `max_j |dm_j| / (1 + |m_j|)`: the jj kernels'
    stopping statistic. The MM contracts linearly (rate ~0.2-0.5), so a step of `tol`
    leaves the fixed point ~`tol` away in relative terms -- far below what the sweep-level
    alpha-SKL stop (1e-4) resolves; an absolute 1e-8 cost ~25% more iterations for nothing
    the fit could see."""
    return jnp.max(jnp.abs(m_new - m) / (1.0 + jnp.abs(m_new)))


@partial(jax.jit, static_argnames=("response", "n_iter"))
def glm_jj_ser(
    op,
    aux,
    offset,
    prior_variance,
    response: ResponseModel = Smoothed(Bernoulli(), JJFixed()),
    n_iter: int = 100,
    tol: float = 1e-6,
):
    """Conjugate quadratic-bound SER: the classic localjj fixed point behind the
    response seam. The per-ENTRY tilt is not free state -- it is a function of the
    per-feature posterior, xi_ij^2 = E_q[eta_ij^2] = (offset + x m)^2 + x^2 v + ov --
    so the TUNER lives here (where (m, v) exist), while every evaluation goes through
    `response.terms` with the kernel-built entry-shaped tilt in aux. Alternates the
    tilt with the exact Gaussian update of the fixed-tilt bound (conjugate: the bound
    is quadratic in eta) -- monotone MM, no Newton, no GH; the evidence is the JJ
    ELBO in closed form (a certified lower bound, integrated exactly).

    `aux = (y, ov)` for a random offset o ~ N(offset, ov), or plain `y` for a fixed
    offset. `response` must be a fixed-tilt quadratic-bound family
    (Smoothed(Bernoulli(), JJFixed())): the conjugate update is exact only because
    the bound is quadratic. Matches `ser_ops.localjj_ser(variational=True)`.
    Returns (m, v, log_bf, coefficient_kl) with coefficient_kl = KL(q_j || prior)
    (the `build_ser_state` contract; log_bf here IS the per-feature ELBO - null).
    `tol` is on the scale-aware MM step (`_mm_step_size`)."""
    if not (isinstance(response, Smoothed) and isinstance(response.smoother, JJFixed)):
        raise TypeError(
            "glm_jj_ser needs a fixed-tilt quadratic-bound response "
            "(Smoothed(Bernoulli(), JJFixed())): the conjugate Gaussian update is "
            f"exact only for a bound quadratic in eta; got {response!r}."
        )
    y, ov = aux if isinstance(aux, tuple) else (aux, 0.0)
    y = _tmap(jnp.asarray, y)
    offset = jnp.asarray(offset)
    ov = jnp.asarray(ov)
    x = op.entry_x
    y_e = _tmap(op.broadcast_rows, y)
    off_e = op.broadcast_rows(offset)
    ov_e = op.broadcast_rows(ov) if ov.ndim else ov
    inv_pv = 1.0 / prior_variance

    def tilt(m, v):  # xi^2 = E_q[eta^2] + ov, per entry (the variational tuning)
        eta_mean = off_e + x * op.broadcast_cols(m)
        xi = jnp.sqrt(
            jnp.maximum(eta_mean**2 + x**2 * op.broadcast_cols(v) + ov_e, 1e-12)
        )
        return eta_mean, xi

    def body(state):
        m, v, _, it = state
        _, xi = tilt(m, v)
        # fixed-tilt bound at b = 0: g = y - 1/2 - tau*offset, w = tau = 2 lambda(xi),
        # so the exact Gaussian posterior of the bound is one weighted-moment pair (one
        # fused pass where the layout fuses: both reductions consume the same tilt).
        _, g, w = response.terms(off_e, (y_e, ov_e, xi))
        M1, M2 = op.local_moments(((1, g), (2, w)))
        v_new = 1.0 / (inv_pv + M2)
        m_new = v_new * M1
        return m_new, v_new, _mm_step_size(m_new, m), it + 1

    m, v, _, _ = jax.lax.while_loop(
        lambda s: (s[3] < n_iter) & (s[2] > tol),
        body,
        (jnp.zeros(op.p), jnp.full(op.p, prior_variance), jnp.inf, 0),
    )
    m = jnp.where(jnp.isfinite(m), m, 0.0)
    v = jnp.where(jnp.isfinite(v), v, prior_variance)

    # ELBO - null, all through the seam: E_q[ll(eta)] = ll(E eta) - (tau/2) x^2 v
    # because the bound is quadratic; the null is b = 0 at xi0^2 = offset^2 + ov
    # (where the bound's quadratic term vanishes). Off-support entries have
    # eta_mean = offset and xi = xi0, so ll - ll0 = 0 there: support-only, O(nnz).
    eta_mean, xi = tilt(m, v)
    xi0 = jnp.sqrt(jnp.maximum(off_e**2 + ov_e, 1e-12))
    ll, _, w = response.terms(eta_mean, (y_e, ov_e, xi))
    ll0 = response.terms(off_e, (y_e, ov_e, xi0))[0]
    elbo_rel = op.local_moment(0, ll - ll0) - 0.5 * v * op.local_moment(2, w)
    kl = 0.5 * (jnp.log(prior_variance / v) + (v + m**2) / prior_variance - 1.0)
    return m, v, elbo_rel - kl, kl




def _clenshaw2d(coeffs, ta, tb):
    """Evaluate the 2-D Chebyshev sum `sum_{j,k} coeffs[j,k] T_j(ta) T_k(tb)` at points
    `(ta, tb)` (each (p,)); `coeffs` is (D+1, D+1). Inner Clenshaw over the k (tb) axis, then
    the j (ta) axis."""
    cj = _clenshaw_batched(coeffs[None, :, :], tb[:, None])  # (p, D+1): contract k at tb
    return _clenshaw_batched(cj, ta)  # (p,): contract j at ta


def _jj_center_sums(response, offset, y, ov, a_g, b_g, with_ll):
    """All-rows off-support sums of the sparse-centered JJ fold, as functions of the two
    per-feature fill params `a = c m` (mean shift) and `bvar = c^2 v` (variance add). At the
    fill `-c_j` the tilt is `xi_i^2 = (offset_i - a)^2 + bvar + ov_i`; this returns
    `(W, G, L)` = `sum_i terms(eta_i, (y_i, ov_i, xi_i))` with `W, G` at `eta_i = offset_i`
    (the b = 0 update terms) and `L` the loglik at `eta_i = offset_i - a` (the evidence at
    the posterior-mean predictor), or `L = None` unless `with_ll`. `a_g, b_g` share any
    shape (a (p,) vector for the exact grid, a (D+1, D+1) node grid for the surrogate) and
    are broadcast against the rows."""
    lead = (-1,) + (1,) * a_g.ndim
    off_b = offset.reshape(lead)
    ov_b = ov.reshape(lead) if ov.ndim else ov
    y_b = _tmap(lambda a: a.reshape(lead), y)
    em = off_b - a_g[None, ...]
    xi = jnp.sqrt(jnp.maximum(em**2 + b_g[None, ...] + ov_b, 1e-12))
    _, g, w = response.terms(jnp.broadcast_to(off_b, xi.shape), (y_b, ov_b, xi))
    W, G = jnp.sum(w, 0), jnp.sum(g, 0)
    if not with_ll:
        return W, G, None
    ll = response.terms(em, (y_b, ov_b, xi))[0]
    return W, G, jnp.sum(ll, 0)


def _center2d_box(c, m, v):
    """The `(a_lo, a_hi, b_lo, b_hi)` box a Chebyshev surrogate is fit over: the realized
    range of `a = c m` and `bvar = c^2 v` padded by 0.5 each way (bvar floored at 0)."""
    a, bvar = c * m, c**2 * v
    return (
        jnp.min(a) - 0.5,
        jnp.max(a) + 0.5,
        jnp.maximum(jnp.min(bvar) - 0.5, 0.0),
        jnp.max(bvar) + 0.5,
    )


def _center2d_inside(c, m, v, box):
    """Do every feature's `(c m, c^2 v)` lie inside `box`?"""
    a, bvar = c * m, c**2 * v
    a_lo, a_hi, b_lo, b_hi = box
    return (
        jnp.all(a >= a_lo) & jnp.all(a <= a_hi) & jnp.all(bvar >= b_lo) & jnp.all(bvar <= b_hi)
    )


def _center2d_cheb_fit(sums, box, degree, with_ll):
    """2-D Chebyshev coefficients of each of the all-rows sums `sums(a_g, b_g, with_ll)`
    (`_jj_center_sums` / `_vi_center_sums`, partially applied: a tuple of (D+1, D+1) node
    grids, None for a sum not requested) over `box`, from one (degree+1)^2 CGL node grid:
    O(n D^2). Returns the tuple of coefficient arrays, None where the sum was None."""
    a_lo, a_hi, b_lo, b_hi = box
    xnodes_np, P_np = _cheb_fit_matrix(degree)
    xnodes, P = jnp.asarray(xnodes_np), jnp.asarray(P_np)
    a_nodes = 0.5 * (a_hi + a_lo) + 0.5 * (a_hi - a_lo) * xnodes  # (D+1,)
    b_nodes = 0.5 * (b_hi + b_lo) + 0.5 * (b_hi - b_lo) * xnodes  # (D+1,)
    grid_a = jnp.broadcast_to(a_nodes[:, None], (degree + 1, degree + 1))
    grid_b = jnp.broadcast_to(b_nodes[None, :], (degree + 1, degree + 1))
    return tuple(None if S is None else P @ S @ P.T for S in sums(grid_a, grid_b, with_ll))


def _center2d_cheb_eval(coef, box, a, bvar):
    """Evaluate one `_center2d_cheb_fit` surrogate at the per-feature `(a, bvar)` (p,):
    O(D^2 p)."""
    a_lo, a_hi, b_lo, b_hi = box
    ta = (2.0 * a - (a_hi + a_lo)) / (a_hi - a_lo)  # (p,) -> [-1, 1]
    tb = (2.0 * bvar - (b_hi + b_lo)) / (b_hi - b_lo)
    return _clenshaw2d(coef, ta, tb)


@partial(jax.jit, static_argnames=("response", "n_iter", "background", "degree"))
def glm_jj_center_ser(
    op,
    aux,
    offset,
    center,
    prior_variance,
    response: ResponseModel = Smoothed(Bernoulli(), JJFixed()),
    n_iter: int = 100,
    tol: float = 1e-6,
    background: str = "chebyshev",
    degree: int = 16,
):
    """Sparse-CENTERED conjugate JJ SER: localjj on `eta = offset + (x_ij - c_j) b`, the
    centered analogue of `glm_jj_ser`. A zero design entry is not a point mass at o=0 but the
    fill `-c_j`, and the JJ tilt there is `xi^2 = (offset - c_j m)^2 + c_j^2 v + ov` -- TWO
    per-feature params (mean shift `c_j m`, variance add `c_j^2 v`). So the all-rows
    off-support background is a 2-D Chebyshev surrogate in `(a=c m, bvar=c^2 v)`
    (`_center2d_cheb_fit` of `_jj_center_sums`), corrected on the O(nnz) support entries, as
    `glm_center_ser` splits the quad kernel with the 1-D `_background`. `center` is c (p,),
    GIVEN. The evidence is the JJ ELBO (a certified lower bound), integrated exactly. Returns
    (m, v, log_bf, coefficient_kl); shared intercept only.

    The surrogate is fit per ROUND, not per MM iteration: a round fits the box around the
    current iterates (`_center2d_box`) once -- the O(n D^2) grid, which costs more than the
    O(nnz) support pass -- then iterates the MM against that fit until it converges or an
    iterate leaves the box, in which case the next round refits around it. The MM is monotone
    from any start, so a round that converges inside its box IS the fixed point of the
    surrogate on that box; the final box equals the one a per-iteration refit would have
    used at convergence (realized range + the same padding), so the answer agrees with the
    per-iteration scheme to the surrogate's accuracy (~1e-12). `background="exact"` forms
    the (n, p) grid every iteration (validation / small p)."""
    if not (isinstance(response, Smoothed) and isinstance(response.smoother, JJFixed)):
        raise TypeError(
            "glm_jj_center_ser needs a fixed-tilt quadratic-bound response "
            f"(Smoothed(Bernoulli(), JJFixed())); got {response!r}."
        )
    y, ov = aux if isinstance(aux, tuple) else (aux, 0.0)
    y = _tmap(jnp.asarray, y)
    offset = jnp.asarray(offset)
    ov = jnp.asarray(ov)
    c = jnp.asarray(center)
    x = op.entry_x
    y_e = _tmap(op.broadcast_rows, y)
    off_e = op.broadcast_rows(offset)
    ov_e = op.broadcast_rows(ov) if ov.ndim else ov
    c_e = op.broadcast_cols(c)
    xc_e = x - c_e  # (x_ij - c_j) at support entries
    inv_pv = 1.0 / prior_variance

    def sums(a_g, b_g, with_ll):
        return _jj_center_sums(response, offset, y, ov, a_g, b_g, with_ll)

    def support(m, v):
        # O(nnz): the support entries' own b = 0 terms at the centered value (x - c), and
        # the fill terms (-c) the all-rows background counted there, to be removed.
        m_e, v_e = op.broadcast_cols(m), op.broadcast_cols(v)
        xi_s = jnp.sqrt(jnp.maximum((off_e + xc_e * m_e) ** 2 + xc_e**2 * v_e + ov_e, 1e-12))
        xi_b = jnp.sqrt(jnp.maximum((off_e - c_e * m_e) ** 2 + c_e**2 * v_e + ov_e, 1e-12))
        _, g_s, w_s = response.terms(off_e, (y_e, ov_e, xi_s))
        _, g_b, w_b = response.terms(off_e, (y_e, ov_e, xi_b))
        return (
            op.local_moment(0, xc_e * g_s),
            op.local_moment(0, xc_e**2 * w_s),
            op.local_moment(0, g_b),
            op.local_moment(0, w_b),
        )

    def moments(m, v, BGw, BGg):
        # score M1 and curvature M2 per feature at eta = offset (b = 0), tilt from (m, v):
        # all-rows background minus its support fill, plus the support's own terms. w =
        # 2 lambda(xi) depends only on the tilt, so M2 is also the evidence curvature.
        S1, S2, Sg, Sw = support(m, v)
        return S1 - c * (BGg - Sg), S2 + c**2 * (BGw - Sw)

    def mm_step(m, v, BGw, BGg):
        M1, M2 = moments(m, v, BGw, BGg)
        v_new = 1.0 / (inv_pv + M2)
        m_new = v_new * M1
        return m_new, v_new, _mm_step_size(m_new, m)

    init = (jnp.zeros(op.p), jnp.full(op.p, prior_variance), jnp.inf, 0)
    if background == "exact":

        def body(s):
            m, v, _, it = s
            BGw, BGg, _ = sums(c * m, c**2 * v, False)
            m_new, v_new, step = mm_step(m, v, BGw, BGg)
            return m_new, v_new, step, it + 1

        m, v, _, _ = jax.lax.while_loop(
            lambda s: (s[3] < n_iter) & (s[2] > tol), body, init
        )
    else:

        def round_body(s):
            m, v, _, it = s
            box = _center2d_box(c, m, v)
            cW, cG, _ = _center2d_cheb_fit(sums, box, degree, False)

            def body(t):
                m, v, _, it, _ = t
                a, bvar = c * m, c**2 * v
                BGw = _center2d_cheb_eval(cW, box, a, bvar)
                BGg = _center2d_cheb_eval(cG, box, a, bvar)
                m_new, v_new, step = mm_step(m, v, BGw, BGg)
                return m_new, v_new, step, it + 1, _center2d_inside(c, m_new, v_new, box)

            m, v, step, it, _ = jax.lax.while_loop(
                lambda t: (t[3] < n_iter) & (t[2] > tol) & t[4],
                body,
                (m, v, jnp.inf, it, jnp.array(True)),
            )
            return m, v, step, it

        m, v, _, _ = jax.lax.while_loop(
            lambda s: (s[3] < n_iter) & (s[2] > tol), round_body, init
        )
    m = jnp.where(jnp.isfinite(m), m, 0.0)
    v = jnp.where(jnp.isfinite(v), v, prior_variance)

    # evidence: E_q[ll] = ll(E eta) - (tau/2)(x-c)^2 v (quadratic bound), all rows. ll at the
    # posterior mean eta_mean = offset + (x-c) m (fill: offset - c m); the b=0 null (xi0^2 =
    # offset^2 + ov) is feature-independent, so its all-rows sum is one scalar. One final
    # background (with the loglik sum) at the converged box.
    a, bvar = c * m, c**2 * v
    if background == "exact":
        BGw, BGg, BGl = sums(a, bvar, True)
    else:
        box = _center2d_box(c, m, v)
        cW, cG, cL = _center2d_cheb_fit(sums, box, degree, True)
        BGw = _center2d_cheb_eval(cW, box, a, bvar)
        BGg = _center2d_cheb_eval(cG, box, a, bvar)
        BGl = _center2d_cheb_eval(cL, box, a, bvar)
    _, M2 = moments(m, v, BGw, BGg)
    m_e, v_e = op.broadcast_cols(m), op.broadcast_cols(v)
    em_s = off_e + xc_e * m_e
    xi_s = jnp.sqrt(jnp.maximum(em_s**2 + xc_e**2 * v_e + ov_e, 1e-12))
    em_b = off_e - c_e * m_e
    xi_b = jnp.sqrt(jnp.maximum(em_b**2 + c_e**2 * v_e + ov_e, 1e-12))
    ll_s = response.terms(em_s, (y_e, ov_e, xi_s))[0]
    ll_b = response.terms(em_b, (y_e, ov_e, xi_b))[0]
    L = BGl + op.local_moment(0, ll_s - ll_b)  # sum over ALL rows of ll at eta_mean (per j)
    xi0 = jnp.sqrt(jnp.maximum(offset**2 + ov, 1e-12))
    L0 = jnp.sum(response.terms(offset, (y, ov, xi0))[0])
    elbo_rel = (L - L0) - 0.5 * v * M2
    kl = 0.5 * (jnp.log(prior_variance / v) + (v + m**2) / prior_variance - 1.0)
    return m, v, elbo_rel - kl, kl


def _require_quadratic(kernel_name, response):
    if not getattr(response, "quadratic", False):
        raise TypeError(
            f"{kernel_name} needs a quadratic response (a Gaussian base, or "
            f"Smoothed(base, TaylorFixed()/JJFixed()) with the anchor/tilt in aux); "
            f"got {response!r}. Non-quadratic responses need glm_ser/glm_profile_ser."
        )


@partial(jax.jit, static_argnames=("response",))
def glm_linear_ser(op, aux, offset, prior_variance, response: ResponseModel):
    """Closed-form SER for a QUADRATIC response (`response.quadratic`: Gaussian base,
    or a fixed-parameter surrogate -- TaylorFixed/JJFixed with their aux-supplied
    anchor/tilt). The loglik is exactly quadratic in b, so the per-feature posterior
    is Gaussian in closed form: ONE terms pass at b = 0 replaces glm_ser's Newton
    loop and GH tail (which would numerically integrate a Gaussian it can write
    down). == glm_ser on the same response, at any order.
    Returns (m, v, log_bf, coefficient_kl)."""
    _require_quadratic("glm_linear_ser", response)
    aux = _tmap(jnp.asarray, aux)
    offset = jnp.asarray(offset)
    inv_pv = 1.0 / prior_variance
    # Quadratic response -> w is constant in eta, so g0/w are per-ROW (evaluated once at
    # b = 0, eta = offset) and the reductions are the row-weighted moments rmatvec / moment(2),
    # NOT the entry-space local_moment. This is what lets centering be exact and matrix-free:
    # pass a CenteredOperator and its rank-1 rmatvec/moment corrections carry it (row-wise,
    # O(nnz) on BCOO -- no background), where the entry-space form would fill the zeros.
    _, g0, w = response.terms(offset, aux)  # row space: g linear in eta, w constant
    S = op.rmatvec(g0)  # d/db of sum ll at b = 0
    S2w = op.moment(2, w)  # constant curvature
    prec = inv_pv + S2w
    v = 1.0 / prec
    m = v * S
    log_bf = 0.5 * S**2 * v + 0.5 * jnp.log(v / prior_variance)
    e_dll = S * m - 0.5 * S2w * (m**2 + v)  # E_q[ll(b) - ll(0)], q = N(m, v)
    return m, v, log_bf, e_dll - log_bf


@partial(jax.jit, static_argnames=("response",))
def glm_linear_profile_ser(op, aux, offset, prior_variance, response: ResponseModel):
    """Closed-form PROFILED SER for a quadratic response. Constant weights make the
    profiled null, the 2-D (b0_j, b_j) solve, and the all-rows loglik exact
    polynomials of ONE terms pass (row space O(n) + support O(nnz)): no Newton, no
    GH tail, and no background machinery -- the intercept background
    sum_i ll(offset_i + c) is itself the quadratic L0 + G0 c - W c^2 / 2, so the
    exact/chebyshev option is moot. == glm_profile_ser on the same response.
    Returns (mu, var, log_bf, coefficient_kl, b0, precision)."""
    _require_quadratic("glm_linear_profile_ser", response)
    aux = _tmap(jnp.asarray, aux)
    offset = jnp.asarray(offset)
    aux_e = _tmap(op.broadcast_rows, aux)
    off_e = op.broadcast_rows(offset)
    inv_pv = 1.0 / prior_variance

    _, g_r, w_r = response.terms(offset, aux)  # row space: the background moments
    W = jnp.sum(w_r)
    G0 = jnp.sum(g_r)
    _, g_e, w_e = response.terms(off_e, aux_e)  # support moments
    S1w = op.local_moment(1, w_e)
    S2w = op.local_moment(2, w_e)
    S1g = op.local_moment(1, g_e)

    c0 = G0 / W  # profiled null intercept (Newton on a quadratic: one exact step)
    Hbb = S2w + inv_pv
    gb = S1g - c0 * S1w  # effect score at (b0 = c0, b = 0)
    det = W * Hbb - S1w**2
    b = W * gb / det
    b0 = c0 - S1w * gb / det
    schur = Hbb - S1w**2 / W  # profiled curvature (prior included via Hbb)
    var = 1.0 / schur

    # all-rows loglik difference vs the profiled null, exact quadratic expansion
    dll = (
        G0 * (b0 - c0)
        - 0.5 * W * (b0**2 - c0**2)
        + (S1g - b0 * S1w) * b
        - 0.5 * S2w * b**2
    )
    log_bf = dll - 0.5 * b**2 * inv_pv - 0.5 * jnp.log(prior_variance * schur)
    # E_q[dll along the (exact) Cox-Reid path], q = N(b, var):
    # f(b') = dll + (b/pv)(b'-b) - 1/2 (schur - 1/pv)(b'-b)^2
    coefficient_kl = dll - 0.5 * (schur - inv_pv) * var - log_bf
    return b, var, log_bf, coefficient_kl, b0, schur


def _vi_init(p, prior_variance):
    """Gaussian-VI loop state: (m, v, v-damping, last v-step sign, residual, iteration)."""
    return (jnp.zeros(p), jnp.full(p, prior_variance), jnp.ones(p), jnp.zeros(p), jnp.inf, 0)


def _vi_resid(step, dlogv):
    return jnp.maximum(jnp.max(jnp.abs(step)), jnp.max(jnp.abs(dlogv)))


def _damped_variance_step(v, prec, lam, sgn, tol):
    """One Gaussian-VI variance step toward its fixed point `1/prec` (prec = 1/pv + sum
    x^2 w), in log v with a per-feature damping `lam` that halves (floor 1/16) when the
    step reverses direction and doubles back (cap 1) when it does not. The undamped map
    `(m, v) <- (m + clipped Newton step, 1/prec(m, v))` is not a contraction at large
    x^2 v: on a separated column at prior variance 100 it 2-cycles between two regimes
    (probit5: m 6.3 / v 45 and m 10.3 / v 6.7, with +-4 m-steps, while the true optimum is
    m 9.5 / v 15.2), for the exact schemes as much as for GH, and the iterate at n_iter was
    the answer. The damping breaks the cycle; the grow-back keeps a monotone approach at
    full speed. Returns `(v_new, lam, sgn, dlogv)` with `dlogv` the step taken."""
    dl = -jnp.log(prec) - jnp.log(v)
    moved = jnp.abs(dl) > tol
    s = jnp.sign(dl)
    lam = jnp.where(
        moved,
        jnp.where(s * sgn < 0.0, jnp.maximum(0.5 * lam, 1.0 / 16.0), jnp.minimum(2.0 * lam, 1.0)),
        lam,
    )
    return v * jnp.exp(lam * dl), lam, jnp.where(moved, s, sgn), lam * dl


@partial(jax.jit, static_argnames=("response", "n_iter"))
def glm_vi_ser(
    op,
    aux,
    offset,
    prior_variance,
    response: ResponseModel = Smoothed(Bernoulli(), GH()),
    n_iter: int = 100,
    tol: float = 1e-8,
):
    """Gaussian-restricted variational SER: q(b | gamma=j) = N(m_j, v_j), coordinate
    ascent on the per-feature ELBO

        F_j(m, v) = sum_i E_{b ~ N(m,v), o}[loglik_i(offset_i + x_ij b + o_i)]
                    - KL(N(m, v) || N(0, prior_variance)).

    The Gaussian expectation IS the smoothing seam: E over (b, o) is a Gaussian
    convolution of the cumulant with per-entry variance x^2 v + ov (independent
    Gaussians add), so the response's Ahat scheme doubles as the variational
    expectation operator -- the kernel feeds it the entry-shaped variance, exactly
    as glm_jj_ser feeds an entry-shaped tilt. Stationarity: m solves the smoothed
    score equation; 1/v = 1/pv + sum_i x^2 weight (Price's theorem: d/dv E[f] =
    1/2 E[f''], with `weight` the scheme's curvature). The scheme is the expectation
    operator for A' and A'' alike, so for an inexact scheme (GH, Taylor) the fixed point
    is that scheme's estimate of the exact optimum rather than the optimum of a
    surrogate objective (a Taylor or GH node sum differentiated in the variance tracks
    the truth worse than its curvature does); for the probit/PG mixtures it is exact;
    for JJEnvelope the weight is the MM majorizer and the iteration is coordinate ascent
    on the BOUND's ELBO, whose fixed point is classic localjj (= glm_jj_ser) exactly.
    The map is not a contraction at large x^2 v -- on a separated column at prior
    variance 100 it 2-cycles, for every scheme (see `_damped_variance_step`) -- so the
    v step is damped in log v per feature when it reverses, and the stop residual
    includes it.

    vs `glm_ser` (free-form q via the GH tail = the exact per-feature posterior,
    higher ELBO): the Gaussian restriction trades a little evidence for Gaussian
    messages that are exact within the variational family and, with a certified
    scheme, a true ELBO. `aux = (y, ov)` or plain y (ov = 0); `response` must be
    Smoothed(base, scheme) with a pointwise scheme (GH/Taylor/LogNormal/JJEnvelope).
    Returns (m, v, elbo_rel, coefficient_kl = KL(q_j || prior))."""
    if not isinstance(response, Smoothed) or response.smoother.takes_row_param:
        raise TypeError(
            "glm_vi_ser needs Smoothed(base, scheme) with a POINTWISE scheme "
            "(GH/Taylor/LogNormal/JJEnvelope): the scheme is the Gaussian expectation operator "
            f"and receives the per-entry variance x^2 v + ov; got {response!r}."
        )
    y, ov = aux if isinstance(aux, tuple) else (aux, 0.0)
    y = _tmap(jnp.asarray, y)
    offset = jnp.asarray(offset)
    ov = jnp.asarray(ov)
    x = op.entry_x
    y_e = _tmap(op.broadcast_rows, y)
    off_e = op.broadcast_rows(offset)
    ov_e = op.broadcast_rows(ov) if ov.ndim else ov
    inv_pv = 1.0 / prior_variance

    def smoothed(m, v):  # E_q terms: variance x^2 v (effect) + ov (random offset)
        ve = x**2 * op.broadcast_cols(v) + ov_e
        eta = off_e + x * op.broadcast_cols(m)
        return response.terms(eta, (y_e, ve))

    def body(state):
        m, v, lam, sgn, _, it = state
        _, g, w = smoothed(m, v)
        prec = inv_pv + op.local_moment(2, w)
        # Damp the Newton m-step (+-4 log-odds): undamped it overshoots to +-inf on a
        # (near-)separated column at large prior variance -- same trust region as glm_ser.
        step = jnp.clip((op.local_moment(1, g) - inv_pv * m) / prec, -4.0, 4.0)
        v, lam, sgn, dl = _damped_variance_step(v, prec, lam, sgn, tol)
        return m + step, v, lam, sgn, _vi_resid(step, dl), it + 1

    m, v, _, _, _, _ = jax.lax.while_loop(
        lambda s: (s[5] < n_iter) & (s[4] > tol), body, _vi_init(op.p, prior_variance)
    )
    ok = jnp.isfinite(m) & jnp.isfinite(v) & (v > 0)
    m = jnp.where(ok, m, 0.0)
    v = jnp.where(ok, v, prior_variance)

    # ELBO - baseline: E_q[ll] is EXACTLY the smoothed ll at the mean (that is what
    # the convolution computes); baseline is b = 0 with the offset variance only.
    # Off-support entries have ve = ov and eta = offset, so ll - ll0 = 0: O(nnz).
    ll = smoothed(m, v)[0]
    ll0 = response.terms(off_e, (y_e, ov_e))[0]
    kl = 0.5 * (jnp.log(prior_variance / v) + (v + m**2) / prior_variance - 1.0)
    elbo_rel = jnp.where(ok, op.local_moment(0, ll - ll0) - kl, 0.0)
    return m, v, elbo_rel, kl


def _vi_center_sums(response, offset, y, ov, a_g, b_g, with_ll):
    """All-rows off-support sums of the sparse-centered Gaussian-VI fold, as functions of
    the two per-feature fill params `a = c m` (mean shift) and `bvar = c^2 v` (variance
    add): at the fill `-c_j` the entry sees `eta_i = offset_i - a` with variance `ov_i +
    bvar`, so this returns `(W, G, L) = sum_i terms(offset_i - a, (y_i, ov_i + bvar))` --
    the smoothed curvature and score at the CURRENT mean (the Newton terms of
    `glm_vi_ser`), and the smoothed loglik there (the evidence), or `L = None` unless
    `with_ll`. `a_g, b_g` share any shape (a (p,) vector for the exact grid, a (D+1, D+1)
    node grid for the surrogate) and are broadcast against the rows."""
    lead = (-1,) + (1,) * a_g.ndim
    off_b = offset.reshape(lead)
    ov_b = ov.reshape(lead) if ov.ndim else ov
    y_b = _tmap(lambda a: a.reshape(lead), y)
    em = off_b - a_g[None, ...]
    ve = jnp.broadcast_to(ov_b + b_g[None, ...], em.shape)
    ll, g, w = response.terms(em, (y_b, ve))
    return jnp.sum(w, 0), jnp.sum(g, 0), (jnp.sum(ll, 0) if with_ll else None)


@partial(jax.jit, static_argnames=("response", "n_iter", "background", "degree"))
def glm_vi_center_ser(
    op,
    aux,
    offset,
    center,
    prior_variance,
    response: ResponseModel = Smoothed(Bernoulli(), GH()),
    n_iter: int = 100,
    tol: float = 1e-8,
    background: str = "chebyshev",
    degree: int = 16,
):
    """Sparse-CENTERED Gaussian-restricted variational SER: `glm_vi_ser` on `eta = offset +
    (x_ij - c_j) b`. The kernel folds the effect's own variance into the scheme's per-entry
    variance, `x^2 v + ov`; under centering a zero design entry is the fill `-c_j`, so the
    off-support rows see the mean shift `c_j m` AND the variance add `c_j^2 v` -- TWO
    per-feature params, which is why the 1-D `_background` of `glm_center_ser` cannot
    serve here. As in `glm_jj_center_ser`, the all-rows off-support sums are a 2-D
    Chebyshev surrogate in `(c m, c^2 v)` (`_vi_center_sums`), fit per ROUND over the box
    around the current iterates and refit when an iterate leaves it, corrected on the
    O(nnz) support entries. The Newton iteration is `glm_vi_ser`'s; the evidence is
    E_q[ll] - ll(b = 0) over all rows, the smoothed loglik at the posterior mean (that is
    what the convolution computes). `background="exact"` forms the (n, p) grid every
    iteration (validation / small p). `center` is c (p,), GIVEN; shared intercept only.
    Returns (m, v, elbo_rel, coefficient_kl = KL(q_j || prior))."""
    if not isinstance(response, Smoothed) or response.smoother.takes_row_param:
        raise TypeError(
            "glm_vi_center_ser needs Smoothed(base, scheme) with a POINTWISE scheme "
            "(GH/Taylor/LogNormal/JJEnvelope/ProbitMixture/PGMixture): the scheme is the Gaussian "
            f"expectation operator and receives the per-entry variance; got {response!r}."
        )
    y, ov = aux if isinstance(aux, tuple) else (aux, 0.0)
    y = _tmap(jnp.asarray, y)
    offset = jnp.asarray(offset)
    ov = jnp.asarray(ov)
    c = jnp.asarray(center)
    x = op.entry_x
    y_e = _tmap(op.broadcast_rows, y)
    off_e = op.broadcast_rows(offset)
    ov_e = op.broadcast_rows(ov) if ov.ndim else ov
    c_e = op.broadcast_cols(c)
    xc_e = x - c_e  # (x_ij - c_j) at support entries
    inv_pv = 1.0 / prior_variance

    def sums(a_g, b_g, with_ll):
        return _vi_center_sums(response, offset, y, ov, a_g, b_g, with_ll)

    def support(m, v):
        # O(nnz): the support entries' own smoothed terms at the centered value (x - c), and
        # the fill terms (-c) the all-rows background counted there, to be removed.
        m_e, v_e = op.broadcast_cols(m), op.broadcast_cols(v)
        ll_s, g_s, w_s = response.terms(off_e + xc_e * m_e, (y_e, xc_e**2 * v_e + ov_e))
        ll_b, g_b, w_b = response.terms(off_e - c_e * m_e, (y_e, c_e**2 * v_e + ov_e))
        return (
            op.local_moment(0, xc_e * g_s),
            op.local_moment(0, xc_e**2 * w_s),
            op.local_moment(0, g_b),
            op.local_moment(0, w_b),
            op.local_moment(0, ll_s - ll_b),
        )

    def newton(m, v, lam, sgn, BGw, BGg):
        # score sum_i (x-c) g and curvature sum_i (x-c)^2 w over ALL rows: the support's own
        # terms plus the fill's (-c) times the background minus its support part
        S1, S2, Sg, Sw, _ = support(m, v)
        prec = inv_pv + S2 + c**2 * (BGw - Sw)
        score = S1 - c * (BGg - Sg)
        step = jnp.clip((score - inv_pv * m) / prec, -4.0, 4.0)  # glm_vi_ser's trust region
        v, lam, sgn, dl = _damped_variance_step(v, prec, lam, sgn, tol)
        return m + step, v, lam, sgn, _vi_resid(step, dl)

    init = _vi_init(op.p, prior_variance)
    if background == "exact":

        def body(s):
            m, v, lam, sgn, _, it = s
            BGw, BGg, _ = sums(c * m, c**2 * v, False)
            return (*newton(m, v, lam, sgn, BGw, BGg), it + 1)

        m, v, _, _, _, _ = jax.lax.while_loop(
            lambda s: (s[5] < n_iter) & (s[4] > tol), body, init
        )
    else:

        def round_body(s):
            m, v, lam, sgn, _, it = s
            box = _center2d_box(c, m, v)
            cW, cG, _ = _center2d_cheb_fit(sums, box, degree, False)

            def body(t):
                m, v, lam, sgn, _, it, _ = t
                a, bvar = c * m, c**2 * v
                BGw = _center2d_cheb_eval(cW, box, a, bvar)
                BGg = _center2d_cheb_eval(cG, box, a, bvar)
                m, v, lam, sgn, resid = newton(m, v, lam, sgn, BGw, BGg)
                return m, v, lam, sgn, resid, it + 1, _center2d_inside(c, m, v, box)

            m, v, lam, sgn, resid, it, _ = jax.lax.while_loop(
                lambda t: (t[5] < n_iter) & (t[4] > tol) & t[6],
                body,
                (m, v, lam, sgn, jnp.inf, it, jnp.array(True)),
            )
            return m, v, lam, sgn, resid, it

        m, v, _, _, _, _ = jax.lax.while_loop(
            lambda s: (s[5] < n_iter) & (s[4] > tol), round_body, init
        )
    ok = jnp.isfinite(m) & jnp.isfinite(v) & (v > 0)
    m = jnp.where(ok, m, 0.0)
    v = jnp.where(ok, v, prior_variance)

    # evidence: all-rows smoothed loglik at (m, v) -- the background's L at the fill, the
    # support's own terms in place of its fill terms -- minus the b = 0 baseline (offset
    # variance only, feature-independent: one scalar)
    a, bvar = c * m, c**2 * v
    if background == "exact":
        _, _, BGl = sums(a, bvar, True)
    else:
        box = _center2d_box(c, m, v)
        _, _, cL = _center2d_cheb_fit(sums, box, degree, True)
        BGl = _center2d_cheb_eval(cL, box, a, bvar)
    L = BGl + support(m, v)[4]
    L0 = jnp.sum(response.terms(offset, (y, ov))[0])
    kl = 0.5 * (jnp.log(prior_variance / v) + (v + m**2) / prior_variance - 1.0)
    elbo_rel = jnp.where(ok, L - L0 - kl, 0.0)
    return m, v, elbo_rel, kl


@partial(jax.jit, static_argnames=("response", "order", "n_iter"))
def glm_vi_gh_ser(
    op,
    aux,
    offset,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    order: int = 15,
    n_iter: int = 100,
    tol: float = 1e-8,
):
    """Gaussian-restricted variational SER whose effect `b` is integrated by explicit
    Gauss-Hermite quadrature over a response that ALREADY carries the offset.

    Same q(b | gamma=j) = N(m_j, v_j) coordinate ascent as `glm_vi_ser`, but the two
    kernels take the Gaussian expectation `E_{b ~ N(m,v)}` differently:

      glm_vi_ser  : the offset AND the effect are folded through ONE Gaussian
                    convolution seam (`ve = x^2 v + ov`) -- requires a `Smoothed(base,
                    pointwise scheme)` and can only represent a SINGLE-Gaussian offset.
      glm_vi_gh_ser: the offset is pre-integrated INSIDE `response` (any
                    offset-integrated cumulant, e.g. a Chebyshev-table smoother --
                    `Smoothed(base, CharFnOffset()/Compress()/...)`), and only the
                    effect `b` is integrated here, by `order`-node GH over the fixed
                    per-row cumulant `E_b[response.terms(offset + x b, aux)]`.

    This is what CAVI in Q2 for a GLM needs: the offset under q_{-j} in Q2 is a Gaussian
    MIXTURE (a convolution of L-1 p-component mixtures), which the single-Gaussian
    convolution of `glm_vi_ser` cannot represent but a CF/table smoother can. Being GH
    over `b`, it works with ANY `response` providing a smooth cumulant `terms(eta, aux)
    -> (y*eta - Atilde, y - Atilde', Atilde'')`; a plain base (empty offset) reduces it
    to a Gaussian-VI SER with no offset integration (== glm_vi_ser with ov=0).

    `aux` is the per-row data `response.terms` consumes (the table `(y, obar, center,
    halfwidth, coef_ll, coef_g, coef_w)` for a compress/CF smoother, or plain `y` for a
    base); it is treated as an opaque pytree and broadcast leaf-wise. `offset` is the
    deterministic predictor added outside the table, and must be CONSISTENT with the
    smoother's mean convention (CharFnOffset: intercept + s; Compress: intercept only) --
    the kernel only evaluates `terms(offset + x b, aux)` and cannot detect a mismatch.
    Stationarity: m solves the GH-averaged score, 1/v = 1/pv + sum_i x^2 E_b[weight]
    (Price's theorem). Returns (m, v, elbo_rel, coefficient_kl = KL(q_j || prior)), the
    `build_ser_state` contract; `elbo_rel` is the per-feature ELBO minus the b=0 null.
    Shared intercept only (no profiled variant here)."""
    offset = jnp.asarray(offset)
    aux_e = _tmap(op.broadcast_rows, aux)
    off_e = op.broadcast_rows(offset)
    x = op.entry_x
    inv_pv = 1.0 / prior_variance

    parts = _gh_split(response, order, closed=True)  # [(nodes, weights, view)], 1 or 2
    aux_o = _tmap(lambda a: a[None, ...], aux_e)  # open the GH-node axis on aux

    def node_terms(m, v):
        # E_{b ~ N(m, v)} of the offset-integrated cumulant terms, by GH over b. The
        # variance folded here is the EFFECT's alone (x^2 v); the offset is already
        # integrated inside `response`/`aux`, so -- unlike glm_vi_ser -- there is no ov.
        # Returns the per-entry GH sums (E[ll], E[g], E[w]) plus the two Stein sums the
        # joint (m, v) Newton needs (see `_stein_sums`), all from the same node pass(es):
        # a split scheme evaluates its plug-in base and its table residual on their own
        # node sets (`_gh_split`) and the sums add. The assembled E[w] is floored at 0
        # (the scheme's convexity guard, applied to the GH average here).
        ve = x**2 * op.broadcast_cols(v)
        eta = off_e + x * op.broadcast_cols(m)
        sd = jnp.sqrt(2.0 * jnp.maximum(ve, 0.0))
        lead = (-1,) + (1,) * jnp.ndim(eta)
        acc = None
        for nodes, wts, view in parts:
            if nodes is None:  # closed-form Gaussian part (see `_gh_split(closed=True)`)
                part = view(eta, ve, aux_e)
                acc = part if acc is None else tuple(a + b for a, b in zip(acc, part))
                continue
            shft = eta[None, ...] + sd[None, ...] * nodes.reshape(lead)  # (order, *eta)
            ll, g, w = view.terms(shft, aux_o)
            W = wts.reshape(lead)
            part = (jnp.sum(W * ll, 0), jnp.sum(W * g, 0)) + _stein_sums(wts, nodes, w)
            acc = part if acc is None else tuple(a + b for a, b in zip(acc, part))
        Ell, Eg, Ew, T3, T4 = acc
        return Ell, Eg, jnp.maximum(Ew, 0.0), T3, T4

    # the b = 0 baseline of the ELBO: ve = 0, so no GH is needed (the offset is already in
    # the table -> terms at offset)
    ll0 = response.terms(off_e, aux_e)[0]
    L0 = op.local_moment(0, ll0)

    def evaluate(m, v):
        # the per-column ELBO (GH-averaged ll minus the b = 0 baseline, minus the KL) and
        # the sums the joint Newton reads, from one node pass
        ll, g, w, T3, T4 = node_terms(m, v)
        vb = op.broadcast_cols(v)
        G = op.local_moment(1, g)
        Wm = op.local_moment(2, w)
        # the nodes sit at |x| sqrt(2v) u (sd = sqrt(x^2 v)), so b - m = sign(x) sqrt(2v) u
        # and the odd Stein sum carries sign(x); the even one does not.
        S3 = op.local_moment(2, jnp.sign(x) * jnp.sqrt(2.0 / vb) * T3)  # sum_i x^3 E[A''']
        S4 = op.local_moment(2, T4 / vb)  # sum_i x^4 E[A'''']
        kl = 0.5 * (jnp.log(prior_variance / v) + (v + m**2) / prior_variance - 1.0)
        return op.local_moment(0, ll) - L0 - kl, G, Wm, S3, S4

    noise = 1e-12 * (1.0 + offset.shape[0])  # roundoff floor of the row sums
    m, v = _monotone_newton(
        evaluate, jnp.zeros(op.p), jnp.full(op.p, prior_variance), inv_pv, n_iter, tol, noise
    )
    ok = jnp.isfinite(m) & jnp.isfinite(v) & (v > 0)
    m = jnp.where(ok, m, 0.0)
    v = jnp.where(ok, v, prior_variance)

    ll = node_terms(m, v)[0]
    kl = 0.5 * (jnp.log(prior_variance / v) + (v + m**2) / prior_variance - 1.0)
    # A feature that failed to converge (reset to the null m=0) carries no evidence -> 0,
    # never the large-negative ELBO evaluated at the reset point.
    elbo_rel = jnp.where(ok, op.local_moment(0, ll - ll0) - kl, 0.0)
    return m, v, elbo_rel, kl


@partial(jax.jit, static_argnames=("response", "order", "n_iter", "background", "degree"))
def glm_vi_gh_center_ser(
    op,
    aux,
    offset,
    center,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    order: int = 15,
    n_iter: int = 100,
    tol: float = 1e-8,
    background: str = "chebyshev",
    degree: int = 40,
):
    """Sparse-CENTERED variant of `glm_vi_gh_ser`: the Gaussian-VI effect update on a
    centered design, `eta = offset + (x_ij - c_j) b`, where a zero entry is NOT a point
    mass at o=0 but at `-c_j b` (a per-feature off-support BACKGROUND). The effect `b` is
    integrated by GH over q(b)=N(m,v) as in `glm_vi_gh_ser`; the centered score/curvature
    at each GH-b node reuse `glm_center_ser`'s support+background split: support entries
    carry `(x_ij - c_j)`, and the all-rows off-support fill `-c_j` is summed once via
    `_background` (a Chebyshev-in-shift surrogate, O(n D) not O(n p)) with the support
    rows corrected out. `center` is the per-column mean `c` (p,), GIVEN. Returns
    (m, v, elbo_rel, coefficient_kl); shared intercept only."""
    offset = jnp.asarray(offset)
    c = jnp.asarray(center)
    aux_e = _tmap(op.broadcast_rows, aux)
    off_e = op.broadcast_rows(offset)
    x_e = op.entry_x
    c_e = op.broadcast_cols(c)
    xc_e = x_e - c_e  # (x_ij - c_j) at support entries
    inv_pv = 1.0 / prior_variance
    parts = _gh_split(response, order)  # [(nodes, weights, terms view)], 1 or 2 parts

    def sc_at(b, view=response):
        # centered (loglik, score, curvature) per feature at a single b (p,), all-rows:
        # support entries use (x-c); the off-support fill uses -c (the `_background` sum
        # over ALL rows, minus the support rows already counted at the support predictor).
        # `view` selects the full terms or one half of a split scheme (`_gh_split`).
        b_e = op.broadcast_cols(b)
        eta_e = off_e + xc_e * b_e  # support predictor
        eta_bg_e = off_e - c_e * b_e  # support rows at the background shift (correction)
        ll_e, g_e, w_e = view.terms(eta_e, aux_e)
        ll_b, g_b, w_b = view.terms(eta_bg_e, aux_e)
        BGw, BGg, BGl = _background(view, offset, aux, -c * b, background, degree)
        ll = BGl + op.local_moment(0, ll_e - ll_b)
        score = op.local_moment(0, xc_e * g_e) - c * (BGg - op.local_moment(0, g_b))
        curv = op.local_moment(0, xc_e**2 * w_e) + c**2 * (BGw - op.local_moment(0, w_b))
        return ll, score, curv

    def node_terms(m, v):
        # E_{b ~ N(m, v)} of the centered (ll, score, curv), by GH over b (per feature),
        # plus the Stein sums of the curvature for the joint (m, v) Newton (`_stein_sums`
        # with the per-feature centered curvature in place of the per-entry x^2 w). A
        # split scheme integrates its plug-in base and its table residual on their own
        # node sets and the sums add; the assembled curvature is floored at 0.
        sd = jnp.sqrt(2.0 * jnp.maximum(v, 0.0))
        acc = None
        for nodes, wts, view in parts:
            bk = m[None, :] + sd[None, :] * nodes[:, None]  # (order, p) per-feature b nodes
            ll_k, sc_k, cv_k = jax.vmap(lambda b, view=view: sc_at(b, view))(bk)  # (order, p)
            W = wts[:, None]
            part = (jnp.sum(W * ll_k, 0), jnp.sum(W * sc_k, 0)) + _stein_sums(wts, nodes, cv_k)
            acc = part if acc is None else tuple(a + b for a, b in zip(acc, part))
        Ell, Esc, Ecv, T3, T4 = acc
        return Ell, Esc, jnp.maximum(Ecv, 0.0), T3, T4

    ll0 = sc_at(jnp.zeros(op.p))[0]  # the b = 0 null, per feature

    def evaluate(m, v):
        # the per-feature ELBO (GH-averaged centered loglik minus the null, minus the KL)
        # and the sums the joint Newton reads, from one node pass
        ll, score, curv, T3, T4 = node_terms(m, v)
        S3 = jnp.sqrt(2.0 / v) * T3  # sum_i (x-c)^3 E[A''']
        S4 = T4 / v  # sum_i (x-c)^4 E[A'''']
        kl = 0.5 * (jnp.log(prior_variance / v) + (v + m**2) / prior_variance - 1.0)
        return (ll - ll0) - kl, score, curv, S3, S4

    noise = 1e-12 * (1.0 + offset.shape[0])  # roundoff floor of the row sums
    m, v = _monotone_newton(
        evaluate, jnp.zeros(op.p), jnp.full(op.p, prior_variance), inv_pv, n_iter, tol, noise
    )
    ok = jnp.isfinite(m) & jnp.isfinite(v) & (v > 0)
    m = jnp.where(ok, m, 0.0)
    v = jnp.where(ok, v, prior_variance)
    ll = node_terms(m, v)[0]
    kl = 0.5 * (jnp.log(prior_variance / v) + (v + m**2) / prior_variance - 1.0)
    return m, v, (ll - ll0) - kl, kl


@partial(jax.jit, static_argnames=("response", "order", "n_iter", "background", "degree"))
def glm_vi_gh_profile_ser(
    op,
    aux,
    offset,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    order: int = 15,
    n_iter: int = 60,
    tol: float = 1e-8,
    background: str = "chebyshev",
    degree: int = 40,
):
    """PROFILED-intercept variant of `glm_vi_gh_ser` (CAVI in Q2): q(b|gamma=j)=N(m_j,v_j)
    integrated by GH over b against the offset-integrated cumulant table, with a per-feature
    intercept b0_j maximized out pointwise -- never modeled as a factor, so no shared q(b0)
    variance is folded (that would double-count b0's uncertainty; the profile already
    absorbs it locally). The per-feature evidence is offset-shift invariant.

    Joint 2-D Newton on (b0, m) with the GH-averaged smoothed weights, split into the
    all-rows intercept background (`_background`) + the support-only correction, exactly as
    in `glm_vi_profile_ser` -- off-support entries have x=0 so b_j drops out there and the
    background needs no GH. v by Price + the envelope theorem (dF/db0=0 at the profiled
    point): 1/v = 1/pv + sum x^2 E_b[w]. `aux` must be built with offset_var=0 (no shared
    intercept). Returns (m, v, elbo_rel, coefficient_kl, b0, precision) -- the
    glm_profile_ser contract; elbo_rel is the profiled per-feature evidence vs the null."""
    offset = jnp.asarray(offset)
    aux_e = _tmap(op.broadcast_rows, aux)
    off_e = op.broadcast_rows(offset)
    x = op.entry_x
    inv_pv = 1.0 / prior_variance
    nodes_np, logw_np = _gh_rule(order)
    nodes = jnp.asarray(nodes_np)
    wts = jnp.exp(jnp.asarray(logw_np)) / jnp.sqrt(jnp.pi)

    def _bg(b0):
        return _background(response, offset, aux, b0, background, degree)

    c0, ll_null = _profile_null(response, offset, aux)

    def gh_terms(m, v, b0):
        # GH-average over b_j of the offset-table terms at the SUPPORT predictor
        # eta = offset + b0 + x(m + sqrt(2v) z_k); plus the x=0 config eta = offset + b0
        # (off-support: b_j drops out, no GH). Both entry-space.
        b0e = op.broadcast_cols(b0)
        me, ve = op.broadcast_cols(m), op.broadcast_cols(v)
        sd = jnp.sqrt(2.0 * jnp.maximum(x**2 * ve, 0.0))
        eta = off_e + b0e + x * me
        lead = (-1,) + (1,) * jnp.ndim(eta)
        shft = eta[None, ...] + sd[None, ...] * nodes.reshape(lead)
        aux_o = _tmap(lambda a: a[None, ...], aux_e)
        ll, g, w = response.terms(shft, aux_o)
        W = wts.reshape(lead)
        supp = (jnp.sum(W * ll, 0), jnp.sum(W * g, 0), jnp.sum(W * w, 0))
        zero = response.terms(off_e + b0e, aux_e)  # x = 0 config (no b_j dependence)
        return supp, zero

    def body(state):
        m, v, b0, _, it = state
        (_, g, w), (_, g0, w0) = gh_terms(m, v, b0)
        BGw, BGg, _ = _bg(b0)
        H00 = BGw + op.local_moment(0, w - w0)  # intercept curvature (all rows)
        H0b = op.local_moment(1, w)
        S2w = op.local_moment(2, w)
        Hbb = S2w + inv_pv
        gb0 = BGg + op.local_moment(0, g - g0)  # intercept score (all rows)
        gb = op.local_moment(1, g) - inv_pv * m
        det = H00 * Hbb - H0b**2
        db0 = jnp.clip((Hbb * gb0 - H0b * gb) / det, -4.0, 4.0)
        dm = jnp.clip((H00 * gb - H0b * gb0) / det, -4.0, 4.0)
        resid = jnp.maximum(jnp.max(jnp.abs(dm)), jnp.max(jnp.abs(db0)))
        return m + dm, 1.0 / (inv_pv + S2w), b0 + db0, resid, it + 1

    m, v, b0, _, _ = jax.lax.while_loop(
        lambda s: (s[4] < n_iter) & (s[3] > tol),
        body,
        (jnp.zeros(op.p), jnp.full(op.p, prior_variance), jnp.full(op.p, c0), jnp.inf, 0),
    )
    ok = jnp.isfinite(m) & jnp.isfinite(v) & (v > 0) & jnp.isfinite(b0)
    m = jnp.where(ok, m, 0.0)
    v = jnp.where(ok, v, prior_variance)
    b0 = jnp.where(ok, b0, c0)

    (ll, _, w), (ll0s, _, _) = gh_terms(m, v, b0)
    _, _, BGll = _bg(b0)
    ll_alt = BGll + op.local_moment(0, ll - ll0s)  # all-rows E_q[ll] at (m, v, b0)
    kl = 0.5 * (jnp.log(prior_variance / v) + (v + m**2) / prior_variance - 1.0)
    prec = inv_pv + op.local_moment(2, w)
    return m, v, ll_alt - ll_null - kl, kl, b0, prec


@partial(jax.jit, static_argnames=("response", "n_iter", "background", "degree"))
def glm_vi_profile_ser(
    op,
    aux,
    offset,
    prior_variance,
    response: ResponseModel = Smoothed(Bernoulli(), GH()),
    n_iter: int = 60,
    tol: float = 1e-8,
    background: str = "exact",
    degree: int = 40,
):
    """Gaussian-restricted variational SER with a PROFILED per-feature intercept:
    q(b | gamma=j) = N(m_j, v_j) and b0_j maximized out pointwise -- never modeled,
    the partial-likelihood move (the baseline is eliminated, not estimated), so the
    per-feature evidence is offset-shift invariant:

        F_j(m, v) = max_{b0} sum_i Ahat_i(offset_i + b0 + x_ij m ; x_ij^2 v + ov_i)
                    - KL(N(m, v) || N(0, pv)).

    Coordinate scheme: joint 2-D Newton on (b0, m) with the smoothed weights, split
    into the all-rows background + support-only correction exactly as in
    glm_profile_map -- the background works UNCHANGED because off-support entries
    have x = 0, hence entry variance = ov. v by Price + the envelope theorem
    (dF/db0 = 0 at the profiled point): 1/v = 1/pv + sum x^2 w, damped in log v when it
    reverses as in glm_vi_ser. No GH tail anywhere.

    The implied parameterization -- profiled mean, CONDITIONAL variance -- matches
    `ser_ops.localjj_centered_ser` ("profiled mean, conditional variance"), and with
    JJEnvelope this kernel IS the profiled classic localjj (certified ELBO). Same
    conditional-vs-profile caveat as the Cox reduction: v is slightly overconfident
    where the intercept and the column are correlated (H0b != 0, i.e. uncentered
    columns); pre-centering makes it exact.

    aux = (y, ov) or plain y (ov = 0); response must be Smoothed with a pointwise
    scheme (GH/Taylor/LogNormal/JJEnvelope). Returns (m, v, elbo_rel, coefficient_kl, b0,
    precision), the glm_profile_ser contract."""
    if not isinstance(response, Smoothed) or response.smoother.takes_row_param:
        raise TypeError(
            "glm_vi_profile_ser needs Smoothed(base, scheme) with a POINTWISE scheme "
            "(GH/Taylor/LogNormal/JJEnvelope): the scheme is the Gaussian expectation operator "
            f"and receives the per-entry variance x^2 v + ov; got {response!r}."
        )
    y, ov = aux if isinstance(aux, tuple) else (aux, 0.0)
    y = _tmap(jnp.asarray, y)
    offset = jnp.asarray(offset)
    ov = jnp.broadcast_to(jnp.asarray(ov), offset.shape)  # uniform per-row leaves
    aux_row = (y, ov)
    x = op.entry_x
    y_e = _tmap(op.broadcast_rows, y)
    off_e = op.broadcast_rows(offset)
    ov_e = op.broadcast_rows(ov)
    inv_pv = 1.0 / prior_variance

    def _bg(b0):
        return _background(response, offset, aux_row, b0, background, degree)

    c0, ll_null = _profile_null(response, offset, aux_row)

    def terms_pair(m, v, b0):
        b0e = op.broadcast_cols(b0)
        ve = x**2 * op.broadcast_cols(v) + ov_e
        t = response.terms(off_e + b0e + x * op.broadcast_cols(m), (y_e, ve))
        t0 = response.terms(off_e + b0e, (y_e, ov_e))  # x = 0 config: variance ov
        return t, t0

    def body(state):
        m, v, b0, lam, sgn, _, it = state
        (_, g, w), (_, g0, w0) = terms_pair(m, v, b0)
        BGw, BGg, _ = _bg(b0)
        H00 = BGw + op.local_moment(0, w - w0)
        H0b = op.local_moment(1, w)
        Hbb = op.local_moment(2, w) + inv_pv
        gb0 = BGg + op.local_moment(0, g - g0)
        gb = op.local_moment(1, g) - inv_pv * m
        det = H00 * Hbb - H0b**2
        db0 = jnp.clip((Hbb * gb0 - H0b * gb) / det, -4.0, 4.0)
        dm = jnp.clip((H00 * gb - H0b * gb0) / det, -4.0, 4.0)
        # v by Price: off-support entries have x = 0, so the support sum is all of sum x^2 w
        v, lam, sgn, dl = _damped_variance_step(v, Hbb, lam, sgn, tol)
        resid = jnp.maximum(_vi_resid(dm, dl), jnp.max(jnp.abs(db0)))
        return m + dm, v, b0 + db0, lam, sgn, resid, it + 1

    m, v, b0, _, _, _, _ = jax.lax.while_loop(
        lambda s: (s[6] < n_iter) & (s[5] > tol),
        body,
        (
            jnp.zeros(op.p),
            jnp.full(op.p, prior_variance),
            jnp.full(op.p, c0),
            jnp.ones(op.p),
            jnp.zeros(op.p),
            jnp.inf,
            0,
        ),
    )
    ok = jnp.isfinite(m) & jnp.isfinite(v) & (v > 0) & jnp.isfinite(b0)
    m = jnp.where(ok, m, 0.0)
    v = jnp.where(ok, v, prior_variance)
    b0 = jnp.where(ok, b0, c0)

    (ll, _, w), (ll0s, _, _) = terms_pair(m, v, b0)
    _, _, BGll = _bg(b0)
    ll_alt = BGll + op.local_moment(0, ll - ll0s)  # all-rows E_q[ll] at (m, v, b0)
    kl = 0.5 * (jnp.log(prior_variance / v) + (v + m**2) / prior_variance - 1.0)
    prec = inv_pv + op.local_moment(2, w)
    return m, v, ll_alt - ll_null - kl, kl, b0, prec


def _glm_ser_impl(
    op: DesignOperator,
    aux,
    offset,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    order: int = 15,
    n_iter: int = 50,
    tol: float = 1e-8,
):
    """Shared body of `glm_ser` / `glm_ser_nodes`. Returns the 6-tuple `(mu, var,
    feature_log_bf, coefficient_kl, b_nodes, log_node_weight)` -- the per-feature Laplace
    summaries plus the adaptive-GH nodes and their log-unnormalized weights (each
    (order, p)). `aux` is per-observation auxiliary data (y for Bernoulli/Poisson, llr for
    the two-group marginal, `(y, offset_var)` for a `Smoothed` family)."""
    aux = _tmap(jnp.asarray, aux)
    offset = jnp.asarray(offset)
    aux_e = _tmap(op.broadcast_rows, aux)
    off_e = op.broadcast_rows(offset)
    inv_pv = 1.0 / prior_variance

    def terms(eta):
        return response.terms(eta, aux_e)

    def body(state):
        b, _, it = state
        eta = off_e + op.column_linpred(b)
        _, grad_i, w_i = terms(eta)
        grad = op.local_moment(1, grad_i) - inv_pv * b
        curv = op.local_moment(2, w_i) + inv_pv  # Fisher curvature
        # Damp the step: Fisher scoring is NOT globally monotone. On a quasi-separated
        # column the fitted probabilities saturate, so w_i -> 0, curv -> inv_pv, and the
        # raw step blows up and overshoots to the wrong sign (the loop then oscillates and
        # exits at n_iter on finite garbage -> a spurious logBF ~ -1e5). The +/-4 log-odds
        # clip caps the overshoot without touching the near-mode regime (where the raw step
        # is small, so quadratic convergence is preserved) -- same trust region the
        # intercept Newton and glm_profile_ser already use.
        step = jnp.clip(grad / curv, -4.0, 4.0)
        return b + step, jnp.max(jnp.abs(step)), it + 1

    b, _, _ = jax.lax.while_loop(
        lambda s: (s[2] < n_iter) & (s[1] > tol), body, (jnp.zeros(op.p), jnp.inf, 0)
    )
    b = jnp.where(jnp.isfinite(b), b, 0.0)

    eta = off_e + op.column_linpred(b)
    _, _, w = terms(eta)
    precision = op.local_moment(2, w) + inv_pv
    sigma = jnp.sqrt(1.0 / precision)

    nodes_np, log_w_np = _gh_rule(order)
    nodes = jnp.asarray(nodes_np)
    log_w = jnp.asarray(log_w_np)
    ll0 = terms(off_e)[0]  # b=0 baseline (per entry)

    def node_term(node, lw):
        bb = b + jnp.sqrt(2.0) * sigma * node
        eta = off_e + op.column_linpred(bb)
        ll = terms(eta)[0]
        dll = op.local_moment(0, ll - ll0)  # (p,) loglik diff vs b=0
        logint = (
            lw
            + node**2
            + dll
            + _normal_logpdf(bb, prior_variance)
            + jnp.log(jnp.sqrt(2.0) * sigma)
        )
        return logint, bb, dll

    logint, b_nodes, dll_nodes = jax.vmap(node_term)(nodes, log_w)  # (order, p) x3
    mu, var, log_bf, coefficient_kl = _posterior_moments(logint, b_nodes, dll_nodes)
    var = _laplace_var_at_order_one(var, precision, order)
    return mu, var, log_bf, coefficient_kl, b_nodes, logint


@partial(jax.jit, static_argnames=("order", "n_iter", "response"))
def glm_ser(
    op: DesignOperator,
    aux,
    offset,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    order: int = 15,
    n_iter: int = 50,
    tol: float = 1e-8,
):
    """Per-column SER for an arbitrary response: `(mu, var, feature_log_bf,
    coefficient_kl)`, the log-BF relative to the b=0 fit at `offset` (what alpha uses).
    `aux` is per-observation auxiliary data (y for Bernoulli/Poisson, llr for the
    two-group marginal, `(y, offset_var)` for a `Smoothed` family). For a `quadratic`
    response prefer `glm_linear_ser`. See `glm_ser_nodes` for the raw quadrature nodes."""
    return _glm_ser_impl(op, aux, offset, prior_variance, response, order, n_iter, tol)[:4]


@partial(jax.jit, static_argnames=("order", "n_iter", "response"))
def glm_ser_nodes(
    op: DesignOperator,
    aux,
    offset,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    order: int = 15,
    n_iter: int = 50,
    tol: float = 1e-8,
):
    """`glm_ser` plus the raw quadrature representation of the per-feature posterior:
    `(mu, var, feature_log_bf, coefficient_kl, b_nodes, log_node_weight)`, the last two
    each (order, p). `softmax(log_node_weight)` over all (node, feature) is the SER's
    joint posterior over (node, feature) -- the `(b_nodes, logW)` contract the
    self-normalized offset fold (`Compress.build_aux_selfnorm_sequential`) consumes."""
    return _glm_ser_impl(op, aux, offset, prior_variance, response, order, n_iter, tol)


def _glm_center_ser_impl(
    op: DesignOperator,
    aux,
    offset,
    center,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    order: int = 15,
    n_iter: int = 50,
    tol: float = 1e-8,
    background: str = "chebyshev",
    degree: int = 40,
):
    """Shared body of `glm_center_ser` / `glm_center_ser_nodes`. Returns the 6-tuple
    `(mu, var, feature_log_bf, coefficient_kl, b_nodes, log_node_weight)` -- the
    centered per-feature Laplace summaries plus the adaptive-GH nodes over b and their
    log-unnormalized weights (each (order, p)). The b-posterior the nodes represent is
    the centered single-effect one (`eta = offset + (x_ij - c_j) b`); the sparse-centered
    self-normalized offset fold consumes it. See `glm_center_ser` for the method."""
    aux = _tmap(jnp.asarray, aux)
    offset = jnp.asarray(offset)
    c = jnp.asarray(center)
    aux_e = _tmap(op.broadcast_rows, aux)
    off_e = op.broadcast_rows(offset)
    x_e = op.entry_x
    c_e = op.broadcast_cols(c)
    xc_e = x_e - c_e  # (x_ij - c_j) at support entries
    inv_pv = 1.0 / prior_variance

    # Off-support fill-in per column j at shift s_j = -c_j b: rows with x_ij = 0 sit at
    # offset + s_j. A family with closed-form shifted sums (`ResponseModel.shift_sums`,
    # the log link) gives them directly, exact and O(p) per call. Otherwise: the all-rows
    # `_background` sum minus the support rows re-evaluated at the shift (O(nnz)).
    shift_sums = getattr(response, "shift_sums", None)
    off_sums = shift_sums(offset, aux, op) if shift_sums is not None else None

    def _bg(s):
        return _background(response, offset, aux, s, background, degree)

    def _off_support(b, which):
        """Off-support (weight, grad, loglik) sums per column at b, (..., p); `which`
        selects the entries needed (the generic path skips evaluating the rest)."""
        if off_sums is not None:
            return off_sums(-c * b)
        b_e = op.broadcast_cols(b)
        terms_bg = response.terms(off_e - c_e * b_e, aux_e)  # support rows at the shift
        bg = _bg(-c * b)
        out = [None, None, None]
        for k in which:
            # _background returns (w, g, ll); terms returns (ll, g, w)
            out[k] = bg[k] - op.local_moment(0, terms_bg[2 - k])
        return tuple(out)

    def _grad_curv(b):
        # exact all-rows score/curvature of the centered single-effect fit: support
        # entries carry (x_ij - c_j); the off-support fill-in is (-c_j)^k [off sums].
        b_e = op.broadcast_cols(b)
        eta_e = off_e + xc_e * b_e  # support predictor
        _, g_e, w_e = response.terms(eta_e, aux_e)
        OFFw, OFFg, _ = _off_support(b, (0, 1))
        grad = op.local_moment(0, xc_e * g_e) - c * OFFg - inv_pv * b
        curv = op.local_moment(0, xc_e**2 * w_e) + c**2 * OFFw + inv_pv
        return grad, curv

    def body(state):
        b, _, it = state
        grad, curv = _grad_curv(b)
        # Damp: undamped Fisher scoring overshoots to the wrong sign on a
        # quasi-separated column (w -> 0); clip to +/-4 log-odds as in glm_ser.
        step = jnp.clip(grad / curv, -4.0, 4.0)
        return b + step, jnp.max(jnp.abs(step)), it + 1

    b, _, _ = jax.lax.while_loop(
        lambda s: (s[2] < n_iter) & (s[1] > tol), body, (jnp.zeros(op.p), jnp.inf, 0)
    )
    b = jnp.where(jnp.isfinite(b), b, 0.0)

    _, curv = _grad_curv(b)
    sigma = jnp.sqrt(1.0 / curv)

    ll_null = jnp.sum(response.terms(offset, aux)[0])  # all-rows b=0 loglik (scalar)

    nodes_np, log_w_np = _gh_rule(order)
    nodes, log_w = jnp.asarray(nodes_np), jnp.asarray(log_w_np)
    b_nodes = b[None, :] + jnp.sqrt(2.0) * sigma[None, :] * nodes[:, None]  # (order, p)
    if off_sums is not None:
        OFFll = off_sums(-c[None, :] * b_nodes)[2]  # (order, p) off-support loglik
    else:
        OFFll = _bg(-c[None, :] * b_nodes)[2]  # all-rows; support rows removed per node

    def node_term(node, lw, bb, offll):
        b_e = op.broadcast_cols(bb)
        ll_e = response.terms(off_e + xc_e * b_e, aux_e)[0]
        if off_sums is None:
            offll = offll - op.local_moment(0, response.terms(off_e - c_e * b_e, aux_e)[0])
        ll_all = op.local_moment(0, ll_e) + offll
        dll = ll_all - ll_null  # node loglik relative to the b=0 fit at offset
        logint = (
            lw
            + node**2
            + dll
            + _normal_logpdf(bb, prior_variance)
            + jnp.log(jnp.sqrt(2.0) * sigma)
        )
        return logint, dll

    logint, dll_nodes = jax.vmap(node_term)(nodes, log_w, b_nodes, OFFll)
    mu, var, log_bf, coefficient_kl = _posterior_moments(logint, b_nodes, dll_nodes)
    var = _laplace_var_at_order_one(var, curv, order)
    return mu, var, log_bf, coefficient_kl, b_nodes, logint


@partial(
    jax.jit,
    static_argnames=("response", "order", "n_iter", "background", "degree"),
)
def glm_center_ser(
    op: DesignOperator,
    aux,
    offset,
    center,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    order: int = 15,
    n_iter: int = 50,
    tol: float = 1e-8,
    background: str = "chebyshev",
    degree: int = 40,
):
    """Per-column SER with the EXACT per-feature Laplace of `glm_ser`, but on a design
    centered by a FIXED offset `center` (c_j): the single-effect model is
    eta_i = offset_i + (x_ij - c_j) b_j with c_j GIVEN (unweighted mean, null-weighted,
    or the leave-one-out null-weighted center when updating effect l -- computed by the
    caller, NOT profiled here). Distinct from `glm_profile_ser`, which SOLVES a
    per-feature intercept; here c_j is a fixed reparameterization.

    On a sparse `op` centering fills the zeros (every off-support x_ij = 0 becomes
    -c_j, whose weight depends on b_j), so a naive fit is dense O(n*p). Instead each
    all-rows reduction splits into a support term (O(nnz), the real entries) plus the
    off-support fill-in, whose sum over rows is the 1-D background B(s_j) = sum_i
    f(offset_i + s_j) at the per-feature scalar shift s_j = -c_j b_j -- the SAME
    `_background` primitive the profiled kernel uses, amortized by the Chebyshev
    surrogate (O(n*D + D*p)). On a dense (full-grid) op the off-support set is empty
    and the correction cancels, so this reduces to `glm_ser` on the centered design.

    Returns (mu, var, feature_log_bf, coefficient_kl), the log-BF relative to the b=0
    fit at `offset` (a feature-independent baseline that cancels in alpha). See
    `glm_center_ser_nodes` for the raw quadrature nodes the self-normalized offset
    fold consumes."""
    return _glm_center_ser_impl(
        op, aux, offset, center, prior_variance, response, order, n_iter, tol,
        background, degree,
    )[:4]


@partial(
    jax.jit,
    static_argnames=("response", "order", "n_iter", "background", "degree"),
)
def glm_center_ser_nodes(
    op: DesignOperator,
    aux,
    offset,
    center,
    prior_variance,
    response: ResponseModel = Bernoulli(),
    order: int = 15,
    n_iter: int = 50,
    tol: float = 1e-8,
    background: str = "chebyshev",
    degree: int = 40,
):
    """`glm_center_ser` plus the raw quadrature representation of the centered
    per-feature posterior: `(mu, var, feature_log_bf, coefficient_kl, b_nodes,
    log_node_weight)`, the last two each (order, p). `softmax(log_node_weight)` over all
    (node, feature) is the SER's joint posterior over (node, feature) -- the `(b_nodes,
    logW)` contract the sparse-CENTERED self-normalized offset fold
    (`Compress.build_aux_selfnorm_sequential_sparse_centered`) consumes."""
    return _glm_center_ser_impl(
        op, aux, offset, center, prior_variance, response, order, n_iter, tol,
        background, degree,
    )
