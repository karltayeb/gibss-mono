from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Generic, TypeVar

import numpy as np
import jax.numpy as jnp


Step = Callable[[Any, Any], Any]
IndexStep = Callable[[Any, int, Any], Any]
# Convergence is the one hook that needs the PREVIOUS sweep's state, so it has its own
# signature `(data, prev_state, state) -> state`. The engine holds `prev_state` as a loop
# local and passes it in -- it is NEVER stored on the returned state (convergence is a
# property of the iteration, not the model). Return `state` with `converged` set (and any
# per-family diagnostic, e.g. an appended skl_history) when the stopping rule is met.
ConvergenceCheck = Callable[[Any, Any, Any], Any]


def _resolve_active_effects(L: int, active_effects: Any) -> list[int] | range:
    if active_effects is None:
        return range(L)
    if isinstance(active_effects, (list, tuple, range)):
        return active_effects
    raise TypeError("active_effects must be an iterable or None")


def _apply_steps(steps: tuple[Step, ...], data: Any, state: Any) -> Any:
    for step in steps:
        state = step(data, state)
    return state


def _apply_index_steps(
    steps: tuple[IndexStep, ...], data: Any, l: int, state: Any
) -> Any:
    for step in steps:
        state = step(data, l, state)
    return state


def fit_ibss(
    data: Any,
    init_state: Any,
    schedule: "Schedule",
    active_effects: Any | None = None,
    max_iter: int = 50,
    recorder: Any | None = None,
) -> Any:
    """
    apply schedule to init_state unit maximum iterations or convergence
    if init_state.converged == True, only after_fit is applied.

    `recorder` is an optional observer (see `gibss.history.History`) notified at each
    schedule hook via `recorder.observe(phase, effect_index, data, state)`. It is a pure
    side sink -- the fit is byte-for-byte identical with or without it -- so fitting
    history stays OUT of the returned model state. None (the default) records nothing.
    """
    state = init_state

    # Initialize update_order if not provided
    if not state.update_order:
        L = len(state.single_effects)
        if active_effects is not None:
            order = tuple(_resolve_active_effects(L, active_effects))
        else:
            order = tuple(range(L))
        state = replace(state, update_order=order)

    state = _apply_steps(schedule.before_fit, data, state)
    if recorder is not None:
        recorder.observe("init", None, data, state)

    for _ in range(max_iter):
        if getattr(state, "converged", False):
            break
        state = _execute_sweep(data, state, schedule, recorder)

    state = _apply_steps(schedule.after_fit, data, state)
    if recorder is not None:
        recorder.observe("final", None, data, state)
    return state


def fit_ibss_greedy(
    data: Any,
    init_state: Any,
    schedule: "Schedule",
    *,
    tol_L: float = 1.0,
    stride: int = 1,
    max_L: int | None = None,
    max_iter: int = 50,
    recorder: Any | None = None,
) -> Any:
    """Greedy forward-selection of L: grow the active effect set until it stops helping.

    Each round activates `stride` more effects and refits (warm-started from the
    previous fit -- an inactive effect contributes a zero message, so this is nearly
    free). It stops at the first round where *any active effect is null*, then KEEPS
    the non-null effects and drops the rest. A null effect is one that never found
    signal, OR an existing effect whose prior variance was estimated to ~0 -- both show
    up as `ser_log_bf < tol_L` (defined for every family, so this is family-agnostic
    and needs no ELBO). SuSiE coordinate ascent lets a batch of freshly activated
    effects each grab their own residual and the surplus go null, so the survivors are
    already the right fit -- which is why dropping the nulls is exact at any `stride`,
    in ~n_effects/stride fits.

    Returns a state carrying only the kept (non-null) effects, with `total_message`
    rebuilt from them -- so it never carries a null effect and its pip/alpha are not
    diluted. The dropped effects may be interspersed (a middle effect can zero out),
    so this is a filter, not a prefix truncation. `init_state` must be pre-allocated
    with at least `max_L` empty effects; the front doors do this.
    """
    n_alloc = len(init_state.single_effects)
    cap = n_alloc if max_L is None else min(int(max_L), n_alloc)
    stride = max(1, int(stride))

    state = init_state
    k = 0
    keep: list[int] = []
    while True:
        k = min(k + stride, cap)
        # fresh update_order for the grown active set + clear `converged` so the
        # warm-started fit actually runs (fit_ibss only seeds update_order when empty).
        state = replace(state, update_order=(), converged=False)
        state = fit_ibss(
            data, state, schedule, active_effects=range(k), max_iter=max_iter,
            recorder=recorder,
        )
        keep = [
            j for j in range(k) if float(state.single_effects[j].ser_log_bf) >= tol_L
        ]
        if len(keep) < k or k == cap:  # a null appeared, or we filled the cap
            break
    if not keep:  # nothing cleared tol_L -> return the single strongest effect (floor)
        keep = [max(range(k), key=lambda j: float(state.single_effects[j].ser_log_bf))]

    # rebuild the message from the kept effects only (dropped nulls were fit, so their
    # contribution is still in state.total_message; init_state.total_message is zero).
    tm = init_state.total_message
    for j in keep:
        tm = tm.add(state.single_effects[j].message(data))
    return replace(
        state,
        single_effects=[state.single_effects[j] for j in keep],
        total_message=tm,
        update_order=tuple(range(len(keep))),
    )


def _execute_sweep(data, state, schedule, recorder=None):
    # `prev_state` is the full state entering the sweep, held as a loop local ONLY for the
    # convergence lookback -- it is never written back onto the returned state (that used to
    # be `previous_state`, a heavy full-state copy living on the model). The convergence
    # check reads whatever it needs from it (alpha/mu/var, family_state.intercept, ...).
    prev_state = state
    state = _apply_steps(schedule.before_sweep, data, state)

    for l in state.update_order:
        state = _apply_steps(schedule.before_effect_update, data, state)
        state = _apply_index_steps(schedule.effect_update, data, l, state)
        state = _apply_steps(schedule.after_effect_update, data, state)
        if recorder is not None:
            recorder.observe("effect", l, data, state)

    state = _apply_steps(schedule.after_sweep, data, state)
    state = replace(state, n_iter=state.n_iter + 1)
    if schedule.check_convergence is not None:
        state = schedule.check_convergence(data, prev_state, state)
    if recorder is not None:
        recorder.observe("sweep", None, data, state)
    return state


def identity_step(data, state):
    del data
    return state


def identity_index_step(data, l, state):
    del data, l
    return state


def subtract_message_index_step(data, l, state):
    effect = state.single_effects[l]
    msg = getattr(effect, "cached_message", None)
    if msg is None:
        msg = effect.message(data)
    return replace(state, total_message=state.total_message.subtract(msg))


def add_message_index_step(data, l, state):
    effect = state.single_effects[l]
    msg = effect.message(data)
    if "cached_message" in getattr(effect, "__dataclass_fields__", ()):
        state = replace_effect_in_gibss_state(state, l, replace(effect, cached_message=msg))
    return replace(state, total_message=state.total_message.add(msg))


def freeze_shrunk_effects_step(data, state, *, min_prior_variance, warmup=1, min_active=1):
    """after_sweep hook: stop updating effects whose estimated prior variance has fallen below
    `min_prior_variance` by dropping them from `update_order`. In a large-L fit this keeps
    sweeps from re-fitting effects that have already gone null (ARD shrank their prior variance
    to ~0): such an effect has mu ~ 0, so its frozen ~0 message leaves every other effect's
    offset unchanged. Waits `warmup` completed sweeps so the prior variances settle before any
    freezing, and keeps at least `min_active` effects so a fit never collapses to nothing.

    Installed on the schedule only when the caller asks to freeze; the frozen effects stay in
    the state at their last (null) posterior. Note for CAVI: this skips a frozen effect's own
    update and its offset-table construction, but it does NOT remove it from the OTHER effects'
    offset folds (those still fold every effect) -- that is a separate optimization."""
    del data
    if state.n_iter < warmup:
        return state
    order = state.update_order
    keep = tuple(
        l for l in order
        if float(state.single_effects[l].prior_variance) >= min_prior_variance
    )
    if len(keep) < min_active:  # floor: keep the strongest by prior variance, never empty
        keep = tuple(
            sorted(order, key=lambda l: float(state.single_effects[l].prior_variance),
                   reverse=True)[:min_active]
        )
    if keep == order:
        return state
    return replace(state, update_order=keep)


@dataclass(frozen=True, slots=True)
class Schedule:
    before_fit: tuple[Step, ...] = (identity_step,)
    before_sweep: tuple[Step, ...] = (identity_step,)
    before_effect_update: tuple[Step, ...] = (identity_step,)
    effect_update: tuple[IndexStep, ...] = (identity_index_step,)
    after_effect_update: tuple[Step, ...] = (identity_step,)
    after_sweep: tuple[Step, ...] = (identity_step,)
    # convergence check: run once per sweep with (data, prev_state, state); None = never
    # converge (fit runs to max_iter). Unlike the tuple hooks it is a single callable with
    # the three-arg signature above -- the engine owns the prev_state lookback.
    check_convergence: ConvergenceCheck | None = None
    after_fit: tuple[Step, ...] = (identity_step,)

    def __repr__(self) -> str:
        return format_schedule(self)


def format_schedule(schedule: Schedule) -> str:
    """Pretty print the schedule steps."""
    def _step_name(step: Any) -> str:
        name = getattr(step, "__name__", str(step))
        if "partial" in str(type(step)):
            name = f"partial({getattr(step.func, '__name__', str(step.func))})"
        return name

    lines = ["Schedule:"]
    for field_name in schedule.__dataclass_fields__:
        steps = getattr(schedule, field_name)
        lines.append(f"  {field_name}:")
        if not isinstance(steps, tuple):  # check_convergence: a single callable or None
            lines.append(f"    {_step_name(steps) if steps is not None else '(none)'}")
            continue
        if not steps:
            lines.append("    (empty)")
        for i, step in enumerate(steps):
            lines.append(f"    [{i}] {_step_name(step)}")
    return "\n".join(lines)


def add_step(schedule: Schedule, **kwargs: tuple[Any, int] | Any) -> Schedule:
    """
    Insert a step into a schedule field.
    Usage: add_step(sched, before_sweep=(my_step, 0)) to insert at index 0
    or: add_step(sched, after_sweep=my_step) to append to the end.
    """
    new_kwargs = {}
    for field_name, value in kwargs.items():
        if not hasattr(schedule, field_name):
            raise ValueError(f"Invalid schedule field: {field_name}")

        current_steps = list(getattr(schedule, field_name))
        if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], int):
            step, index = value
            current_steps.insert(index, step)
        else:
            current_steps.append(value)
        new_kwargs[field_name] = tuple(current_steps)

    return replace(schedule, **new_kwargs)


def delete_step(schedule: Schedule, **kwargs: int) -> Schedule:
    """
    Delete a step from a schedule field by index.
    Usage: delete_step(sched, before_sweep=0)
    """
    new_kwargs = {}
    for field_name, index in kwargs.items():
        if not hasattr(schedule, field_name):
            raise ValueError(f"Invalid schedule field: {field_name}")

        current_steps = list(getattr(schedule, field_name))
        current_steps.pop(index)
        new_kwargs[field_name] = tuple(current_steps)

    return replace(schedule, **new_kwargs)


@dataclass(frozen=True, slots=True)
class Message:
    mean: np.ndarray
    var: np.ndarray

    def add(self, message: Message) -> Message:
        return Message(self.mean + message.mean, self.var + message.var)

    def subtract(self, message: Message) -> Message:
        return Message(
            self.mean - message.mean, np.maximum(self.var - message.var, 0.0)
        )


@dataclass(frozen=True, slots=True)
class MeanMessage:
    mean: np.ndarray

    @property
    def var(self) -> np.ndarray:
        return np.zeros_like(self.mean)

    def add(self, message: MeanMessage) -> MeanMessage:
        return MeanMessage(self.mean + message.mean)

    def subtract(self, message: MeanMessage) -> MeanMessage:
        return MeanMessage(self.mean - message.mean)


@dataclass(frozen=True, slots=True)
class BaseSERState:
    mu: np.ndarray
    var: np.ndarray
    alpha: np.ndarray
    pi: np.ndarray
    prior_variance: float
    # feature_log_marginal[j]: the per-feature log marginal likelihood of the
    # single-effect model with the effect on feature j (b_j integrated under the
    # prior), on the kernel's own scale. null_log_marginal: the SER's b=0 null log
    # marginal on the SAME scale (feature-independent -> one scalar per SER). Their
    # difference is the per-feature log Bayes factor (`feature_log_bf`); any
    # eta-free base-measure constant cancels, so the BF is comparable across
    # kernels. See `response_ser.build_ser_state` and notes on the evidence contract.
    feature_log_marginal: np.ndarray
    marginal_log_likelihood: float  # SER-level: logsumexp(feature_log_marginal) - log p
    null_log_marginal: float
    kl: float
    # Raw quadrature representation of the per-feature posterior, populated only by the
    # adaptive-GH `quad` kernel (None otherwise). `b_nodes[m, j]` is the m-th effect-value
    # node for feature j; `log_node_weight[m, j]` its log-unnormalized posterior weight
    # (the fitting quadrature's log-integrand, with the uniform feature prior folded in).
    # `softmax(log_node_weight)` over all (m, j) is the SER's joint posterior over
    # (node, feature); this is exactly the `(b_nodes, logW)` contract the self-normalized
    # offset fold consumes (`Compress.build_aux_selfnorm_sequential`). Shapes (order, p).
    b_nodes: Any = None
    log_node_weight: Any = None
    # Engine-owned cache of `message(data)` for this effect's current (alpha, mu, var): set
    # by `add_message_index_step`, consumed by `subtract_message_index_step`, so the design
    # contraction behind each effect's message is computed once per update, not twice
    # (once to remove it, once to put the refit back). Never part of the fit's semantics: a
    # kernel's new effect starts it at None, a `replace` that keeps (alpha, mu, var) keeps
    # it valid, and `effect_to_numpy` drops it (a host snapshot must not pin a design-sized
    # message, and a warm start re-derives it against its own data).
    cached_message: Any = None
    # Kernel-specific per-feature diagnostics (a dict of (p,) arrays), or None. The sampled
    # offset kernel stores `regression_rss` (the weighted residual of its quadratic fit in b:
    # zero exactly when the Gaussian approximation in b is exact) and `sample_var` (the
    # across-draw variance of E_q F_j over S: the Monte Carlo error on the feature's ELBO).
    diagnostics: Any = None

    def get_cs(self, coverage: float = 0.95) -> tuple[int, ...]:
        """Indices of the smallest set of features with sum(alpha) >= coverage."""
        idx = jnp.argsort(self.alpha)[::-1]
        cs_mask = jnp.cumsum(self.alpha[idx]) < coverage
        num_selected = jnp.sum(cs_mask) + 1
        return tuple(map(int, idx[:num_selected]))

    @property
    def pip(self) -> jnp.ndarray:
        return self.alpha

    @property
    def feature_log_bf(self) -> jnp.ndarray:
        """Per-feature log Bayes factor vs the SER's b=0 null:
        feature_log_marginal - null_log_marginal. Comparable across kernels by
        construction (both terms live on one scale, so the base measure cancels)."""
        return jnp.asarray(self.feature_log_marginal) - self.null_log_marginal

    @property
    def ser_log_bf(self) -> float:
        """SER-level log Bayes factor vs b=0: marginal_log_likelihood -
        null_log_marginal."""
        return self.marginal_log_likelihood - self.null_log_marginal

    def message(self, data: Any) -> Message:
        # operator-native: mean = X coef, var = (X^2) coef2 - mean^2. The design's
        # `op` handles layout AND pre-centering (CenteredOperator's matvec/matvec_sq
        # carry the rank-1 correction), so no X_sq / cbar plumbing here.
        op = data.op
        coef_mean = self.alpha * self.mu
        coef_second_moment = self.alpha * (self.mu**2 + self.var)
        mean = op.matvec(coef_mean)
        var = jnp.maximum(op.matvec_sq(coef_second_moment) - jnp.square(mean), 0.0)
        return Message(mean=mean, var=var)


T_FamilyState = TypeVar("T_FamilyState")
T_Message = TypeVar("T_Message")


@dataclass(frozen=True, slots=True)
class GIBSSState(Generic[T_FamilyState, T_Message]):
    single_effects: list[Any]
    total_message: T_Message
    family_state: T_FamilyState
    converged: bool = False
    update_order: tuple[int, ...] = ()
    n_iter: int = 0

    @property
    def alpha(self) -> jnp.ndarray:
        return jnp.stack([e.alpha for e in self.single_effects])

    @property
    def mu(self) -> jnp.ndarray:
        return jnp.stack([e.mu for e in self.single_effects])

    @property
    def pip(self) -> jnp.ndarray:
        return 1.0 - jnp.prod(1.0 - self.alpha, axis=0)

    @property
    def posterior_mean(self) -> jnp.ndarray:
        return jnp.sum(self.alpha * self.mu, axis=0)

    @property
    def ser_log_bf(self) -> jnp.ndarray:
        """Per-effect SER log Bayes factor vs b=0 (comparable across kernels)."""
        return jnp.array([e.ser_log_bf for e in self.single_effects])

    # historical alias (gseasusie and older callers read this name)
    @property
    def ser_log_bayes_factor(self) -> jnp.ndarray:
        return self.ser_log_bf

    @property
    def prior_variance(self) -> jnp.ndarray:
        """Per-effect prior variance (one entry per single effect)."""
        return jnp.array([e.prior_variance for e in self.single_effects])

    def get_credible_sets(self, coverage: float = 0.95) -> tuple[tuple[int, ...], ...]:
        """Returns indices of credible sets for all components."""
        return tuple(e.get_cs(coverage=coverage) for e in self.single_effects)


def _to_numpy_leaf(x):
    if x is None or isinstance(x, (str, bool)):
        return x
    if isinstance(x, dict):
        return {k: _to_numpy_leaf(v) for k, v in x.items()}
    a = np.asarray(x)
    return float(a) if a.ndim == 0 else a


def effect_to_numpy(effect: Any) -> Any:
    """Host-numpy copy of one single-effect dataclass (arrays -> np.asarray, 0-d -> float).
    The engine's `cached_message` is dropped, not copied: it is a design-sized transient
    that only the live sweep needs."""
    fields = {
        f: (None if f == "cached_message" else _to_numpy_leaf(getattr(effect, f)))
        for f in effect.__dataclass_fields__
    }
    return replace(effect, **fields)


def message_to_numpy(tm: Any) -> Any:
    """Host-numpy copy of a total_message, rebuilt by its own type."""
    return tm.__class__(*(_to_numpy_leaf(getattr(tm, f)) for f in tm.__dataclass_fields__))


def state_to_numpy(state: GIBSSState) -> GIBSSState:
    """Move a fitted state to host numpy: numpy-ify every effect field (arrays ->
    np.asarray, 0-d -> float) and rebuild the total message by its type. Generic over
    the effect/message dataclasses -- one implementation for every family."""
    effects = [effect_to_numpy(e) for e in state.single_effects]
    tm = message_to_numpy(state.total_message)
    return replace(state, single_effects=effects, total_message=tm)


def to_numpy_state_step(data, state):
    del data
    return state_to_numpy(state)


def replace_effect_in_gibss_state(state, l, new_effect):
    single_effects = list(state.single_effects)
    single_effects[l] = new_effect
    return replace(state, single_effects=single_effects)


def warm_start_effects(cold_state, initial_state, data, *, fixed_prior_variance=None):
    """Seed a freshly-initialized ``cold_state`` with the variational posterior q
    of a previously (partially) fit ``initial_state``, for a warm-started refit.

    Only q is carried across -- each seeded effect's ``mu``/``var``/``alpha`` (and
    its raw quadrature nodes, which the first sweep recomputes anyway). Everything
    that defines the model and the fit -- ``family_state``, kernel, intercept, L,
    the prepped ``data`` -- stays as ``cold_state`` built it from the call, so the
    caller's options always win over whatever ``initial_state`` was fit with.

    The effects are seeded strongest-first (by ``ser_log_bf``) into ``cold_state``'s
    L slots: if the call asks for fewer effects than ``initial_state`` has, the
    weakest are dropped; if more, the extra slots stay empty (cold). ``total_message``
    is rebuilt from the seeded effects against ``data`` (empty effects contribute a
    zero message, so summing the seeds is exact), and ``converged``/``n_iter`` are
    reset so the warm-started fit actually runs.

    ``fixed_prior_variance`` (set when ``estimate_prior_variance=False``) overrides
    every seeded effect's prior variance with the call's value -- a fixed prior is a
    binding model choice, not a starting point. When estimating (the default), the
    seeded prior variance is kept as the starting point and re-estimated in sweep 1.
    """
    seeds = list(initial_state.single_effects)
    if not seeds:
        return cold_state

    cold_effects = list(cold_state.single_effects)
    L_alloc = len(cold_effects)
    p = len(np.asarray(cold_effects[0].alpha))
    for e in seeds:
        q = len(np.asarray(e.alpha))
        if q != p:
            raise ValueError(
                f"initial_state has {q} features per effect but the design has {p}; "
                "warm start needs the same feature set (same X columns)."
            )

    # strongest effects first, capped at the number of slots the call allocated
    order = sorted(
        range(len(seeds)), key=lambda j: float(seeds[j].ser_log_bf), reverse=True
    )[:L_alloc]
    seeded = []
    for j in order:
        e = effect_to_numpy(seeds[j])
        if fixed_prior_variance is not None:
            e = replace(e, prior_variance=float(fixed_prior_variance))
        seeded.append(e)

    new_effects = seeded + cold_effects[len(seeded):]
    tm = cold_state.total_message  # zero at cold init; the right Message subtype
    for e in seeded:
        tm = tm.add(e.message(data))
    return replace(
        cold_state,
        single_effects=new_effects,
        total_message=tm,
        converged=False,
        n_iter=0,
    )


def apply_warm_start(state, initial_state, data, *, greedy, fixed_prior_variance=None):
    """A front door's `initial_state=` option: `warm_start_effects` when a prior fit is
    given (refused under greedy L='auto', whose search decides L itself), else
    `state` unchanged."""
    if initial_state is None:
        return state
    if greedy:
        raise ValueError(
            "initial_state (warm start) is not supported with L='auto' (greedy "
            "forward-selection decides L itself, so a seeded q would fight the search). "
            "Pass an explicit integer L to warm start."
        )
    return warm_start_effects(state, initial_state, data,
                              fixed_prior_variance=fixed_prior_variance)


def gaussian_skl(mu1, v1, mu2, v2):
    """Symmetrized KL between N(mu1, v1) and N(mu2, v2)."""
    eps = 1e-15
    v1 = jnp.maximum(v1, eps)
    v2 = jnp.maximum(v2, eps)
    return 0.5 * (v1 / v2 + v2 / v1 + (mu1 - mu2) ** 2 * (1 / v1 + 1 / v2) - 2.0)


def categorical_skl(p1, p2):
    """Symmetrized KL between two categorical distributions."""
    eps = 1e-15
    p1 = jnp.clip(p1, eps, 1.0)
    p2 = jnp.clip(p2, eps, 1.0)
    return jnp.sum(p1 * jnp.log(p1 / p2) + p2 * jnp.log(p2 / p1))


def compute_total_skl(state: GIBSSState, old_state: GIBSSState) -> float:
    """Aggregates discrete and continuous SKL across all components."""
    total_skl = 0.0
    for e1, e2 in zip(state.single_effects, old_state.single_effects):
        # 1. Discrete Part (PIPs)
        total_skl += categorical_skl(e1.alpha, e2.alpha)
        # 2. Continuous Part (Means/Vars weighted by average PIP)
        w = (e1.alpha + e2.alpha) / 2.0
        total_skl += jnp.sum(w * gaussian_skl(e1.mu, e1.var, e2.mu, e2.var))
    return float(total_skl)


def compute_alpha_skl(state: GIBSSState, old_state: GIBSSState) -> float:
    """Aggregates discrete (categorical) SKL across all components."""
    total_skl = 0.0
    for e1, e2 in zip(state.single_effects, old_state.single_effects):
        total_skl += categorical_skl(e1.alpha, e2.alpha)
    return float(total_skl)


def random_intercept_skl(state: GIBSSState, old_state: GIBSSState) -> float:
    """Mean per-row symmetric-KL of the random-intercept Gaussian factor q(b0i)=N(m_i, v_i)
    between two sweeps, so convergence accounts for the random intercept alongside the
    effects. 0 when the random intercept is off (getattr-guarded: non-GLM family states and
    disabled states contribute nothing). Its prior variance sigma^2 is weakly identified for
    an observation-level random effect, so this factor typically converges slower than the
    PIPs -- fix sigma^2 (estimate_random_intercept_variance=False) when its exact value
    matters."""
    fs, ofs = state.family_state, old_state.family_state
    if not getattr(fs, "random_intercept", False):
        return 0.0
    m, om = getattr(fs, "random_intercept_mean", None), getattr(ofs, "random_intercept_mean", None)
    if m is None or om is None:
        return 0.0
    v, ov = jnp.asarray(fs.random_intercept_var), jnp.asarray(ofs.random_intercept_var)
    return float(jnp.mean(gaussian_skl(jnp.asarray(m), v, jnp.asarray(om), ov)))


def covariate_blocks_skl(state: GIBSSState, old_state: GIBSSState) -> float:
    """Mean per-row symmetric-KL of each covariate block's contribution to eta,
    N(z_i' m_b, z_i' V_b z_i), between two sweeps (0 without blocks)."""
    new = getattr(state.family_state, "covariate_blocks", ())
    old = getattr(old_state.family_state, "covariate_blocks", ())
    total = 0.0
    for b, ob in zip(new, old):
        if b.cov is None or ob.cov is None:
            continue
        total += float(jnp.mean(gaussian_skl(
            jnp.asarray(b.eta), jnp.asarray(b.row_var),
            jnp.asarray(ob.eta), jnp.asarray(ob.row_var),
        )))
    return total


def check_skl_convergence_step(
    data: Any, prev_state: GIBSSState, state: GIBSSState
) -> GIBSSState:
    """check_convergence: full distributional SKL between the sweep's start and end."""
    del data
    skl = (
        compute_total_skl(state, prev_state) + random_intercept_skl(state, prev_state)
        + covariate_blocks_skl(state, prev_state)
    )

    if hasattr(state.family_state, "skl_history"):
        new_fs = replace(
            state.family_state, skl_history=state.family_state.skl_history + [skl]
        )
        state = replace(state, family_state=new_fs)

    tol = getattr(state.family_state, "skl_tolerance", 1e-4)
    if skl < tol:
        return replace(state, converged=True)
    return state


def check_alpha_skl_convergence_step(
    data: Any, prev_state: GIBSSState, state: GIBSSState
) -> GIBSSState:
    """check_convergence: categorical SKL on alpha between the sweep's start and end (plus the
    random-intercept factor's SKL when it is enabled)."""
    del data
    skl = (
        compute_alpha_skl(state, prev_state) + random_intercept_skl(state, prev_state)
        + covariate_blocks_skl(state, prev_state)
    )

    if hasattr(state.family_state, "skl_history"):
        new_fs = replace(
            state.family_state, skl_history=state.family_state.skl_history + [skl]
        )
        state = replace(state, family_state=new_fs)

    tol = getattr(state.family_state, "skl_tolerance", 1e-4)
    if skl < tol:
        return replace(state, converged=True)
    return state
