"""Generic GLM-SER engine family: one kernel, any ResponseModel.

`response_ser.glm_ser` fits a per-column SER for an arbitrary per-observation
likelihood; this module wraps it as a `gibss` engine family so a full SuSiE runs on
*any* `ResponseModel`. Logistic SuSiE is `GLM(Bernoulli())`, Poisson SuSiE is
`GLM(Poisson())`, Binomial(n_i, p_i) SuSiE is `GLM(Binomial())` with the trial counts on
`data.n_trials`, negative binomial SuSiE is `GLM(NegativeBinomial())` with the plug-in
dispersion on `data.dispersion` -- the same code path, only the response differs.

The two-group enrichment model has its own module (`twogroup`) because it needs an
outer f0/f1 M-step and the special after-effects intercept ordering (its intercept is
degenerate at b=0). For the log-concave families here the intercept is well behaved,
so it is estimated the usual way, before the effects.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field, replace
from functools import partial

import jax
import jax.numpy as jnp

from ._numerics import _gh_rule
from .cf_offset import CharFnOffset, CharFnSelfNorm
from .cf_spectral import (
    CharFnSpectral,
    DenseDesign,
    SparseDesign,
    _fourier_design,
    glm_spectral_ser,
    glm_spectral_ser_grid,
    glm_spectral_ser_profiled,
    ones_design,
    prior_variance_grid,
    row_terms,
    row_terms_error,
    ser_profile_value,
    spectral_null_loglik,
)
from .covariate_blocks import block_kl, block_prior_em, profile_block_variance
from .engine import (
    GIBSSState,
    MeanMessage,
    Message,
    Schedule,
    add_message_index_step,
    check_skl_convergence_step,
    replace_effect_in_gibss_state,
    subtract_message_index_step,
    to_numpy_state_step,
)
from .linear import (  # noqa: F401 (prep_data re-export)
    is_bcoo,
    prep_data,
    update_prior_variance_index_step,
)
from .operators import CenteredOperator, DenseOperator, as_operator
from .poisson_offset import (
    PoissonLogNormalOffset,
    PoissonSelfNormOffset,
    _TermCache,
    glm_vi_poisson_center_ser,
    glm_vi_poisson_ser,
    log_kappa_dense,
    log_kappa_q1_dense,
    log_kappa_q1_sparse,
    log_kappa_sparse,
)
from .response import (
    Bernoulli,
    Binomial,
    Cloglog,
    Compress,
    CompressSelfNorm,
    JJEnvelope,
    NegativeBinomial,
    Poisson,
    PoissonGamma,
    ResponseModel,
    Smoothed,
)
from .response_ser import (
    _profile_null,
    build_ser_state,
    glm_center_ser_nodes,
    glm_jj_center_ser,
    glm_jj_ser,
    glm_linear_profile_ser,
    glm_linear_ser,
    glm_profile_ser_nodes,
    glm_ser_nodes,
    glm_vi_center_ser,
    glm_vi_gh_center_ser,
    glm_vi_gh_profile_ser,
    glm_vi_gh_ser,
    glm_vi_profile_ser,
    glm_vi_ser,
)
from .sampled_offset import (
    SampledOffset,
    glm_sampled_ser,
    sample_offset_deviations,
    within_offset_variance,
)

__all__ = [
    "GLMFamilyState",
    "prep_data",
    "initialize_state",
    "initialize_state_mean_message",
    "update_effect_index_step",
    "estimate_intercept_step",
    "estimate_random_intercept_step",
    "estimate_covariate_blocks_step",
    "predictor_log_mgf",
    "update_row_param_step",
    "update_row_param_loo_index_step",
    "default_schedule",
    "to_gaussian_family",
]


@dataclass(frozen=True, slots=True)
class GLMFamilyState:
    # response picks the likelihood AND its elaborations. Offset integration is a
    # family, not a flag: pass `Smoothed(Bernoulli(), GH(order=...))` (or Taylor(),
    # JJEnvelope(), JJFixed()) and the engine feeds it `(y, message_var)` as aux,
    # integrating the leave-one-out message o ~ N(mean, var) instead of using the
    # mean only (gIBSS = unwrapped response).
    response: ResponseModel = Bernoulli()  # frozen dataclass -> hashable static arg
    # intercept: HOW the shared intercept is treated -- the logistic instance of the
    # nuisance-treatment axis (cox_poisson's `baseline` is the Cox instance):
    #   "shared"   -- refit each sweep at the total predictor (estimate_intercept_step);
    #                 conditional per-feature curvature. The default.
    #   "profiled" -- a per-feature b0_j is profiled INSIDE the kernel (Schur
    #                 curvature; offset-shift-invariant evidence); no shared step, but a
    #                 post-hoc global reference q(b0) is stored (reference_intercept_step).
    #   "null"     -- fit ONCE at the b = 0 null model (in initialize_state), then
    #                 frozen: the score-analysis intercept.
    intercept: str = "shared"
    intercept_value: float = 0.0
    # intercept_var: posterior variance of the intercept factor -- q(b0) =
    # N(intercept, intercept_var), the Gaussian variational factor whose coordinate
    # update is exactly estimate_intercept's Newton + v0 = 1/(sum_i w_i + 1/tau).
    # Flows into the smoothers' ov alongside the message variance (a CONSTANT per
    # row, O(1/n)); dropped under MeanMessage (mean-only mode). For a profiled intercept
    # this holds the post-hoc reference q(b0)'s variance (0 during inference itself).
    intercept_var: float = 0.0
    # intercept_prior_variance: the (diffuse) Gaussian prior on the shared intercept,
    # q(b0) ~ N(0, tau). Applied UNIFORMLY by all three shared-intercept fitters
    # (point / Q2-Gaussian / Q1-free-form) so the intercept is a proper variational
    # factor and the ELBO's b0 term (`intercept_kl`) is a proper KL, not a flat-prior
    # entropy defined only up to an improper constant. Default 1e6 is diffuse enough to
    # be ~flat over b0's support, so fits move only at O(1/tau) ~ 1e-8 vs the old flat
    # intercept. Only the "shared" intercept reads it; the "null" score fit and profiled
    # per-feature b0 stay flat/exact, and non-GLM callers of estimate_intercept (linear/
    # cox/legacy, whose family_state lacks this field) fall back to flat.
    intercept_prior_variance: float = 1e6
    # intercept_kl: KL(q(b0) || N(0, intercept_prior_variance)) of the intercept factor, set
    # by estimate_intercept_step (shared) or reference_intercept_step (profiled reference; a
    # profiled fit always gets one); 0 for null, where b0 is a plugged-in point. The ELBO
    # subtracts it exactly as it subtracts each effect's kl.
    intercept_kl: float = 0.0
    estimate_intercept: bool = True
    estimate_prior_variance: bool = True
    prior_variance_scale: float | None = None  # half-normal(sigma; s) MAP if set; None = MLE
    max_prior_variance: float | None = None  # hard ceiling on sigma^2 (None = no cap)
    # How the effects' prior variances are estimated (when `estimate_prior_variance`):
    # "profile" maximizes each SER's ELBO over sigma^2 with every feature's q re-solved at
    # each trial value, inside the effect update (`cf_spectral.glm_spectral_ser_profiled`,
    # spectral kernel on a collapsed design: two-level, levels or Chebyshev); "em" is one
    # E[b^2] step after the update, which moves sigma^2 only part of the way and crawls
    # like 1/k toward a small or zero optimum. "grid" is "profile" on a fixed log grid
    # (`cf_spectral.glm_spectral_ser_grid`): a window of grid points around the current
    # one, re-centred while the best sits on its edge. On every other kernel "profile"
    # runs the same search around the kernel's own solve (`profile_prior_variance`), one
    # kernel call per trial; "grid" is spectral-only. None (the default) is "profile" on
    # the spectral kernel and "em" elsewhere. The spectral kernel's exact per-entry
    # fallback takes the E[b^2] step whatever this says.
    prior_variance_method: str | None = None
    quadrature_order: int = 15
    # kernel: HOW b is integrated per column (orthogonal to `intercept`; the old
    # compound names profile/vi_profile/linear_profile were kernel x intercept pairs):
    #   "quad"    glm_ser / glm_profile_ser -- MAP + GH tail on the (smoothed)
    #             cumulant; free-form q. Refuses quadratic responses (-> "linear").
    #   "linear"  glm_linear_ser / glm_linear_profile_ser -- closed-form weighted
    #             linear regression; REQUIRED for quadratic responses (Gaussian base,
    #             TaylorFixed/JJFixed schemes). Gaussian + "linear" IS linear SuSiE;
    #             JJFixed + "linear" is globaljj; TaylorFixed + "linear" is IRLS /
    #             score mode.
    #   "vi"      glm_vi_ser / glm_vi_profile_ser / glm_vi_center_ser -- Gaussian-
    #             restricted q(b|gamma) = N(m, v) with a POINTWISE scheme (GH, Taylor,
    #             JJEnvelope, ProbitMixture, PGMixture): the scheme integrates b. Since
    #             x b + o ~ N(x m, x^2 v + ov), one call of the scheme with the per-entry
    #             variance x^2 v + ov is E_{b,o}; no quadrature over b, and for a scheme
    #             closed form in its variance (the mixture tables) no quadrature at all.
    #             Newton on m, Price's theorem for v (damped in log v when it
    #             reverses: the undamped map 2-cycles at large x^2 v). With JJEnvelope: classic localjj
    #             (shared) / centered localjj (profiled). Sparse centering: the fill
    #             carries c_j m_j AND c_j^2 v_j, so the background is the 2-D surrogate
    #             of glm_vi_center_ser (as for "jj").
    #   "jj"      glm_jj_ser -- conjugate quadratic-bound SER (classic localjj);
    #             the kernel tunes the per-entry tilt itself. Shared intercept only.
    #   "vi_gh"   glm_vi_gh_ser -- Gaussian q(b|gamma) integrated by GH over b against
    #             an offset-integrated cumulant TABLE (response = Smoothed(base,
    #             CharFnOffset() | Compress() | PoissonLogNormalOffset())): CAVI in Q2.
    #             A table has no variance argument to fold x^2 v into (it is built for
    #             the other effects' actual mixture law), so GH integrates b; the Poisson
    #             table's b-integral is closed form instead. The offset table is built
    #             per update from the OTHER effects' Gaussian-mixture laws (not the
    #             message), so the offset is the true mixture, not a single Gaussian --
    #             by the exact CF product (CharFnOffset) or the quadrature peel
    #             (Compress). Shared intercept, dense or sparse, logistic (MVP).
    # `background` ("exact" O(n*p) / "chebyshev" O(n*D + D*p)) and `node_intercept`
    # ("linear"|"newton", quad only) apply to the profiled-intercept variants.
    kernel: str = "quad"
    background: str = "exact"
    node_intercept: str = "linear"
    # glm_offset: fixed (or family-refreshed) per-row BASE offset added to the linear
    # predictor: exposure offsets for Poisson, the Breslow log-cumulative-hazard for
    # cox_poisson (refreshed each sweep by its update_breslow_step), and for NegativeBinomial
    # the link shift -log r_i that `initialize_state` adds (the NB log-likelihood is the
    # logistic cumulant at eta - log r; see `response.NegativeBinomial`). Scalar 0.0 = none.
    glm_offset: object = 0.0
    # dispersion: the NegativeBinomial plug-in size r (scalar, or (n,) per row), recorded
    # from `data.dispersion` at `initialize_state` for reporting; the kernels read it from
    # the data. None for every other family.
    dispersion: object = None
    # row_param: the smoother's per-row engine-tuned parameter (JJFixed: the tilt
    # xi = sqrt(E[eta]^2 + V[eta]), globaljj-style; TaylorFixed: the expansion anchor
    # zhat, IRLS "update" or score "null"), refreshed by update_row_param_step from
    # the FULL message + the shared intercept (profiled: + the profiled null intercept).
    # Tuned per-row DATA that rides into the kernels through aux, held as state exactly
    # like the shared `intercept`.
    row_param: object = None
    skl_tolerance: float = 1e-4
    skl_history: list[float] = field(default_factory=list)
    # shared intercept's raw quadrature posterior, populated only under the
    # self-normalized offset fold (CompressSelfNorm): b0_nodes (order,) and their
    # log-unnormalized weights logW0 (order,). `intercept_value` is then the quadrature
    # posterior MEAN, so the fold folds the zero-mean residual (nodes - mean) as one
    # additive non-Gaussian effect -- the exact analogue of the Gaussian N(0, iv) seed.
    intercept_b_nodes: object = None
    intercept_log_node_weight: object = None
    # random_intercept: an iid per-row additive effect b0i ~ N(0, sigma^2_ri) with a
    # mean-field Gaussian factor q(b0i) = N(m_i, v_i) -- the shared intercept generalized
    # from a scalar to a per-row VECTOR (an observation-level random effect: logit-normal /
    # Poisson-lognormal overdispersion). Off by default. When on, its mean m_i rides in eta
    # exactly like `intercept_value`, and its per-row variance v_i folds into the effect
    # offset variance exactly like `intercept_var` -- so the plug-in modes DROP it and exact
    # Q2 CAVI INTEGRATES it, with no special-casing (that split is the whole point of the
    # term). Fit once per sweep by `estimate_random_intercept_step` (before_sweep). Since it
    # never touches X, dense and sparse (BCOO) designs give bit-identical results (the per-row
    # v_i just rides in the offset variance every builder already accepts as scalar-or-(n,)).
    # Q2 (variational_family='gaussian': cf_cavi / compress_cavi / plug-in) and plug-in are
    # supported; only the free-form Q1 ELBO is a follow-up (its self-normalized fold has no
    # offset-variance seam -- fitting a Q1 state is fine, only compute_elbo on it raises).
    random_intercept: bool = False
    random_intercept_mean: object = None  # (n,) posterior means m_i (None = off / uninit)
    random_intercept_var: object = None  # (n,) posterior variances v_i
    # sigma^2_ri: the prior variance of b0i ~ N(0, sigma^2_ri). A SCALAR (homogeneous, the
    # EBNM/estimable case) OR a per-row (n,) vector of KNOWN variances var(b0i)=sigma^2_i (a
    # heteroskedastic prior; not estimable from one observation per row, so it must stay
    # fixed). Broadcasts through the per-row Newton and the KL either way.
    random_intercept_prior_variance: object = 1.0
    random_intercept_kl: float = 0.0  # sum_i KL(N(m_i, v_i) || N(0, sigma^2_ri))
    # EBNM (heteroskedastic normal-means) M-step sigma^2 = mean_i(m_i^2 + v_i). OFF by
    # default: sigma^2 is weakly identified for an observation-level random effect (a flat
    # EBNM marginal likelihood), so it is a fixed knob unless the caller opts into estimating.
    estimate_random_intercept_variance: bool = False
    # covariate_blocks: extra covariate designs, each its OWN Gaussian factor q(alpha_b) =
    # N(m_b, V_b) with its own prior (see `gibss.covariate_blocks`). Mean-field across
    # blocks and against the shared intercept factor; each block's mean Z_b m_b rides in
    # eta and its per-row variance in the offset variance, through `_ri_mean` / `_ri_var`.
    # Refit once per sweep by `estimate_covariate_blocks_step` (before_sweep).
    covariate_blocks: tuple = ()
    # covariates: a FIXED dense (n, k) covariate design Z on `data.covariates`, absorbed
    # into the SHARED intercept factor: ONE Gaussian factor q(b0, gamma) = N(m, V) over the
    # nuisance design W = [1 | Z] (the ones column iff the intercept is estimated), with the
    # same diffuse N(0, tau I) prior (`intercept_prior_variance`). The intercept is the
    # k = 0 case: `intercept_value` / `intercept_var` stay b0's marginal mean and variance
    # (m[0], V[0, 0]), so every intercept consumer is unchanged. Row i sees the factor only
    # through the scalar w_i' (b0, gamma) ~ N(w_i' m, w_i' V w_i), so its mean rides in eta
    # (`covariate_eta` = Z gamma, next to `intercept_value`) and its per-row variance
    # (`nuisance_var`) rides in the effect offset variance where the scalar `intercept_var`
    # did -- the plug-in modes drop it, exact Q2 CAVI integrates it, dense and sparse X
    # alike (the factor never touches X). The joint covariance V keeps the b0-gamma
    # correlation inside the factor (no mean-field split between them), so Z needs no
    # centering. Shared intercept only: a profiled intercept has no shared factor to put Z
    # in (ValueError), and the free-form Q1 intercept has no per-row-variance seam
    # (NotImplementedError) -- both checked at `initialize_state`.
    covariate_mean: object = None  # (k,) posterior mean of gamma (None = no covariates)
    covariate_eta: object = 0.0  # (n,) Z @ covariate_mean (scalar 0.0 = none)
    nuisance_cov: object = None  # (d, d) joint posterior covariance of (b0, gamma)
    nuisance_var: object = None  # (n,) w_i' V w_i; None = intercept-only (use intercept_var)
    # offset_sample_seed / offset_sample_key: the PRNG state of the sampled-offset update
    # (`Smoothed(base, SampledOffset())`, see `sampled_offset`). The key is split and
    # written back at every effect and intercept update, so a fit is a deterministic
    # function of the seed; None until the first draw (then PRNGKey(offset_sample_seed)).
    offset_sample_seed: int = 0
    offset_sample_key: object = None

    def __post_init__(self):
        if self.prior_variance_method not in (None, "profile", "grid", "em"):
            raise ValueError(
                f"prior_variance_method must be 'profile', 'grid' or 'em'; got "
                f"{self.prior_variance_method!r}."
            )
        smoother = getattr(self.response, "smoother", None)
        if self.prior_variance_method == "grid" and not isinstance(smoother, CharFnSpectral):
            raise ValueError(
                "prior_variance_method='grid' needs the spectral kernel; use 'profile' or "
                "'em' with the others."
            )
        if self.prior_variance_method == "profile" and isinstance(smoother, SampledOffset):
            raise NotImplementedError(
                "prior_variance_method='profile' with offset_integration='sampled': each "
                "trial would draw fresh offsets, so the trials are not comparable. Use 'em'."
            )
        legacy = {"profile": "quad", "vi_profile": "vi", "linear_profile": "linear"}
        if self.kernel in legacy:
            raise ValueError(
                f"kernel={self.kernel!r} was split into orthogonal axes: use "
                f"kernel={legacy[self.kernel]!r}, intercept='profiled'."
            )
        if self.kernel not in ("quad", "linear", "vi", "jj", "vi_gh"):
            raise ValueError(
                f"unknown kernel {self.kernel!r}; use 'quad', 'linear', 'vi', 'jj' "
                f"or 'vi_gh'"
            )
        if self.kernel == "vi_gh":
            # Two responses are valid: (a) an offset-integrated-cumulant smoother --
            # Smoothed(base, CharFnOffset() | Compress() | PoissonLogNormalOffset()) --
            # for the exact Q2 mixture offset; or (b) a PLAIN base (not Smoothed) for the
            # PLUG-IN Q2 (offset = the other effects' mean, no table). Anything else (e.g.
            # a pointwise GH/Taylor scheme) is wrong. CharFnOffset (logistic CF) and
            # Compress (quadrature peel) hand vi_gh the 7-tuple table; the analytic Poisson
            # smoother hands (y, logkappa) -- both are opaque pytrees consumed via `terms`.
            ok = (not isinstance(self.response, Smoothed)) or isinstance(
                self.response.smoother,
                (CharFnOffset, Compress, PoissonLogNormalOffset, SampledOffset),
            )
            if not ok:
                raise ValueError(
                    "kernel='vi_gh' needs response = Smoothed(base, CharFnOffset()|"
                    "Compress()|PoissonLogNormalOffset()|SampledOffset()) for CAVI in Q2, "
                    "or a plain base for the plug-in Q2 (offset_integration='none'); got "
                    f"{self.response!r}."
                )
        if isinstance(getattr(self.response, "smoother", None), SampledOffset):
            if self.intercept == "profiled":
                raise ValueError(
                    "offset_integration='sampled' supports intercept='shared' or 'null' "
                    "(the profiled intercept re-fits b0 per feature inside the kernel)."
                )
            if self.random_intercept:
                raise NotImplementedError(
                    "offset_integration='sampled' does not support random_intercept yet "
                    "(its per-row factor update needs the sampled offset of all effects)."
                )
        if self.intercept not in ("shared", "profiled", "null"):
            raise ValueError(
                f"unknown intercept {self.intercept!r}; use 'shared', 'profiled' "
                f"or 'null'"
            )
        if self.kernel == "jj" and self.intercept == "profiled":
            raise ValueError(
                "kernel='jj' has no profiled-intercept variant (the conjugate "
                "update is shared-intercept only); use kernel='vi', "
                "intercept='profiled' (== centered localjj) instead."
            )
        quadratic = bool(getattr(self.response, "quadratic", False))
        if quadratic and self.kernel == "quad":
            raise ValueError(
                f"response {type(self.response).__name__} is quadratic (conjugate): "
                f"use kernel='linear' -- 'quad' would numerically integrate a "
                f"closed-form Gaussian (Newton + GH tail for one WLS solve)."
            )
        if not quadratic and self.kernel == "linear":
            raise ValueError(
                f"kernel='linear' needs a quadratic response (Gaussian base, or "
                f"Smoothed(base, TaylorFixed()/JJFixed())); "
                f"{type(self.response).__name__} is not."
            )


def _blocks_sum(fs, field_name, skip):
    total = 0.0
    for b in getattr(fs, "covariate_blocks", ()):
        v = getattr(b, field_name)
        if b.name != skip and v is not None:
            total = total + jnp.asarray(v)
    return total


def psi_rest(state):
    """The mean of psi without b0, (n,): the effects' message mean, `glm_offset` and every
    covariate block's Z_b m_b. b0's mean is added by each caller (the b0 update integrates
    q(b0) itself)."""
    fs = state.family_state
    rest = (fs.glm_offset + jnp.asarray(state.total_message.mean)
            + _blocks_sum(fs, "eta", None))
    return jnp.broadcast_to(jnp.asarray(rest, dtype=float), jnp.shape(state.total_message.mean))


def _blocks_var(fs):
    """Per-row variance of the covariate blocks' contribution to psi (0.0 without blocks)."""
    return _blocks_sum(fs, "row_var", None)


def _ri_mean(fs, skip=None):
    """The per-row factors' posterior mean in eta: the random intercept's m_i plus each
    covariate block's Z_b m_b, or scalar 0.0 when none is on. `skip` drops the block being
    updated (mean-field). Guarded via getattr so non-GLM family states (twogroup / cox /
    linear, which call `_effect_offset`) fall through to 0.0."""
    m = getattr(fs, "random_intercept_mean", None)
    m = 0.0 if m is None else jnp.asarray(m)
    return m + _blocks_sum(fs, "eta", skip)


def _ri_var(state, include=True, skip=None):
    """The per-row factors' variance folded into the effect offset variance: the random
    intercept's v_i plus each covariate block's z_i' V_b z_i. 0.0 when none is on, in
    mean-only (MeanMessage) mode, or when excluded (mean-field: updating the random
    intercept's own factor); `skip` drops the block being updated."""
    if not include or isinstance(state.total_message, MeanMessage):
        return 0.0
    fs = state.family_state
    v = getattr(fs, "random_intercept_var", None)
    v = 0.0 if v is None else jnp.asarray(v)
    return v + _blocks_sum(fs, "row_var", skip)


def _has_covariates(fs):
    return getattr(fs, "covariate_mean", None) is not None


def _nuisance_mean(fs):
    """The shared nuisance factor's mean in eta: b0 + Z gamma (just b0 without covariates).
    Scalar when there are no covariates, (n,) with them."""
    return fs.intercept_value + getattr(fs, "covariate_eta", 0.0)


def _nuisance_var(fs):
    """Per-row posterior variance of the shared nuisance factor's contribution to eta,
    w_i' V w_i: the scalar `intercept_var` (v0) for an intercept-only factor, the (n,)
    `nuisance_var` once covariates are in the factor. Folds into the effect offset
    variance wherever the intercept's v0 did."""
    nv = getattr(fs, "nuisance_var", None)
    return fs.intercept_var if nv is None else jnp.asarray(nv)


def _nuisance_design(data, fs):
    """`(W, has_intercept)`: the shared nuisance factor's dense design W = [1 | Z]. The
    ones column is present when the shared intercept is estimated -- or always under
    intercept='null' (the frozen null fit fits b0) and 'profiled' (whose post-fit
    reference factor is not gated on `estimate_intercept`); the Z block when
    `data.covariates` is set. W is None when neither applies (nothing to fit)."""
    n = jnp.shape(jnp.asarray(data.y))[0]
    has_icpt = bool(getattr(fs, "estimate_intercept", True)) or (
        getattr(fs, "intercept", "shared") in ("null", "profiled")
    )
    cols = [jnp.ones((n, 1))] if has_icpt else []
    Z = getattr(data, "covariates", None)
    if Z is not None:
        cols.append(jnp.asarray(Z))
    if not cols:
        return None, has_icpt
    return jnp.concatenate(cols, axis=1), has_icpt


def _nuisance_init(fs, has_icpt):
    """The factor's current mean vector m = (b0, gamma) in W's column order (warm start)."""
    parts = [jnp.asarray(fs.intercept_value)[None]] if has_icpt else []
    if _has_covariates(fs):
        parts.append(jnp.asarray(fs.covariate_mean))
    return jnp.concatenate(parts)


def _gauss_kl(m, V, tau):
    """KL(N(m, V) || N(0, tau I)) for a d-dimensional Gaussian factor."""
    d = m.shape[0]
    _, logdet = jnp.linalg.slogdet(V)
    return 0.5 * (jnp.trace(V) / tau + m @ m / tau - d + d * math.log(tau) - logdet)


def _nuisance_kl(fs):
    """The stored shared factor's KL against its N(0, tau I) prior, recomputed from the
    posterior (not the stored `intercept_kl`, which reflects the FITTING mode and is 0 for
    a null fit). Intercept-only: the scalar closed form; with covariates: the joint."""
    tau = float(getattr(fs, "intercept_prior_variance", 1e6))
    V = getattr(fs, "nuisance_cov", None)
    if V is None:
        m0 = float(getattr(fs, "intercept_value", 0.0))
        v0 = max(float(getattr(fs, "intercept_var", 0.0)), 1e-300)
        return float(0.5 * (v0 / tau + m0 * m0 / tau - 1.0 + math.log(tau / v0)))
    V = jnp.asarray(V)
    has_icpt = V.shape[0] == jnp.asarray(fs.covariate_mean).shape[0] + 1
    return float(_gauss_kl(_nuisance_init(fs, has_icpt), V, tau))


def _nuisance_fields(data, fs, m, V):
    """family_state update dict for a fitted Gaussian shared factor q(b0, gamma) = N(m, V):
    b0's marginal (`intercept_value`, `intercept_var`), the covariate block (`covariate_mean`,
    `covariate_eta` = Z gamma, `nuisance_cov`, per-row `nuisance_var` = w_i' V w_i) and the
    joint KL. Intercept-only (k = 0) writes exactly the three scalar fields it always did."""
    W, has_icpt = _nuisance_design(data, fs)
    tau = fs.intercept_prior_variance
    out = dict(intercept_kl=float(_gauss_kl(m, V, tau)))
    if has_icpt:
        out.update(intercept_value=float(m[0]), intercept_var=float(V[0, 0]))
    Z = getattr(data, "covariates", None)
    if Z is not None:
        gamma = m[1:] if has_icpt else m
        out.update(
            covariate_mean=gamma,
            covariate_eta=jnp.asarray(Z) @ gamma,
            nuisance_cov=V,
            nuisance_var=jnp.sum((W @ V) * W, axis=1),
        )
    return out


def _zero_nuisance_var(fs, n):
    """Mean-field self-exclusion: the factor's own spread out of the offset variance."""
    nv = None if not _has_covariates(fs) else jnp.zeros(n)
    return replace(fs, intercept_var=0.0, nuisance_var=nv)


def _offset_var(state, include_intercept_var=True, include_ri_var=True, skip_block=None):
    """Per-row variance of the random offset: the message variance plus the shared
    nuisance factor's variance (the intercept's constant v0, or per-row w_i' V w_i with
    covariates) plus the random intercept's per-row variance. Each is excluded under
    MeanMessage (mean-only mode), and its own factor is excluded when that factor is the
    one being updated (mean-field)."""
    fs = state.family_state
    ov = jnp.asarray(state.total_message.var)
    if include_intercept_var and not isinstance(state.total_message, MeanMessage):
        ov = ov + _nuisance_var(fs)
    ov = ov + _ri_var(state, include_ri_var, skip=skip_block)
    return ov


def predictor_log_mgf(data, state):
    """Per-row log E_q[e^{psi_i}] (n,) of the predictor WITHOUT the base offset
    (`glm_offset`): every effect, the shared intercept/covariate factor, the random
    intercept and every covariate block, under the fit's offset law -- the expectation a
    log-link family's nonparametric baseline is profiled against (the Breslow M-step of
    `cox_poisson`, dLambda0_k = d_k / sum_{R_k} E_q[e^{psi}]). The factors are independent,
    so it is the mean plus a sum of zero-mean log-MGFs:
      point law (no smoother, or the mean-only message)  -- 0: e^{E psi};
      a Gaussian offset scheme (GH, ...)                  -- ov / 2, ov every factor's
                                                             per-row variance;
      exact Q2 Poisson (`PoissonLogNormalOffset`)         -- the effects' mixture log-MGF
                                                             plus the Gaussian factors' ov / 2."""
    fs = state.family_state
    mean = jnp.asarray(state.total_message.mean) + _nuisance_mean(fs) + _ri_mean(fs)
    mean = jnp.broadcast_to(mean, (data.X.shape[0],))
    sm = fs.response.smoother if isinstance(fs.response, Smoothed) else None
    if sm is None or isinstance(state.total_message, MeanMessage):
        return mean
    if isinstance(sm, PoissonLogNormalOffset):
        effects = list(state.single_effects)
        _, logk = _build_offset_table(data, state, effects, _intercept_ov(state) + _ri_var(state),
                                      keys=list(range(len(effects))))
        return mean + jnp.asarray(logk)
    if sm.takes_row_param or isinstance(
            sm, (JJEnvelope, PoissonGamma, CharFnOffset, Compress, SampledOffset)):
        raise NotImplementedError(
            f"predictor_log_mgf: no closed-form E_q[e^psi] for the {type(sm).__name__} "
            "offset scheme.")
    return mean + 0.5 * jnp.asarray(_offset_var(state))


def _response_aux(data):
    """The per-row observation leaf the kernels receive as `aux` (or as its first leaf):
    `y` for a plain-observation family, the pair `(y, n_trials)` for Binomial, or the
    data's `response_rows` when it carries them (a tuple of per-row arrays). Follows the
    data: a `n_trials` field on `data` selects the pair (`initialize_state` checks that it
    matches the response). Everything downstream broadcasts it leaf-wise."""
    rows = getattr(data, "response_rows", None)
    if rows is not None:  # a structured per-row leaf (the transformation model's rows)
        return rows
    y = jnp.asarray(data.y)
    n_trials = getattr(data, "n_trials", None)
    if n_trials is not None:
        return y, jnp.asarray(n_trials)
    dispersion = getattr(data, "dispersion", None)
    if dispersion is not None:
        return y, jnp.asarray(dispersion)
    return y


def _check_trials(data, response):
    """A Binomial response needs `data.n_trials` and a NegativeBinomial response needs
    `data.dispersion`; any other response must carry neither."""
    base = response.base if isinstance(response, Smoothed) else response
    has = getattr(data, "n_trials", None) is not None
    if isinstance(base, Binomial) and not has:
        raise ValueError(
            "Binomial response needs per-row trial counts: prep_data(X, y, n_trials=...) "
            "(front door: fit_glm_susie(X, y, trials=...))."
        )
    if has and not isinstance(base, (Binomial, Cloglog)):
        raise ValueError(
            f"data carries n_trials but the response is {type(base).__name__}; use the "
            "Binomial response (family='binomial'), the cloglog one (family='cloglog') or "
            "drop the trial counts."
        )
    has_r = getattr(data, "dispersion", None) is not None
    if isinstance(base, NegativeBinomial) and not has_r:
        raise ValueError(
            "NegativeBinomial response needs the plug-in dispersion: prep_data(X, y, "
            "dispersion=...) (front door: fit_glm_susie(X, y, family='negative_binomial'), "
            "which estimates it under the null model unless dispersion= is given)."
        )
    if has_r and not isinstance(base, NegativeBinomial):
        raise ValueError(
            f"data carries a dispersion but the response is {type(base).__name__}; use the "
            "NegativeBinomial response (family='negative_binomial') or drop it."
        )


def _nb_link_shift(data, fs):
    """NegativeBinomial: the kernels work in eta' = eta - log r, so the link shift -log r_i
    joins the fixed offset once, at state construction, and the plug-in dispersion is
    recorded on the family state. No-op for every other family."""
    r = getattr(data, "dispersion", None)
    if r is None:
        return fs
    r = jnp.asarray(r)
    return replace(fs, glm_offset=jnp.asarray(fs.glm_offset) - jnp.log(r), dispersion=r)


def _aux(data, state, include_intercept_var=True, include_ri_var=True, exclude_effect=None,
         skip_block=None):
    """Kernel aux: y; a Smoothed response adds the offset variance (and, for
    row-parameterized schemes under the quadrature/profile kernels, the per-row
    parameter tuned by update_row_param_step -- the jj kernel builds its own
    per-entry tilt instead).

    The Poisson-Gamma smoother's "mixture" offset law replaces the Gaussian-moment
    variance by twice the exact zero-mean log-MGF of the effects' mixture laws (its aux
    contract): the OTHER effects for an effect update (`exclude_effect` = the slot being
    refit), all effects for the intercept, plus the homogeneous Gaussian factors the
    variance would have carried (shared intercept v0, random intercept v_i).
    `skip_block` leaves that covariate block's own spread out (mean-field: its update)."""
    y = _response_aux(data)
    fs = state.family_state
    if not isinstance(fs.response, Smoothed):
        return y
    smoother = fs.response.smoother
    if isinstance(smoother, PoissonGamma) and smoother.offset_law == "mixture":
        gauss = 0.0 if isinstance(state.total_message, MeanMessage) else (
            (_nuisance_var(fs) if include_intercept_var else 0.0)
            + _ri_var(state, include_ri_var, skip=skip_block)
        )
        return y, 2.0 * _poisson_gamma_log_mgf(data, state, smoother, exclude_effect, gauss)
    ov = _offset_var(state, include_intercept_var, include_ri_var, skip_block=skip_block)
    if smoother.takes_row_param and fs.kernel != "jj":
        return y, ov, jax.tree_util.tree_map(jnp.asarray, fs.row_param)
    return y, ov


def _intercept_ov(state):
    """Posterior variance v0 of the shared intercept's Gaussian factor q(b0)=N(m0,v0), to
    be folded into the effect offsets (CAVI in Q2 treats b0 as a unit-column effect). 0 if
    there is no shared intercept, or in mean-only (MeanMessage) mode."""
    fs = state.family_state
    if fs.intercept != "shared" or isinstance(state.total_message, MeanMessage):
        return 0.0
    nv = _nuisance_var(fs)
    return float(nv) if jnp.ndim(nv) == 0 else nv


def _poisson_gamma_cache(smoother):
    """The per-fit memo of per-effect log-MGF terms for a PoissonGamma smoother (lazily
    attached: the smoother is a frozen dataclass in `response`, the memo lives here)."""
    cache = getattr(smoother, "_log_mgf_cache", None)
    if cache is None:
        cache = _TermCache()
        object.__setattr__(smoother, "_log_mgf_cache", cache)
    return cache


def _poisson_gamma_log_mgf(data, state, smoother, exclude_effect, offset_var):
    """Per-row zero-mean log-MGF `log E[e^{o - E o}]` (n,) of the effects' laws (all but
    `exclude_effect`) plus one homogeneous zero-mean Gaussian N(0, offset_var): the
    PoissonGamma "mixture" offset law. Gaussian effects fold by the closed-form mixture MGF
    (`log_kappa_dense/sparse`), free-form (quad) effects by the exact node sum
    (`log_kappa_q1_*`); a centered BCOO design takes the baseline+support split. Per-effect
    terms are memoized by slot (`_TermCache`), so a sweep builds each once."""
    effects = list(state.single_effects)
    keys = [j for j in range(len(effects)) if j != exclude_effect]
    eff = [effects[j] for j in keys]
    X = data.X
    n = X.shape[0]
    cache = _poisson_gamma_cache(smoother)
    cbar = getattr(data, "column_center", None)
    if any(e.b_nodes is not None for e in eff):
        node_eff = [
            (jnp.asarray(e.b_nodes).T, jnp.asarray(e.log_node_weight).T)
            for e in eff if e.b_nodes is not None
        ]
        node_keys = [k for k, e in zip(keys, eff) if e.b_nodes is not None]
        # memo validity keys: the STORED node arrays (the fold consumes transposed views)
        refs = [(e.b_nodes, e.log_node_weight) for e in eff if e.b_nodes is not None]
        if is_bcoo(X):
            logk = log_kappa_q1_sparse(
                X, node_eff, n, colmean=cbar, keys=node_keys, cache=cache, refs=refs
            )
        else:
            logk = log_kappa_q1_dense(X, node_eff, n, keys=node_keys, cache=cache, refs=refs)
        return logk + 0.5 * jnp.asarray(offset_var)
    if is_bcoo(X):
        return log_kappa_sparse(
            X, [(e.alpha, e.mu, e.var) for e in eff], offset_var=offset_var,
            colmean=cbar, keys=keys, cache=cache,
        )
    Xd = jnp.asarray(X)
    return log_kappa_dense(
        [(Xd, e.alpha, e.mu, e.var) for e in eff], n, offset_var=offset_var,
        keys=keys, cache=cache,
    )


def _gh_expand(effect, order):
    """A Gaussian-mixture effect `(alpha, mu, var)` (each (p,)) as raw quadrature
    `(b_nodes, logW)` (each (p, order)): every feature's `N(mu_c, var_c)` becomes its
    `order`-node Gauss-Hermite rule with selection weight `alpha_c`. A Gaussian component
    folded by GH IS this node set, so this lets the Compress Gaussian fold reuse the
    self-normalized (raw-node) centered sparse fold. `softmax(logW)` = `alpha_c * w_gh`."""
    alpha, mu, var = (jnp.asarray(effect[0]), jnp.asarray(effect[1]), jnp.asarray(effect[2]))
    xgh_np, logw_np = _gh_rule(order)
    xgh, logwgh = jnp.asarray(xgh_np), jnp.asarray(logw_np)
    b_nodes = mu[:, None] + jnp.sqrt(2.0 * jnp.maximum(var, 0.0))[:, None] * xgh[None, :]
    logW = jnp.log(alpha)[:, None] + logwgh[None, :]  # softmax normalizes the GH weights
    return b_nodes, logW


def _ov_any_positive(offset_var):
    """Is any entry of a scalar-or-(n,) offset variance positive? A scalar stays host-side
    (no device sync); an array forces one host sync (only in the Compress aux build, off the
    hot path). Decides whether to seed the offset fold with the zero-mean Gaussian carrying
    the shared intercept's v0 and/or the random intercept's per-row v_i."""
    ov = jnp.asarray(offset_var)
    return float(ov) > 0.0 if ov.ndim == 0 else bool(jnp.any(ov > 0.0))


def _build_offset_table(data, state, effects, offset_var, keys=None):
    """The vi_gh aux: an offset-integrated cumulant table from an explicit list of
    single-effects (each read in EFFECT space -- x, alpha, mu, var) PLUS one homogeneous
    zero-mean Gaussian `N(0, offset_var)` (the shared intercept's factor). The offset MEAN
    lives in eta (the table is centered at 0); the caller's `offset` carries it.

    Two builders share this seam and the same table contract:
      CharFnOffset : exact CF product; the effects' mixtures and `offset_var` both fold
                     into the closed-form CF (obar=0 already). `keys` (the effects' slot
                     indices) lets it memoize each effect's CF factor across the tables of
                     a sweep (`cf_offset._FactorCache`), so a factor is computed once per
                     effect update, not once per table.
      Compress     : quadrature peel; the intercept N(0, offset_var) is seeded first
                     (sparse `init=`) or appended as a zero-mean effect (dense), and the
                     result is RE-CENTERED to obar=0 (coeffs unchanged, interval was at
                     -s) so the mean is not double-counted against eta."""
    fs = state.family_state
    smoother, base = fs.response.smoother, fs.response.base
    X = data.X
    y = _response_aux(data)
    n = X.shape[0]

    if isinstance(smoother, PoissonLogNormalOffset):
        # Analytic Poisson: the offset-integrated cumulant is closed form, so the aux is
        # just (y, logkappa) -- no table, no re-centering (the mean lives in eta). Same
        # effect-space inputs as CharFnOffset: the shared design + each effect's law.
        if is_bcoo(X):
            eff = [(e.alpha, e.mu, e.var) for e in effects]
            # centered sparse: the off-support fill is -c_j, folded via the MGF
            # baseline+support split (colmean) instead of zero-clumping -- no densify.
            cbar = getattr(data, "column_center", None)
            return smoother.build_aux_sparse(
                base, y, X, eff, offset_var=offset_var, colmean=cbar, keys=keys
            )
        eff = [(X, e.alpha, e.mu, e.var) for e in effects]
        return smoother.build_aux(base, y, eff, offset_var=offset_var, keys=keys)

    if isinstance(smoother, Compress):
        if is_bcoo(X):
            eff = [(e.alpha, e.mu, e.var) for e in effects]
            init = None
            if _ov_any_positive(offset_var):  # seed the fold with the zero-mean Gaussian
                # (shared intercept v0 + random intercept per-row v_i); build_aux takes the
                # per-component variance and the sparse folds broadcast a scalar/(n,) V0 init.
                z1 = jnp.zeros((n, 1))
                ov = jnp.broadcast_to(jnp.asarray(offset_var, dtype=z1.dtype), (n,))
                _, _, _, _, cll0, cg0, cw0 = smoother.build_aux(base, y, z1, ov[:, None], z1)
                init = (-cll0, -cg0, cw0, ov)
            cbar = getattr(data, "column_center", None)
            if cbar is not None:
                # centered sparse design: offset is (x_ij - c_j) b, so a zero entry is a
                # point mass at -c_j b (NOT 0) and zero-clumping breaks. A Gaussian
                # component folded by GH IS a raw node set, so GH-expand the mixtures and
                # reuse the self-normalized CENTERED fold (its -c_j background split).
                gh_eff = [_gh_expand(t, smoother.inner.order) for t in eff]
                aux = smoother.build_aux_selfnorm_sequential_sparse_centered(
                    base, y, X, gh_eff, cbar, init=init
                )
            else:
                aux = smoother.build_aux_sequential_sparse(base, y, X, eff, init=init)
        else:
            Xd = jnp.asarray(X)
            eff = [
                (Xd * jnp.asarray(e.mu)[None, :],
                 Xd**2 * jnp.asarray(e.var)[None, :],
                 jnp.broadcast_to(jnp.log(jnp.asarray(e.alpha))[None, :], Xd.shape))
                for e in effects
            ]
            if _ov_any_positive(offset_var):  # zero-mean Gaussian offset: icpt v0 + ri v_i
                zc = jnp.zeros((n, 1))
                ov = jnp.broadcast_to(jnp.asarray(offset_var, dtype=Xd.dtype), (n,))
                eff.append((zc, ov[:, None], zc))
            aux = smoother.build_aux_sequential(base, y, eff)
        y_, _obar, _center, hw, cll, cg, cw = aux
        z = jnp.zeros_like(hw)  # re-center obar/center -> 0 (mean lives in eta)
        return (y_, z, z, hw, cll, cg, cw)

    # CharFnOffset: obar=0 already; the intercept variance folds via offset_var.
    if is_bcoo(X):
        eff = [(e.alpha, e.mu, e.var) for e in effects]
        # centered sparse design: the off-support fill is -c_j (not 0), so the offset CF
        # uses the baseline+support split (colmean) instead of zero-clumping -- no densify.
        cbar = getattr(data, "column_center", None)
        return smoother.build_aux_sparse(
            base, y, X, eff, offset_var=offset_var, colmean=cbar, keys=keys
        )
    eff = [(X, e.alpha, e.mu, e.var) for e in effects]
    return smoother.build_aux(base, y, eff, offset_var=offset_var, keys=keys)


def _offset_table_aux(data, state, l):
    """Effect-j vi_gh aux: fold the OTHER effects' Gaussian mixtures PLUS the shared
    intercept's Gaussian factor N(0, v0). The offset MEAN lives in eta (the caller's
    `offset` = LOO message mean + intercept m0)."""
    keys = [j for j in range(len(state.single_effects)) if j != l]
    others = [state.single_effects[j] for j in keys]
    # offset_var: the shared intercept's N(0, v0) PLUS the random intercept's per-row v_i
    # (both are homogeneous zero-mean Gaussian offsets to fold; the effect means ride in eta).
    return _build_offset_table(
        data, state, others, _intercept_ov(state) + _ri_var(state), keys=keys
    )


def _intercept_offset_aux(data, state):
    """Intercept vi_gh aux: fold ALL L effects (the intercept is a unit-ones-column
    effect, so its offset is every b_l; it excludes ITSELF). The random intercept, being a
    SEPARATE factor, is part of the shared intercept's offset -> its per-row v_i rides in
    offset_var (its mean rides in eta via `_intercept_gaussian`'s total_mean)."""
    effects = list(state.single_effects)
    return _build_offset_table(
        data, state, effects, _ri_var(state), keys=list(range(len(effects)))
    )


def _poisson_vi_aux(response, aux):
    """`(y, logkappa)` when the vi_gh response is the log-link Poisson -- plain (`logkappa
    = 0`, plug-in Q2) or with the analytic offset fold `PoissonLogNormalOffset` (CAVI in
    Q2) -- whose Gaussian expectation over b is closed form (`glm_vi_poisson_ser`); else
    None (the kernel integrates b by GH)."""
    if type(response) is Poisson:
        y = jnp.asarray(aux)
        return y, jnp.zeros(y.shape[0])
    if (
        isinstance(response, Smoothed)
        and type(response.base) is Poisson
        and isinstance(response.smoother, PoissonLogNormalOffset)
    ):
        y, logk = aux
        return jnp.asarray(y), jnp.asarray(logk)
    return None


def _fit_effect_raw(data, fs, aux, offset, prior_variance, order):
    """(kernel, intercept) dispatch, returning the raw per-feature (mu, var, log_bf,
    coefficient_kl, nodes) so wrappers (e.g. cox_poisson's partial-likelihood read-out)
    can adjust before assembling the SER state. `nodes` is `(b_nodes, log_node_weight)`
    -- the adaptive-GH quadrature representation of the per-feature posterior, each
    (order, p) -- for the plain `quad`/shared kernel (which the self-normalized offset
    fold consumes), else `None`."""
    offset = jnp.asarray(offset)
    op = as_operator(data.X)
    profiled = fs.intercept == "profiled"
    center = getattr(data, "column_center", None)
    if center is not None and not profiled:
        # sparse (BCOO) implicit pre-centering: eta = offset + (x_ij - c_j) b_j with c_j
        # fixed. Profiled is invariant to column shifts, so it ignores `center`.
        if fs.kernel == "quad":
            # nonlinear per-feature Laplace: the off-support fill-in is the 1-D row
            # background (glm_center_ser). column_center is BCOO-only (dense is centered
            # eagerly), so exact O(n*p) defeats the sparsity -> default exact to chebyshev.
            bg = "chebyshev" if fs.background == "exact" else fs.background
            mu, var, log_bf, coefficient_kl, b_nodes, log_node_weight = (
                glm_center_ser_nodes(
                    op, aux, offset, center, prior_variance, fs.response,
                    order=order, background=bg,
                )
            )
            # Expose the centered per-feature quad nodes so the sparse-CENTERED
            # self-normalized offset fold can fold this effect against (x_ij - c_j) b.
            return mu, var, log_bf, coefficient_kl, (b_nodes, log_node_weight)
        if fs.kernel == "vi_gh" and (pois := _poisson_vi_aux(fs.response, aux)):
            # log link: E_b and the -c_j background are closed form (exact, no GH/Chebyshev)
            mu, var, log_bf, coefficient_kl = glm_vi_poisson_center_ser(
                op, *pois, offset, center, prior_variance,
            )
            return mu, var, log_bf, coefficient_kl, None
        if fs.kernel == "vi_gh":
            # CAVI in Q2 on a centered sparse column: GH over b against the offset table,
            # with the same support+background split as glm_center_ser for the -c_j fill.
            bg = "chebyshev" if fs.background == "exact" else fs.background
            mu, var, log_bf, coefficient_kl = glm_vi_gh_center_ser(
                op, aux, offset, center, prior_variance, fs.response,
                order=order, background=bg,
            )
            return mu, var, log_bf, coefficient_kl, None
        if fs.kernel == "jj":
            # conjugate localjj on a centered sparse column: the per-entry tilt puts a SECOND
            # per-feature param off-support (variance c_j^2 v alongside the mean shift c_j m),
            # so the -c_j fill background is a 2-D Chebyshev surrogate in (c m, c^2 v) +
            # the O(nnz) support correction (glm_jj_center_ser).
            bg = "chebyshev" if fs.background == "exact" else fs.background
            mu, var, log_bf, coefficient_kl = glm_jj_center_ser(
                op, aux, offset, center, prior_variance, fs.response, background=bg,
            )
            return mu, var, log_bf, coefficient_kl, None
        if fs.kernel == "linear":
            # quadratic response: w is constant, so centering is EXACT and row-wise --
            # a CenteredOperator's rank-1 rmatvec/moment(2) corrections carry it (O(nnz)
            # on BCOO, no background). Wrap the op and fall through to the linear branch.
            op = CenteredOperator.from_offsets(op, center)
        elif fs.kernel == "vi":
            # Gaussian q + a pointwise scheme on a centered sparse column: the per-entry
            # variance x^2 v puts a SECOND per-feature param off-support (c_j^2 v_j next to
            # the shift c_j m_j), so the -c_j fill background is the 2-D Chebyshev surrogate
            # in (c m, c^2 v) + the O(nnz) support correction (glm_vi_center_ser), as for jj.
            bg = "chebyshev" if fs.background == "exact" else fs.background
            mu, var, log_bf, coefficient_kl = glm_vi_center_ser(
                op, aux, offset, center, prior_variance, fs.response, background=bg,
            )
            return mu, var, log_bf, coefficient_kl, None
        else:
            raise NotImplementedError(
                f"sparse (BCOO) pre-centering: unexpected kernel {fs.kernel!r}."
            )
    nodes = None  # (b_nodes, log_node_weight) for the plain quad/shared kernel, else None
    if fs.kernel == "quad" and profiled:
        mu, var, log_bf, coefficient_kl, _, _, b_nodes, log_node_weight = (
            glm_profile_ser_nodes(
                op, aux, offset, prior_variance, fs.response, order=order,
                background=fs.background, node_intercept=fs.node_intercept,
            )
        )
        # The profile-marginalized b-posterior nodes: the CompressSelfNorm offset fold
        # folds these against o = X*b (the profiled per-feature intercept is excluded
        # from the message, and there is no shared intercept to fold), so exposing them
        # is all that is needed to make compress_selfnorm work under intercept='profiled'.
        nodes = (b_nodes, log_node_weight)
    elif fs.kernel == "quad":
        mu, var, log_bf, coefficient_kl, b_nodes, log_node_weight = glm_ser_nodes(
            op, aux, offset, prior_variance, fs.response, order=order,
        )
        nodes = (b_nodes, log_node_weight)
    elif fs.kernel == "linear":
        fn = glm_linear_profile_ser if profiled else glm_linear_ser
        out = fn(op, aux, offset, prior_variance, fs.response)
        mu, var, log_bf, coefficient_kl = out[:4]
    elif fs.kernel == "vi" and profiled:
        mu, var, log_bf, coefficient_kl, _, _ = glm_vi_profile_ser(
            op, aux, offset, prior_variance, fs.response,
            background=fs.background,
        )
    elif fs.kernel == "vi":
        mu, var, log_bf, coefficient_kl = glm_vi_ser(
            op, aux, offset, prior_variance, fs.response,
        )
    elif fs.kernel == "vi_gh" and profiled:
        # CAVI in Q2 with a profiled per-feature intercept: b0_j maximized out pointwise
        # (no shared q(b0) -> the table was built with offset_var=0, so no double-count).
        mu, var, log_bf, coefficient_kl, _, _ = glm_vi_gh_profile_ser(
            op, aux, offset, prior_variance, fs.response, order=order,
            background=fs.background,
        )
    elif fs.kernel == "vi_gh" and (pois := _poisson_vi_aux(fs.response, aux)):
        # log link: the Gaussian expectation over b is the log-normal MGF, so the kernel
        # needs no GH (gibss_gaussian on Poisson, and cf_cavi's PoissonLogNormalOffset).
        mu, var, log_bf, coefficient_kl = glm_vi_poisson_ser(
            op, *pois, offset, prior_variance,
        )
    elif fs.kernel == "vi_gh":
        # CAVI in Q2: `aux` is the CharFnOffset table built from the OTHER effects'
        # Gaussian-mixture laws (by _offset_table_aux, in the effect step); GH integrates b.
        mu, var, log_bf, coefficient_kl = glm_vi_gh_ser(
            op, aux, offset, prior_variance, fs.response, order=order,
        )
    else:  # jj (shared only, validated at construction)
        mu, var, log_bf, coefficient_kl = glm_jj_ser(
            op, aux, offset, prior_variance, fs.response,
        )
    return mu, var, log_bf, coefficient_kl, nodes


@partial(jax.jit, static_argnames=("response", "jj"))
def _null_loglik_sum(response, offset, aux, jj):
    """`sum_i loglik_i(offset_i)` at b=0 (the jj kernel's fixed-tilt bound at the null
    tilt when `jj`). Jitted: eagerly the table smoothers' Clenshaw is ~150 small dispatches
    per call, once per SER update."""
    if jj:
        y, ov = aux if isinstance(aux, tuple) else (aux, 0.0)
        ov = jnp.asarray(ov)
        xi0 = jnp.sqrt(jnp.maximum(offset**2 + ov, 1e-12))
        return jnp.sum(response.terms(offset, (y, ov, xi0))[0])
    return jnp.sum(response.terms(offset, aux)[0])


def _null_log_marginal(fs, aux, offset):
    """The SER's b=0 null log marginal on the KERNEL'S OWN scale -- the reference
    feature_log_bf is measured against, stored so the absolute marginal is
    recoverable and cross-kernel comparable. Feature-independent (one scalar per
    SER). Recomputed here (cheap: one terms pass, or a scalar Newton when profiled)
    rather than threaded out of every kernel; matches exactly the baseline each
    kernel subtracts internally:
      profiled -> the profiled null (b0 maximized at b=0), _profile_null;
      jj       -> the b=0 fixed-tilt bound (xi0^2 = offset^2 + ov);
      else     -> the b=0 loglik summed over all rows (smoothed at variance ov).
    For the row-parameterized schemes (globaljj / irls) this is the null under the
    parameter tuned at the FULL predictor -- the kernel's baseline, not an honest null
    score; `_fit_effect` re-scores it (`_null_row_param_solve`)."""
    response = fs.response
    offset = jnp.asarray(offset)
    if fs.intercept == "profiled":
        return float(_profile_null(response, offset, aux)[1])
    return float(_null_loglik_sum(response, offset, aux, fs.kernel == "jj"))


def _row_param_retuned(fs):
    """Is this fit's row parameter (JJFixed tilt / TaylorFixed anchor) engine-tuned at the
    full predictor -- globaljj / irls, shared or profiled? Those need the null scored under
    a parameter re-tuned AT the null. Not the jj kernel (its own per-entry tilt, null at xi0
    already) and not intercept="null" (the parameter is frozen at the null by construction)."""
    smoother = getattr(fs.response, "smoother", None)
    return (
        smoother is not None
        and smoother.takes_row_param
        and fs.kernel != "jj"
        and fs.intercept != "null"
    )


@partial(jax.jit, static_argnames=("response", "profiled", "n_iter"))
def _null_row_param_solve(mean, ov, y, base, response, profiled, n_iter=200, tol=1e-10):
    """The b = 0 operating point of a row-parameterized scheme, and the null scored there.

    The scheme's per-row parameter (JJFixed: the tilt xi; TaylorFixed: the anchor zhat) is
    tuned at the null predictor `mean + base (+ c0)`, where `c0` is the profiled null
    intercept when `profiled` (the per-candidate b0_j lives inside the kernel, so the
    feature-independent null intercept is the shared operating point) and 0 otherwise.
    `c0` and the parameter it defines are alternated to convergence: one Newton step on
    the (quadratic-in-c) scheme at the current parameter, then re-tune. Returns
    `(c0, param, ll0)` with `ll0 = sum_i terms(mean_i + base_i + c0)` under `param` -- the
    scheme's null value with its parameter TIGHT at the null (JJ: a bound tight at xi;
    Taylor: the expansion exact at its anchor)."""
    smoother = response.smoother
    mean, ov, base = jnp.asarray(mean), jnp.asarray(ov), jnp.asarray(base)
    y = jax.tree_util.tree_map(jnp.asarray, y)  # observation leaf: y, or (y, n_trials)

    def tune(c):
        return smoother.row_param(mean, ov, base + c, family=response.base)

    if profiled:
        def body(s):
            c, _, it = s
            _, g, w = response.terms(mean + base + c, (y, ov, tune(c)))
            step = jnp.clip(jnp.sum(g) / jnp.maximum(jnp.sum(w), 1e-8), -4.0, 4.0)
            return c + step, jnp.abs(step), it + 1

        c0, _, _ = jax.lax.while_loop(
            lambda s: (s[2] < n_iter) & (s[1] > tol), body, (jnp.zeros(()), jnp.inf, 0)
        )
    else:
        c0 = jnp.zeros(())
    param = tune(c0)
    ll0 = jnp.sum(response.terms(mean + base + c0, (y, ov, param))[0])
    return c0, param, ll0


def _fit_effect(data, fs, aux, offset, prior_variance, order):
    # The kernel returns feature_log_bf relative to the b=0 null at `offset`; pair it
    # with that null's marginal so the state stores the absolute per-feature marginal
    # (comparable across kernels). alpha only needs the relative BF (shift-invariant).
    raw = _fit_effect_raw(data, fs, aux, offset, prior_variance, order)
    return _finish_effect(fs, aux, offset, prior_variance, raw)


def _finish_effect(fs, aux, offset, prior_variance, raw):
    """`_fit_effect` from the kernel's raw output (`_fit_effect_raw`)."""
    mu, var, log_bf, coefficient_kl, nodes = raw
    null = _null_log_marginal(fs, aux, offset)
    if _row_param_retuned(fs):
        # `null` is the kernel's own baseline: the b=0 value under the row parameter tuned
        # at the FULL predictor -- tight at the alternative, so at the null the JJ bound is
        # loose (Taylor: far from its anchor) and every BF against it is inflated. Re-score
        # the null under the parameter tuned AT the null (profiled: at its own null
        # intercept) and shift log_bf by the feature-independent difference: alpha is
        # unchanged, feature_log_marginal stays the kernel's alternative value, and
        # feature_log_bf is the difference of two values each tight at its own point.
        y, ov = aux[0], aux[1]
        _, _, tight = _null_row_param_solve(
            offset, ov, y, 0.0, fs.response, fs.intercept == "profiled"
        )
        tight = float(tight)
        log_bf = log_bf + (null - tight)
        null = tight
    b_nodes, log_node_weight = nodes if nodes is not None else (None, None)
    return build_ser_state(
        mu, var, log_bf, coefficient_kl, prior_variance, null_log_marginal=null,
        b_nodes=b_nodes, log_node_weight=log_node_weight,
    )


def _freeze_null_intercept(data, state):
    """intercept="null": fit the shared intercept ONCE at the b = 0 null model (the
    message is zero at init, so estimate_intercept IS the null fit) and freeze it --
    the score-analysis intercept, the logistic analog of cox_poisson's
    baseline="null" (frozen Nelson-Aalen)."""
    if state.family_state.intercept != "null":
        return state
    # Alternate (retune row_param at the current null predictor <-> intercept
    # Newton). Row-tuned schemes (TaylorFixed/JJFixed) hold their parameter fixed
    # inside estimate_intercept, so a single pass gives the one-step estimator;
    # the alternation converges to the exact null MLE with the anchor/tilt at it
    # (for schemes without a row parameter the first pass already is exact).
    n = data.X.shape[0]
    mean_keys = ("intercept_value", "covariate_mean", "covariate_eta")
    var_keys = ("intercept_var", "nuisance_cov", "nuisance_var")
    m_prev = None
    for _ in range(300):  # MM (JJ) converges linearly; Taylor anchors are Newton-fast
        # mean-field self-exclusion during the null fit: the factor's own variance stays
        # out of the tilt/anchor tuning (as it does in estimate_intercept's ov), so the JJ
        # fixed point is the EXACT null MLE (tilt tight at b0); V is recorded only once
        # converged. With covariates the null fit is the joint (b0, gamma) null MLE.
        state = replace(state, family_state=_zero_nuisance_var(state.family_state, n))
        state = update_row_param_step(data, state)
        m, V = estimate_intercept(data, state)
        fields = _nuisance_fields(data, state.family_state, m, V)
        state = replace(state, family_state=replace(
            state.family_state, **{k: v for k, v in fields.items() if k in mean_keys}
        ))
        if m_prev is not None and float(jnp.max(jnp.abs(m - m_prev))) < 1e-10:
            break
        m_prev = m
    # a null intercept is a plugged-in point: its spread is recorded, no KL is charged.
    return replace(state, family_state=replace(
        state.family_state, **{k: v for k, v in fields.items() if k in var_keys}
    ))


def _init_nuisance(data, fs):
    """Seed the covariate block of the shared factor (gamma = 0, Z gamma = 0, zero spread)
    when `data.covariates` is set; a no-op otherwise or if already seeded."""
    Z = getattr(data, "covariates", None)
    if Z is None or _has_covariates(fs):
        return fs
    n, k = Z.shape
    return replace(
        fs, covariate_mean=jnp.zeros(k), covariate_eta=jnp.zeros(n), nuisance_var=jnp.zeros(n)
    )


def _check_covariates(data, fs):
    """Fixed covariates ride the SHARED intercept factor only."""
    Z = getattr(data, "covariates", None)
    if Z is None:
        return
    if fs.intercept == "profiled":
        raise ValueError(
            "covariates need a shared nuisance factor to live in, but intercept='profiled' "
            "profiles the intercept per feature inside the kernel (no shared factor). Use "
            "intercept='shared' (the default) with covariates."
        )
    if _cavi_mode(fs) == "q1":
        raise NotImplementedError(
            "covariates are implemented for the Gaussian shared factor (plug-in and exact "
            "Q2 CAVI: cf_cavi / compress_cavi / localjj / ...), not for the free-form Q1 "
            "intercept (variational_family='unconstrained' with offset_integration="
            "'compress_selfnorm'/'cf'): the self-normalized fold has no per-row "
            "offset-variance seam."
        )
    if isinstance(getattr(fs.response, "smoother", None), SampledOffset):
        raise NotImplementedError(
            "offset_integration='sampled' does not support fixed covariates yet (the joint "
            "(b0, gamma) factor's draw is not a scalar per sample)."
        )
    W, _ = _nuisance_design(data, fs)
    if int(jnp.linalg.matrix_rank(W)) < W.shape[1]:
        raise ValueError(
            "covariates are rank deficient (collinear among themselves or with the "
            "intercept column -- e.g. a constant column while the intercept is estimated). "
            "Drop the redundant column; the intercept is fit by the model."
        )


def _init_random_intercept(fs, n):
    """Seed the random intercept's per-row Gaussian factor to q = (mean 0, variance 0) -- the
    prior mean with no spread yet; the first `estimate_random_intercept_step` (before_sweep)
    fills it in. No-op if the random intercept is off or already seeded."""
    if not getattr(fs, "random_intercept", False) or fs.random_intercept_mean is not None:
        return fs
    return replace(fs, random_intercept_mean=jnp.zeros(n), random_intercept_var=jnp.zeros(n))


def _init_covariate_blocks(fs, n):
    """Seed each covariate block's factor at its prior mean (no spread yet; the first
    `estimate_covariate_blocks_step` fills it in) and check the designs."""
    blocks = tuple(getattr(fs, "covariate_blocks", ()))
    if not blocks:
        return fs
    if getattr(fs, "random_intercept", False):
        raise NotImplementedError(
            "covariate_blocks with random_intercept is not supported yet (the random "
            "intercept's update does not see the blocks)."
        )
    names = [b.name for b in blocks]
    if len(set(names)) != len(names):
        raise ValueError(f"covariate block names must be unique; got {names}.")
    seeded = []
    for b in blocks:
        Z = jnp.asarray(b.Z, dtype=jnp.float64)
        if Z.ndim != 2 or Z.shape[0] != n:
            raise ValueError(f"covariate block {b.name!r}: Z must be (n={n}, k); got {Z.shape}.")
        if b.mean is None:
            b = replace(b, Z=Z, mean=jnp.zeros(Z.shape[1]), eta=jnp.zeros(n),
                        row_var=jnp.zeros(n))
        seeded.append(b)
    return replace(fs, covariate_blocks=tuple(seeded))


def initialize_state(data, L=1, response: ResponseModel = Bernoulli(), family_state_kwargs=None,
                     prior_variance=1.0):
    from .linear import _empty_effect
    p = data.X.shape[1]
    n = data.X.shape[0]
    kw = {"response": response, **({} if family_state_kwargs is None else dict(family_state_kwargs))}
    _check_trials(data, response)
    fs = _init_nuisance(
        data, _init_covariate_blocks(_init_random_intercept(GLMFamilyState(**kw), n), n)
    )
    fs = _nb_link_shift(data, fs)
    _check_covariates(data, fs)
    state = GIBSSState(
        single_effects=[_empty_effect(p, prior_variance) for _ in range(L)],
        total_message=Message(jnp.zeros(n), jnp.zeros(n)),
        family_state=fs,
    )
    return _freeze_null_intercept(data, state)


def initialize_state_mean_message(data, L=1, response: ResponseModel = Bernoulli(), family_state_kwargs=None,
                                  prior_variance=1.0):
    """Mean-only variant: the state carries a `MeanMessage`, whose add/subtract DROP
    the incoming variance, so `total_message.var` is identically zero and every
    `Smoothed` scheme sees ov = 0 -- the working model of A itself, no offset
    integration. E.g. `Smoothed(Bernoulli(), TaylorFixed())` here is the pure IRLS
    working model (the gIBSS-style fixed-offset global expansion); GH/Taylor collapse
    to the unwrapped base family. Mirrors the message-type convention of the older
    modules (irls/localjj/globaljj/logistic_localtaylor)."""
    from .linear import _empty_effect
    p = data.X.shape[1]
    n = data.X.shape[0]
    kw = {"response": response, **({} if family_state_kwargs is None else dict(family_state_kwargs))}
    _check_trials(data, response)
    fs = _init_nuisance(
        data, _init_covariate_blocks(_init_random_intercept(GLMFamilyState(**kw), n), n)
    )
    fs = _nb_link_shift(data, fs)
    _check_covariates(data, fs)
    state = GIBSSState(
        single_effects=[_empty_effect(p, prior_variance) for _ in range(L)],
        total_message=MeanMessage(jnp.zeros(n)),
        family_state=fs,
    )
    return _freeze_null_intercept(data, state)


def _clip_step(W, step, limit=4.0):
    """Damp a Newton step on the nuisance factor so the linear predictor moves by at most
    `limit` on any row (max_i |w_i' step| <= limit). For the ones column this is the scalar
    clip to [-limit, limit] the intercept solves always used; for a covariate block it
    scales the whole step (keeping the Newton direction) rather than clipping coordinates,
    so an unscaled covariate with a large coefficient is not throttled per coordinate."""
    amax = jnp.max(jnp.abs(W @ step))
    return step * jnp.where(amax > limit, limit / amax, 1.0)


def _nuisance_hessian(W, w, inv_tau):
    """W' diag(w) W + I/tau, plus the 1e-8 ridge that is the matrix form of the scalar
    solves' precision floor."""
    return (W * w[:, None]).T @ W + (inv_tau + 1e-8) * jnp.eye(W.shape[1])


@partial(jax.jit, static_argnames=("response", "n_iter", "tol"))
def _intercept_gaussian_solve(W, total_mean, aux_o, nodes, wts, inv_tau, m_init,
                              response, n_iter, tol):
    """Gaussian shared-factor CAVI Newton solve over the nuisance design `W = [1 | Z]`,
    hoisted under `@jax.jit` so the `while_loop` has a stable, shape-keyed compilation
    cache. `_intercept_gaussian` builds `aux_o` eagerly (the CF table needs a concrete
    ntau, so it cannot itself be jitted) and calls this once per sweep; as a bare eager
    `while_loop` closing over the per-sweep arrays it re-traced and re-compiled at the same
    shapes every sweep. Here the per-sweep-varying arrays (`total_mean`, `aux_o`,
    `inv_tau`, `m_init`) enter as traced arguments, so it compiles once per shape and then
    hits cache.

    Row i sees the factor only through the scalar w_i' (b0, gamma) ~ N(w_i' m, w_i' V w_i),
    so the expectation over q = N(m, V) is a one-dimensional GH integral per row with
    sd_i = sqrt(w_i' V w_i) (the intercept alone is the constant-sd case). Returns
    `(m, V)`: the (d,) mean solving the GH-averaged + prior score and the (d, d) covariance
    V = (W' diag(E w) W + I/tau)^-1. V is seeded at the unsmoothed Laplace covariance."""
    def smoothed(m, V):
        rv = jnp.sum((W @ V) * W, axis=1)  # (n,) w_i' V w_i
        sd = jnp.sqrt(2.0 * jnp.maximum(rv, 0.0))
        shft = (total_mean + W @ m)[None, :] + sd[None, :] * nodes[:, None]  # (order, n)
        _, g, w = response.terms(shft, aux_o)
        Wt = wts[:, None]
        return jnp.sum(Wt * g, 0), jnp.sum(Wt * w, 0)  # (n,)

    def body(s):
        m, V, _, it = s
        g, w = smoothed(m, V)
        H = _nuisance_hessian(W, w, inv_tau)
        step = _clip_step(W, jnp.linalg.solve(H, W.T @ g - inv_tau * m))
        return m + step, jnp.linalg.inv(H), jnp.max(jnp.abs(step)), it + 1

    d = W.shape[1]
    _, w0 = smoothed(m_init, jnp.zeros((d, d)))
    V0 = jnp.linalg.inv(_nuisance_hessian(W, w0, inv_tau))
    m, V, _, _ = jax.lax.while_loop(
        lambda s: (s[3] < n_iter) & (s[2] > tol),
        body,
        (m_init, V0, jnp.inf, 0),
    )
    return m, V


@partial(jax.jit, static_argnames=("ref", "base", "n_iter", "tol"))
def _spectral_factor_newton(W, total_mean, aux, inv_tau, m_init, ref, base, n_iter, tol):
    """Gaussian-VI ascent for a factor q = N(m, V) over the dense design W, row i seeing
    w_i' alpha ~ N(w_i' m, w_i' V w_i) next to the offset whose CF is `aux.phi`; the
    per-row expectations come from `cf_spectral.row_terms`.

    With H = W' diag(E w) W + diag(1/tau) and P = V^-1, each step is `P <- (1 - rho) P +
    rho H`, `m <- m + rho P^-1 grad`: a natural-gradient step on the ELBO, and at rho = 1
    the Newton step with V = H^-1. The undamped step is not an ascent method: where the
    factor is weakly identified, or the rows are not log-concave (the two-group and
    collapsed noisy rows), it can settle in a 2-cycle around the optimum or reach an
    indefinite H. So rho halves until P is positive definite and the ELBO does not fall,
    and stays halved once the steps alternate in sign without shrinking. Stops when the
    undamped step and H's relative distance from P are both below `tol`."""
    def at(m, V):
        rv = jnp.sum((W @ V) * W, axis=1)
        ll, g, w = row_terms(ref, aux, total_mean + W @ m, rv, base)
        _, logdet = jnp.linalg.slogdet(V)
        F = jnp.sum(ll) - 0.5 * (jnp.sum(jnp.diag(V) * inv_tau) + jnp.sum(m**2 * inv_tau)
                                 - logdet)
        return F, W.T @ g - inv_tau * m, _nuisance_hessian(W, w, inv_tau)

    def trial(m, P, grad, H, rho):
        Pn = (1.0 - rho) * P + rho * H
        L = jnp.linalg.cholesky(Pn)  # nan when not positive definite
        pd = jnp.all(jnp.isfinite(L))
        Pn = jnp.where(pd, Pn, P)
        V = jnp.linalg.inv(Pn)
        V = 0.5 * (V + V.T)
        mn = m + rho * _clip_step(W, V @ grad)
        F, gn, Hn = at(mn, V)
        ok = pd & jnp.isfinite(F) & jnp.all(jnp.isfinite(Hn)) & jnp.all(jnp.isfinite(gn))
        return mn, Pn, V, jnp.where(ok, F, -jnp.inf), gn, Hn

    def body(s):
        m, P, V, F, grad, H, rho, prev, _, it = s
        floor = F - 1e-12 * (1.0 + jnp.abs(F))  # roundoff in the ELBO is not a descent

        def halve(c):
            r = 0.5 * c[0]
            return r, trial(m, P, grad, H, r), c[2] + 1

        r, new, _ = jax.lax.while_loop(lambda c: (c[1][3] < floor) & (c[2] < 30), halve,
                                       (rho, trial(m, P, grad, H, rho), 0))
        up = new[3] >= floor
        mn, Pn, Vn, Fn, gn, Hn = jax.tree_util.tree_map(
            lambda a, b: jnp.where(up, a, b), new, (m, P, V, F, grad, H))
        move = W @ (mn - m)
        # alternating steps that do not shrink: the 2-cycle, damped from here on
        cyc = (jnp.sum(move * prev) < 0.0) & (jnp.sum(move**2) > 0.25 * jnp.sum(prev**2))
        # a step cut short by the ELBO alone may lengthen again
        rho = jnp.where(cyc, 0.5 * rho, jnp.where(r < rho, jnp.minimum(2.0 * r, rho), rho))
        gap = jnp.maximum(jnp.max(jnp.abs(Vn @ gn)),
                          jnp.max(jnp.abs(Hn - Pn)) / jnp.max(jnp.abs(Pn)))
        # no step length ascends: as far as the ELBO's roundoff lets the search go
        return mn, Pn, Vn, Fn, gn, Hn, rho, move, jnp.where(up, gap, 0.0), it + 1

    rv0 = jnp.zeros(W.shape[0])
    _, _, w0 = row_terms(ref, aux, total_mean + W @ m_init, rv0, base)
    P0 = _nuisance_hessian(W, jnp.abs(w0), inv_tau)  # |w|: positive definite for any row
    V0 = jnp.linalg.inv(P0)
    V0 = 0.5 * (V0 + V0.T)
    F0, g0, H0 = at(m_init, V0)
    out = jax.lax.while_loop(
        lambda s: (s[9] < n_iter) & (s[8] > tol), body,
        (m_init, P0, V0, F0, g0, H0, jnp.asarray(1.0, dtype=W.dtype), rv0,
         jnp.asarray(jnp.inf, dtype=W.dtype), 0))
    return out[0], out[2]


def _spectral_factor(data, state, W, inv_tau, m_init, total_mean, offset_var, y=None):
    """A Gaussian factor q = N(m, V) over the dense design W (the shared intercept, the
    intercept + covariates, a covariate block) under the spectral kernel: the offset is
    every single effect (their CF under the smoother's `offset_law`: the mixture product,
    its moment-matched Gaussian, or 1 at the point law) plus the homogeneous Gaussian
    `offset_var` (the other factors' spread; dropped under the point law). One CF
    implementation for every law and every factor, on the effects' grid ladder: climbs a
    rung while `row_terms_error` at the solution exceeds the smoother's `alias_tol`.
    `y` overrides the observation leaf (default `_response_aux(data)`; the two-group
    family passes its llr). Returns (m, V)."""
    fs = state.family_state
    sm, base = fs.response.smoother, fs.response.base
    effects = list(state.single_effects)
    others = [(e.alpha, e.mu, e.var) for e in effects]
    n = data.X.shape[0]
    y = _response_aux(data) if y is None else y
    W = jnp.asarray(W, dtype=jnp.float64)
    total_mean = jnp.broadcast_to(jnp.asarray(total_mean, dtype=jnp.float64), (n,))
    inv_tau = jnp.broadcast_to(jnp.asarray(inv_tau, dtype=jnp.float64), (W.shape[1],))
    m = jnp.asarray(m_init, dtype=jnp.float64)
    rv = jnp.zeros(n)
    ntau = None
    for _ in range(sm.max_refits + 1):
        aux = sm.build_spectral_aux(
            base, y, data.X, others, total_mean + W @ m, ones_design(n),
            (jnp.zeros(1), jnp.full(1, float(jnp.max(rv)))), offset_var=offset_var,
            colmean=getattr(data, "column_center", None), keys=list(range(len(effects))),
            ntau=ntau,
        )
        ref = sm.ref_for(base)
        m, V = _spectral_factor_newton(W, total_mean, aux, inv_tau, m, ref, base, 100, 1e-8)
        rv = jnp.sum((W @ V) * W, axis=1)
        err = row_terms_error(ref, aux, total_mean + W @ m, rv, base)
        ntau_now = aux.tau.shape[0]
        tol = max(sm.alias_tol, 8.0 * 2.2e-16 * ntau_now)
        if float(jnp.max(err)) <= tol:
            return m, V
        ntau = 2 * (ntau_now - 1) + 1
    raise RuntimeError(
        f"cf_spectral: the factor's frequency grid still aliases after {sm.max_refits} "
        f"refits (ntau={ntau_now}, max error {float(jnp.max(err)):.2e})."
    )


def _intercept_gaussian(data, state, order=15, n_iter=50, tol=1e-8):
    """Shared-factor strategy -- CAVI in Q2 (kernel='vi_gh'): (b0, gamma) as ONE Gaussian
    factor q = N(m, V) over the nuisance design W = [1 | Z] (the intercept alone: the
    unit-ones column), with a diffuse N(0, tau I) prior (tau = fs.intercept_prior_variance).
    Symmetric with the effect updates: the offset is ALL L effects' Gaussian mixture,
    integrated into the cumulant table (`_intercept_offset_aux`), and the factor is
    integrated by per-row GH over N(w_i' m, w_i' V w_i). Returns (m, V). The Newton solve
    itself lives in the jitted `_intercept_gaussian_solve` (stable compile cache)."""
    fs = state.family_state
    W, has_icpt = _nuisance_design(data, fs)
    inv_tau = 1.0 / fs.intercept_prior_variance  # diffuse Gaussian prior N(0, tau I)
    response = fs.response
    # offset mean s: effects' mean + glm_offset + the random intercept mean (m_i rides in eta);
    # the factor's own mean W m is added inside the solve.
    total_mean = jnp.asarray(state.total_message.mean) + fs.glm_offset + _ri_mean(fs)
    if isinstance(getattr(response, "smoother", None), CharFnSpectral):
        return _spectral_factor(
            data, state, W, inv_tau, _nuisance_init(fs, has_icpt), total_mean, _ri_var(state)
        )
    if isinstance(response, Smoothed):
        aux = _intercept_offset_aux(data, state)  # table over ALL effects (obar=0)
    else:
        # plug-in Q2 (a plain base, gibss_gaussian): the effects enter at their means,
        # already in total_mean; the factor q(b0) is still integrated by GH over b0
        aux = _response_aux(data)
    nodes_np, logw_np = _gh_rule(order)
    nodes = jnp.asarray(nodes_np)
    wts = jnp.exp(jnp.asarray(logw_np)) / jnp.sqrt(jnp.pi)  # GH weights, sum to 1
    aux_o = jax.tree_util.tree_map(lambda a: a[None, ...], aux)  # open GH-node axis
    return _intercept_gaussian_solve(
        W, total_mean, aux_o, nodes, wts, jnp.asarray(inv_tau),
        _nuisance_init(fs, has_icpt), response, n_iter, tol,
    )


@partial(jax.jit, static_argnames=("response", "n_iter", "tol"))
def _intercept_vi_solve(W, total_mean, aux, inv_tau, m_init, response, n_iter, tol):
    """Gaussian-VI Newton solve for the shared factor q = N(m, V) over `W = [1 | Z]` under
    a single-Gaussian scheme, the "vi" kernel's merge applied to the factor: row i sees
    w_i' (b0, gamma) ~ N(w_i' m, w_i' V w_i), independent of the offset N(0, ov_i), so the
    expectation is the scheme itself at variance `w_i' V w_i + ov_i` (no quadrature over
    the factor). Newton on m against the smoothed score plus the prior; V = (W' diag(E w)
    W + I/tau)^-1 (Price). `aux = (y, ov)`; ov = 0 under the point law. Returns (m, V)."""
    y, ov = aux

    def smoothed(m, V):
        rv = jnp.sum((W @ V) * W, axis=1)  # (n,) w_i' V w_i
        _, g, w = response.terms(total_mean + W @ m, (y, rv + ov))
        return g, w

    def body(s):
        m, V, _, it = s
        g, w = smoothed(m, V)
        H = _nuisance_hessian(W, w, inv_tau)
        step = _clip_step(W, jnp.linalg.solve(H, W.T @ g - inv_tau * m))
        return m + step, jnp.linalg.inv(H), jnp.max(jnp.abs(step)), it + 1

    d = W.shape[1]
    _, w0 = smoothed(m_init, jnp.zeros((d, d)))
    V0 = jnp.linalg.inv(_nuisance_hessian(W, w0, inv_tau))
    m, V, _, _ = jax.lax.while_loop(
        lambda s: (s[3] < n_iter) & (s[2] > tol), body, (m_init, V0, jnp.inf, 0)
    )
    return m, V


def _intercept_vi(data, state, n_iter=50, tol=1e-8):
    """Shared-factor strategy of the "vi" kernel: Gaussian VI for q(b0, gamma) = N(m, V)
    under the fit's offset law, as the effects are solved. The offset is every effect plus
    the random intercept, at N(mean, ov) under offset_law="gaussian" and at its mean
    (ov = 0, the mean-only message) under "point"; the factor's own spread is integrated
    in both, merged with the offset into one Gaussian. Returns (m, V)."""
    fs = state.family_state
    W, has_icpt = _nuisance_design(data, fs)
    inv_tau = 1.0 / fs.intercept_prior_variance
    total_mean = jnp.asarray(state.total_message.mean) + fs.glm_offset + _ri_mean(fs)
    y, ov = _aux(data, state, include_intercept_var=False)
    return _intercept_vi_solve(
        W, total_mean, (y, jnp.asarray(ov)), jnp.asarray(inv_tau),
        _nuisance_init(fs, has_icpt), fs.response, n_iter, tol,
    )


def _vi_merged_intercept(fs):
    """Does the shared factor take the "vi" kernel's merged Gaussian-VI update? Yes for a
    single-Gaussian scheme (GH, the logistic mixtures, Taylor, MacKay, LogNormal), whose
    terms read `(y, variance)`; the JJ bound and the Poisson-Gamma augmentation keep their
    own intercept routes."""
    sm = getattr(fs.response, "smoother", None)
    return (
        fs.kernel == "vi"
        and sm is not None
        and not sm.takes_row_param
        and not isinstance(sm, (JJEnvelope, PoissonGamma))
    )


def _intercept_point(data, state):
    """Shared-factor strategy -- plug-in point/Laplace (classic gIBSS), kernel-agnostic.
    Concave MAP Newton for (b0, gamma) over the nuisance design W = [1 | Z] on the
    aggregate-message-integrated cumulant (max_m sum_i loglik_i(mean_i + w_i' m) + log
    N(m; 0, tau I)); V = (W' diag(w) W + I/tau)^-1 is the Laplace covariance of the factor
    q = N(m, V). The diffuse prior (tau = fs.intercept_prior_variance) is applied ONLY to
    the shared variational factor; the "null" score fit and non-GLM callers (linear / cox /
    legacy family_states, which lack the field) stay FLAT (inv_tau=0) -- so the null MLE is
    preserved exactly. Expectations use the EFFECTS' variance only (mean-field: own factor
    excluded from ov). Under the jj kernel the tilt is re-tuned each iterate (xi^2 = eta^2 +
    ov). Returns (m, V); the intercept alone is the d = 1 case."""
    fs = state.family_state
    W, has_icpt = _nuisance_design(data, fs)
    _tau = getattr(fs, "intercept_prior_variance", None)
    inv_tau = (1.0 / _tau) if (_tau is not None and fs.intercept == "shared") else 0.0
    response = fs.response
    # The CAVI table smoothers (CharFnOffset/Compress) consume a 7-tuple offset table, not
    # (y, ov). This strategy is only reached for them via the null-score freeze
    # (intercept="null"): the effects are empty at b=0, so the offset-integrated cumulant
    # IS the base -- fit the null intercept on the base response with plain y.
    if isinstance(response, Smoothed) and isinstance(
        response.smoother, (CharFnOffset, Compress, PoissonLogNormalOffset, SampledOffset)
    ):
        response = response.base
        aux = _response_aux(data)
    else:
        aux = _aux(data, state, include_intercept_var=False)
    total_mean = jnp.asarray(state.total_message.mean) + fs.glm_offset + _ri_mean(fs)
    return _intercept_point_solve(
        W, total_mean, aux, jnp.asarray(inv_tau), _nuisance_init(fs, has_icpt),
        response, fs.kernel == "jj",
    )


@partial(jax.jit, static_argnames=("response", "jj", "n_iter"))
def _intercept_point_solve(
    W, total_mean, aux, inv_tau, m_init, response, jj, n_iter=50, tol=1e-10
):
    """The point shared-factor Newton solve of `_intercept_point`, hoisted under `@jax.jit`
    (like `_intercept_gaussian_solve`): as a bare eager `while_loop` closing over the
    per-sweep arrays it re-traced and re-compiled at the same shapes before EVERY effect
    update -- the dominant cost of a plug-in (gIBSS) sweep at moderate n. Stops at
    `n_iter` or once a step is below `tol` (it runs before every effect update, warm from
    the previous m, so it usually needs a few steps, not the full budget). Returns
    `(m, V)` over the nuisance design `W = [1 | Z]`."""
    def terms_at(m):
        eta = total_mean + W @ m
        if jj:
            y, ov = aux
            xi = jnp.sqrt(eta**2 + ov)
            return response.terms(eta, (y, ov, xi))
        return response.terms(eta, aux)

    def body(s):
        m, _, it = s
        _, g, w = terms_at(m)
        H = _nuisance_hessian(W, w, inv_tau)
        step = _clip_step(W, jnp.linalg.solve(H, W.T @ g - inv_tau * m))
        return m + step, jnp.max(jnp.abs(step)), it + 1

    m, _, _ = jax.lax.while_loop(
        lambda s: (s[2] < n_iter) & (s[1] > tol), body, (m_init, jnp.inf, 0)
    )
    V = jnp.linalg.inv(_nuisance_hessian(W, terms_at(m)[2], inv_tau))
    return m, V


def estimate_intercept(data, state):
    """The shared, cross-module nuisance factor: the plug-in point/Laplace strategy
    (`_intercept_point`). Used by globaljj and the null-score fit; kernel-agnostic and
    CAVI-agnostic by design. The exact-CAVI factors (Gaussian / free-form) are internal and
    dispatched by `estimate_intercept_step`. Returns (m, V) over W = [1 | Z]; without
    covariates m = (b0,) and V = ((v0,),)."""
    return _intercept_point(data, state)


def _intercept_freeform(data, state, order=15):
    """Intercept strategy -- CAVI in Q1 (CompressSelfNorm): b0's FULL free-form posterior,
    a one-feature SER on the all-ones column with the shared diffuse prior N(0, tau)
    (tau = fs.intercept_prior_variance) fit against the self-normalized fold of ALL effects
    (no leave-one-out, intercept omitted), so the cumulant at b0 is E_effects[A(b0 + Sum_l X
    b_l)]. Returns (m0, v0, b0_nodes, logW0, coefficient_kl): the posterior mean/variance,
    the raw quadrature nodes and their log-unnormalized weights (each (order,)) which ride
    into the offset fold as the intercept's additive effect, and the coefficient KL
    KL(q(b0) || N(0, tau)). With zero fitted effects the fold reduces to the base cumulant
    (== the plug-in fit)."""
    fs = state.family_state
    base = fs.response.base
    n = data.X.shape[0]
    # effects' MEAN rides in eta (the fold is re-centered to obar=0), matching
    # `_selfnorm_fold_aux`; b0 is integrated against the effects-integrated cumulant.
    offset = jnp.asarray(state.total_message.mean) + fs.glm_offset + _ri_mean(fs)  # effects + ri
    ones = DenseOperator(jnp.ones((n, 1)))
    fold_aux = _selfnorm_fold_aux(
        data, state, fs.response.smoother, base, _response_aux(data), n,
        state.single_effects, include_intercept=False,
        keys=list(range(len(state.single_effects))),
    )
    mu, var, _, coef_kl, b0_nodes, logW0 = glm_ser_nodes(
        ones, fold_aux, offset, fs.intercept_prior_variance, fs.response, order=order,
    )
    return float(mu[0]), float(var[0]), b0_nodes[:, 0], logW0[:, 0], float(coef_kl[0])


def _cavi_mode(fs):
    """The variational treatment the intercept AND the effects use: the single source of
    truth routed on by both `estimate_intercept_step` and `update_effect_index_step`.
      'q2'       -- Gaussian q, exact CAVI in Q2 (vi_gh + CharFnOffset/Compress table).
      'q2_plugin'-- Gaussian q, PLUG-IN Q2 (vi_gh on a plain base): the offset is the
                    other effects' MEAN (no table), so the effect aux is plain y; the
                    intercept is the Gaussian-VI factor q(b0) (its Q2 update), whose MEAN
                    is what the effects see.
      'q1'       -- free-form q, exact CAVI in Q1 (offset_integration='compress_selfnorm').
      'plugin'   -- everything else (gh / taylor / jj / none): classic point intercept
                    and the aggregate-message offset."""
    if fs.kernel == "vi_gh":
        smoother = fs.response.smoother if isinstance(fs.response, Smoothed) else None
        exact = (CharFnOffset, Compress, PoissonLogNormalOffset, SampledOffset)
        return "q2" if isinstance(smoother, exact) else "q2_plugin"
    if isinstance(
        getattr(fs.response, "smoother", None),
        (CompressSelfNorm, PoissonSelfNormOffset, CharFnSelfNorm),
    ):
        return "q1"
    return "plugin"


def _estimate_shared_intercept(data, state):
    """Compute the intercept factor q(b0) against the current effects and return the
    family_state update dict. Routed by the CAVI mode: free-form q(b0) in Q1, Gaussian
    N(m0, v0) in Q2, and the point/Laplace factor otherwise. Shared by the per-sweep shared
    intercept update (`estimate_intercept_step`) and the post-fit reference intercept for a
    profiled fit (`reference_intercept_step`) -- both want the same global b0 given the
    effects, so they route identically."""
    fs = state.family_state
    mode = _cavi_mode(fs)
    if mode == "q1":
        # keep b0's full (non-Gaussian) posterior: the value in eta is the posterior MEAN,
        # the nodes ride for the zero-mean fold as the intercept's additive effect. The KL
        # is the exact free-form coefficient KL against N(0, tau).
        m0, v0, b0n, lw0, kl = _intercept_freeform(data, state, order=fs.quadrature_order)
        return dict(intercept_value=m0, intercept_var=v0, intercept_kl=kl,
                    intercept_b_nodes=b0n, intercept_log_node_weight=lw0)
    # Gaussian q(b0, gamma) = N(m, V) over W = [1 | Z]: closed-form KL against N(0, tau I).
    # Inference in Q2 (exact or plug-in) owes the b0 component its Q2 update, the
    # Gaussian-VI factor; the point/Laplace strategy is for the non-variational routes.
    if mode == "q2" and isinstance(fs.response.smoother, SampledOffset):
        # the sampled kernel on the ones column; it advances the fit's PRNG key
        m, V, key = _intercept_sampled(data, state)
        return {**_nuisance_fields(data, fs, m, V), "offset_sample_key": key}
    if _vi_merged_intercept(fs):
        fit = _intercept_vi
    elif mode in ("q2", "q2_plugin"):
        fit = _intercept_gaussian
    else:
        fit = _intercept_point
    m, V = fit(data, state)
    return _nuisance_fields(data, fs, m, V)


def estimate_intercept_step(data, state):
    """Route the SHARED intercept to the strategy matching the effect family. (profiled: b0
    is per-feature inside the kernel and gets a post-hoc reference in `reference_intercept_step`;
    null: frozen since init -- neither refits here.)"""
    fs = state.family_state
    if fs.intercept != "shared" or not (fs.estimate_intercept or _has_covariates(fs)):
        return state
    return replace(state, family_state=replace(fs, **_estimate_shared_intercept(data, state)))


def reference_intercept_step(data, state):
    """after_fit hook: give a PROFILED fit a single global reference intercept q(b0)=N(m0, v0).

    A profiled fit decouples the intercept per feature INSIDE the kernel (a point profile b0_j,
    invariant to column shifts) -- ideal for inference, but it leaves no global intercept to
    report for predictions and no q(b0) for the Q2 ELBO to integrate (compute_elbo would plug
    in intercept_value = 0). This runs ONCE after convergence: it fits the same shared-intercept
    factor `estimate_intercept_step` would (routed by CAVI mode) against the CONVERGED effects
    and stores it. It never feeds back into the effect updates, so inference is byte-for-byte
    unchanged; the stored (value, var, kl) is both the reference intercept for prediction and
    the q(b0) the ELBO integrates.

    NOT gated on `estimate_intercept`: profiling ALWAYS estimates the intercept (per feature,
    inside the kernel), so the flag -- which only means "freeze the shared intercept at 0" --
    has no meaning for a profiled fit. A profiled fit therefore always carries a usable global
    intercept summary, regardless of `estimate_intercept`."""
    fs = state.family_state
    if fs.intercept != "profiled":
        return state
    return replace(state, family_state=replace(fs, **_estimate_shared_intercept(data, state)))


def _random_intercept_gaussian(data, state, order=15, n_iter=50, tol=1e-8):
    """Random-intercept update -- exact CAVI in Q2 (offset table). Update q(b0i)=N(m_i, v_i)
    for every row i independently: the per-row analogue of `_intercept_gaussian` with the
    final sum over rows removed. The offset is ALL L effects (folded into the cumulant table,
    obar=0) plus the shared intercept (mean in eta, variance in the table's offset_var), and
    each b0i is integrated by GH over its own N(m_i, v_i) against the per-row prior
    N(0, sigma^2). The random intercept's OWN v_i is excluded from the table (mean-field).
    Returns (m, v), each (n,)."""
    fs = state.family_state
    s2 = jnp.asarray(fs.random_intercept_prior_variance)  # scalar or per-row (n,)
    inv_s2 = 1.0 / s2
    response = fs.response
    effects = list(state.single_effects)
    aux = _build_offset_table(
        data, state, effects, _intercept_ov(state), keys=list(range(len(effects)))
    )
    # offset mean in eta: effects' mean + glm_offset + the SHARED intercept (own ri mean out)
    total_mean = jnp.asarray(state.total_message.mean) + fs.glm_offset + fs.intercept_value
    nodes_np, logw_np = _gh_rule(order)
    nodes = jnp.asarray(nodes_np)
    wts = jnp.exp(jnp.asarray(logw_np)) / jnp.sqrt(jnp.pi)  # GH weights, sum to 1
    aux_o = jax.tree_util.tree_map(lambda a: a[None, ...], aux)  # open GH-node axis
    n = data.X.shape[0]
    m0 = _ri_mean(fs)
    m0 = jnp.zeros(n) if jnp.ndim(m0) == 0 else jnp.asarray(m0)
    v0 = fs.random_intercept_var
    v0 = jnp.zeros(n) if v0 is None else jnp.asarray(v0)
    return _ri_gaussian_solve(total_mean, aux_o, nodes, wts, jnp.asarray(inv_s2), m0, v0,
                              jnp.asarray(tol), response, n_iter)


# The random-intercept solves are hoisted under `@jax.jit` (the response static), like
# `_intercept_point_solve`: as bare eager `while_loop`s closing over per-sweep arrays they
# re-traced and re-compiled at the same shapes on every call -- twice a sweep, ~0.6 s
# each, so a 10-sweep cf_cavi fit with a random intercept took 13 s instead of ~1 s.
@partial(jax.jit, static_argnames=("response", "n_iter"))
def _ri_gaussian_solve(total_mean, aux_o, nodes, wts, inv_s2, m0, v0, tol, response, n_iter):
    """Per-row Gaussian VI for q(b0i) = N(m_i, v_i) against `response` (the offset-table
    cumulant, or a plain base), GH over each row's own N(m_i, v_i)."""
    def body(s):
        m, v, _, it = s
        sd = jnp.sqrt(2.0 * jnp.maximum(v, 0.0))
        shft = (total_mean + m)[None, :] + sd[None, :] * nodes[:, None]  # (order, n)
        _, g, w = response.terms(shft, aux_o)
        g, w = jnp.sum(wts[:, None] * g, 0), jnp.sum(wts[:, None] * w, 0)
        prec = jnp.maximum(w + inv_s2, 1e-8)
        step = jnp.clip((g - inv_s2 * m) / prec, -4.0, 4.0)
        return m + step, 1.0 / prec, jnp.max(jnp.abs(step)), it + 1

    m, v, _, _ = jax.lax.while_loop(
        lambda s: (s[3] < n_iter) & (s[2] > tol), body, (m0, v0, jnp.inf, 0)
    )
    return m, v


def _random_intercept_smoothed(data, state, order=15, n_iter=50, tol=1e-8):
    """Random-intercept update -- offset smoothers (GH, Taylor, adjusted, the mixtures).
    Gaussian VI for every row i independently: q(b0i)=N(m_i, v_i) maximizes
    E_{b0i, o} log p(y_i | mu_i + b0i + o) - KL(q || N(0, sigma^2)) with the other factors'
    offset o ~ N(0, ov_i) (effects + shared intercept, the variance the effect kernels
    integrate; the random intercept's OWN v_i excluded, mean-field). b0i + o is Gaussian, so
    the expectation is one GH average of the BASE loglik over N(mu_i + m_i, ov_i + v_i).
    The Laplace point update would set m_i to the mode of a one-observation posterior and
    ignore ov_i: the effects then integrate over the wrong N(m_i, v_i), a per-row error that
    sums over rows (3 to 24 nats of log BF against cf_cavi at sigma^2 = 2 to 6, n = 500).
    Returns (m, v), each (n,)."""
    fs = state.family_state
    s2 = jnp.asarray(fs.random_intercept_prior_variance)  # scalar or per-row (n,)
    inv_s2 = 1.0 / s2
    base = fs.response.base
    y_o = jax.tree_util.tree_map(lambda a: jnp.asarray(a)[None, ...], _response_aux(data))
    mu = jnp.asarray(state.total_message.mean) + fs.glm_offset + fs.intercept_value
    ov = _offset_var(state, include_ri_var=False)
    nodes_np, logw_np = _gh_rule(order)
    nodes = jnp.asarray(nodes_np)[:, None]
    wts = (jnp.exp(jnp.asarray(logw_np)) / jnp.sqrt(jnp.pi))[:, None]  # sum to 1
    n = data.X.shape[0]
    m0 = _ri_mean(fs)
    m0 = jnp.zeros(n) if jnp.ndim(m0) == 0 else jnp.asarray(m0)
    v0 = fs.random_intercept_var
    v0 = jnp.broadcast_to(s2, (n,)) if v0 is None else jnp.asarray(v0)
    mu = jnp.broadcast_to(mu, (n,))
    ov = jnp.broadcast_to(jnp.asarray(ov, dtype=mu.dtype), (n,))
    return _ri_smoothed_solve(mu, ov, y_o, nodes, wts, jnp.asarray(inv_s2), m0, v0,
                              jnp.asarray(tol), base, n_iter)


@partial(jax.jit, static_argnames=("base", "n_iter"))
def _ri_smoothed_solve(mu, ov, y_o, nodes, wts, inv_s2, m0, v0, tol, base, n_iter):
    """Per-row Gaussian VI for q(b0i) against the base loglik averaged over
    N(mu_i + m_i, ov_i + v_i) (see `_random_intercept_smoothed`)."""
    def body(s):
        m, v, _, it = s
        shft = (mu + m)[None, :] + jnp.sqrt(2.0 * (ov + v))[None, :] * nodes  # (order, n)
        _, g, w = base.terms(shft, y_o)
        g, w = jnp.sum(wts * g, 0), jnp.sum(wts * w, 0)
        prec = jnp.maximum(w + inv_s2, 1e-8)
        step = jnp.clip((g - inv_s2 * m) / prec, -4.0, 4.0)
        return m + step, 1.0 / prec, jnp.max(jnp.abs(step)), it + 1

    m, v, _, _ = jax.lax.while_loop(
        lambda s: (s[3] < n_iter) & (s[2] > tol), body, (m0, v0, jnp.inf, 0)
    )
    return m, v


def _random_intercept_point(data, state, n_iter=50, tol=1e-8):
    """Random-intercept update -- plug-in / point (non-table modes). Per-row Laplace of
    q(b0i)=N(m_i, v_i) against the BASE likelihood at the plugged-in MEAN offset (all effects'
    mean + shared intercept + glm_offset): the other factors' spread is NOT integrated -- the
    same plug-in semantics under which the effects drop the offset variance. v_i is the
    per-row Laplace variance 1/(w_i + 1/sigma^2). Returns (m, v), each (n,)."""
    fs = state.family_state
    s2 = jnp.asarray(fs.random_intercept_prior_variance)  # scalar or per-row (n,)
    inv_s2 = 1.0 / s2
    base = fs.response.base if isinstance(fs.response, Smoothed) else fs.response
    y = _response_aux(data)
    offset = jnp.asarray(state.total_message.mean) + fs.glm_offset + fs.intercept_value

    n = data.X.shape[0]
    m0 = _ri_mean(fs)
    m0 = jnp.zeros(n) if jnp.ndim(m0) == 0 else jnp.asarray(m0)
    offset = jnp.broadcast_to(offset, (n,))
    return _ri_point_solve(offset, y, jnp.asarray(inv_s2), m0, jnp.asarray(tol), base, n_iter)


@partial(jax.jit, static_argnames=("base", "n_iter"))
def _ri_point_solve(offset, y, inv_s2, m0, tol, base, n_iter):
    """Per-row Laplace of q(b0i) at the plugged-in mean offset (see
    `_random_intercept_point`)."""
    def body(s):
        m, _, it = s
        _, g, w = base.terms(offset + m, y)
        prec = jnp.maximum(w + inv_s2, 1e-8)
        step = jnp.clip((g - inv_s2 * m) / prec, -4.0, 4.0)
        return m + step, jnp.max(jnp.abs(step)), it + 1

    m, _, _ = jax.lax.while_loop(
        lambda s: (s[2] < n_iter) & (s[1] > tol), body, (m0, jnp.inf, 0)
    )
    _, _, w = base.terms(offset + m, y)
    v = 1.0 / jnp.maximum(w + inv_s2, 1e-8)
    return m, v


def estimate_random_intercept_step(data, state):
    """Update the per-row random intercept q(b0i)=N(m_i, v_i), then (optionally) EM-update
    sigma^2 = mean_i(m_i^2 + v_i). Runs once per sweep (before_sweep). No-op unless the random
    intercept is enabled. Routed like the shared intercept on `_cavi_mode`: the exact Q2 table
    (Gaussian); Gaussian VI against the Gaussian-smoothed loglik when the effect kernels
    integrate the offset variance (offset smoothers); else the plug-in Laplace point. Dense
    and sparse (BCOO) both work (it never touches X); only free-form Q1 (compress_selfnorm)
    is unsupported -- it has no offset-variance seam."""
    fs = state.family_state
    if not getattr(fs, "random_intercept", False):
        return state
    mode = _cavi_mode(fs)
    if mode == "q1":
        raise NotImplementedError(
            "random_intercept is implemented for CAVI in Q2 (variational_family='gaussian': "
            "cf_cavi / compress_cavi / plug-in) and the plug-in paths, not for free-form "
            "Q1 (offset_integration='compress_selfnorm'). Folding a per-row Gaussian into "
            "the self-normalized node fold is a follow-up."
        )
    if mode == "q2":
        m, v = _random_intercept_gaussian(data, state, order=fs.quadrature_order)
    elif (
        mode == "plugin"
        and isinstance(fs.response, Smoothed)
        and not isinstance(state.total_message, MeanMessage)
    ):  # the effect kernels integrate the offset variance: so does q(b0i)
        m, v = _random_intercept_smoothed(data, state, order=fs.quadrature_order)
    else:  # plain base, q2_plugin or mean-only: point offset, no offset-variance integration
        m, v = _random_intercept_point(data, state)
    s2 = fs.random_intercept_prior_variance
    if fs.estimate_random_intercept_variance:
        if jnp.ndim(s2) != 0:
            raise ValueError(
                "estimate_random_intercept_variance=True estimates a single scalar sigma^2, "
                "but random_intercept_variance is a per-row vector (a KNOWN heteroskedastic "
                "prior var(b0i)=sigma^2_i). A per-row variance has one observation each and is "
                "not estimable -- keep estimate_random_intercept_variance=False with it."
            )
        s2 = float(jnp.mean(m**2 + v))  # EBNM (normal-means) M-step
    v = jnp.maximum(v, 1e-12)
    s2a = jnp.asarray(s2)  # scalar or per-row (n,); the KL sums the per-row factors either way
    kl = float(jnp.sum(0.5 * (v / s2a + m**2 / s2a - 1.0 + jnp.log(s2a / v))))
    return replace(
        state,
        family_state=replace(
            fs,
            random_intercept_mean=m,
            random_intercept_var=v,
            random_intercept_prior_variance=s2,
            random_intercept_kl=kl,
        ),
    )


def _fit_covariate_block(data, state, b, y=None):
    """Gaussian factor q(alpha_b) = N(m_b, V_b) for one covariate block given every other
    factor, by the strategy the fit's shared intercept uses (`_estimate_shared_intercept`),
    on the design Z_b:
      spectral kernel     -- `_spectral_factor` under the fit's offset law;
      exact Q2 (table)    -- Gaussian VI against the offset table of every effect;
      plug-in Q2          -- Gaussian VI at the other effects' mean;
      vi kernel (merged)  -- Gaussian VI with the offset N(mean, ov) ("gaussian") or its
                             mean ("point"), merged with the block's own spread;
      everything else     -- the point/Laplace solve of classic gIBSS (quad / jj kernels,
                             with or without an offset smoother such as GH).
    The offset mean is every other factor's mean (own block out); its variance, where the
    strategy integrates one, every other factor's (own block out, mean-field). `y`
    overrides the observation leaf (the spectral kernel only; the two-group family's
    llr). Returns (m, V)."""
    fs = state.family_state
    mode = _cavi_mode(fs)
    sm = getattr(fs.response, "smoother", None)
    if mode == "q1" or (mode == "q2" and isinstance(sm, SampledOffset)) or isinstance(
            sm, PoissonGamma):
        raise NotImplementedError(
            "covariate_blocks are not implemented for this fit's mode "
            f"({mode!r}, {type(sm).__name__}): Q1 free-form CAVI, the sampled kernels and "
            "the Poisson-Gamma augmentation have no Gaussian-factor route yet."
        )
    total_mean = (
        jnp.asarray(state.total_message.mean) + fs.glm_offset + _nuisance_mean(fs)
        + _ri_mean(fs, skip=b.name)
    )
    Z = jnp.asarray(b.Z, dtype=jnp.float64)
    inv_tau = jnp.broadcast_to(1.0 / jnp.asarray(b.prior_variance, dtype=Z.dtype), (Z.shape[1],))
    m0 = jnp.asarray(b.mean, dtype=Z.dtype)
    if isinstance(sm, CharFnSpectral):
        others_var = _intercept_ov(state) + _ri_var(state, skip=b.name)
        return _spectral_factor(data, state, Z, inv_tau, m0, total_mean, others_var, y=y)
    if y is not None:
        raise NotImplementedError("covariate_blocks with a custom observation leaf need the "
                                  "spectral kernel (CharFnSpectral).")
    if mode in ("q2", "q2_plugin"):
        if mode == "q2":
            others_var = _intercept_ov(state) + _ri_var(state, skip=b.name)
            effects = list(state.single_effects)
            aux = _build_offset_table(
                data, state, effects, others_var, keys=list(range(len(effects)))
            )
        else:
            aux = _response_aux(data)
        nodes_np, logw_np = _gh_rule(fs.quadrature_order)
        wts = jnp.exp(jnp.asarray(logw_np)) / jnp.sqrt(jnp.pi)
        aux_o = jax.tree_util.tree_map(lambda a: a[None, ...], aux)
        return _intercept_gaussian_solve(
            Z, total_mean, aux_o, jnp.asarray(nodes_np), wts, inv_tau, m0,
            fs.response, 50, 1e-8,
        )
    if _vi_merged_intercept(fs):
        yy, ov = _aux(data, state, skip_block=b.name)
        return _intercept_vi_solve(Z, total_mean, (yy, jnp.asarray(ov)), inv_tau, m0,
                                   fs.response, 50, 1e-8)
    response = fs.response
    if isinstance(response, Smoothed) and isinstance(
            sm, (CharFnOffset, Compress, PoissonLogNormalOffset)):
        response, aux = response.base, _response_aux(data)  # null-score freeze, as the intercept
    else:
        aux = _aux(data, state, skip_block=b.name)
    return _intercept_point_solve(Z, total_mean, aux, inv_tau, m0, response, fs.kernel == "jj")


def estimate_covariate_blocks_step(data, state, y=None):
    """Update every covariate block in turn (each sees the others' current factors), and
    the prior of the blocks that estimate it: one EM step after the solve, or the
    profile (`profile_block_variance`: the EM fixed point within this update, q re-solved
    per trial). Once per sweep (before_sweep). `y` overrides the observation leaf (see
    `_fit_covariate_block`)."""
    for i, b in enumerate(getattr(state.family_state, "covariate_blocks", ())):
        tau = b.prior_variance
        if b.estimate_prior_variance and b.prior_variance_method == "profile":
            def solve(t, warm, b=b):
                mean = b.mean if warm is None else warm[0]
                return _fit_covariate_block(
                    data, state, replace(b, prior_variance=t, mean=mean), y=y)

            hi = 1e4 if b.max_prior_variance is None else float(b.max_prior_variance)
            tau, m, V = profile_block_variance(solve, tau, b.k, hi=hi)
        else:
            m, V = _fit_covariate_block(data, state, b, y=y)
            if b.estimate_prior_variance:
                tau = block_prior_em(m, V, tau, b.max_prior_variance)
        Z = jnp.asarray(b.Z)
        nb = replace(
            b, mean=m, cov=V, eta=Z @ m, row_var=jnp.sum((Z @ V) * Z, axis=1),
            prior_variance=tau, kl=float(block_kl(m, V, tau)),
        )
        fs = state.family_state
        blocks = list(fs.covariate_blocks)
        blocks[i] = nb
        state = replace(state, family_state=replace(fs, covariate_blocks=tuple(blocks)))
    return state


def _tune_row_param(data, fs, mean, ov, null_mean=None):
    """The smoother's per-row parameter at predictor mean `mean` (+ the non-effect parts of
    eta: shared nuisance, fixed offset, random-intercept mean) and offset variance `ov`;
    profiled intercepts tune at the profiled null intercept. `null_mean` (the effects'
    mean WITHOUT the effect being updated) selects a two-point rule where the smoother has
    one (Adjusted)."""
    if fs.intercept == "profiled":
        _, param, _ = _null_row_param_solve(
            mean, ov, _response_aux(data), fs.glm_offset + _ri_mean(fs), fs.response, True
        )
    else:
        kw = {} if null_mean is None else {"null_mean": null_mean}
        param = fs.response.smoother.row_param(
            mean,
            ov,
            _nuisance_mean(fs) + fs.glm_offset + _ri_mean(fs),  # every non-effect part of eta
            family=fs.response.base,
            **kw,
        )
    return param


def update_row_param_loo_index_step(data, l, state):
    """Re-tune the row parameter for the effect about to be fitted at the moments its kernel
    sees: the full predictor mean (the leave-one-out message plus this effect's own, as in
    `update_row_param_step`) and the LEAVE-ONE-OUT variance. Runs after
    `subtract_message_index_step`. Only for smoothers whose parameter bakes the offset
    variance in (`Smoother.loo_variance`; Adjusted tunes (delta, nu, kappa, C) against
    E_o A^(k)(z + o) under o ~ N(0, ov)). For those the full-message value from
    `update_row_param_step` (which the intercept step consumes) would carry this effect's
    own variance into ov, a per-row value bias that sums over rows (about a nat at n = 400
    on a lead effect)."""
    fs = state.family_state
    smoother = getattr(fs.response, "smoother", None)
    if (
        fs.kernel == "jj"
        or not isinstance(fs.response, Smoothed)
        or not smoother.takes_row_param
        or not smoother.loo_variance
    ):
        return state
    effect = state.single_effects[l]
    msg = getattr(effect, "cached_message", None)
    if msg is None:
        msg = effect.message(data)
    loo = jnp.asarray(state.total_message.mean)
    param = _tune_row_param(data, fs, loo + jnp.asarray(msg.mean), _offset_var(state), null_mean=loo)
    return replace(state, family_state=replace(fs, row_param=param))


def update_row_param_step(data, state):
    """Refresh the smoother's per-row engine-tuned parameter from the FULL message
    (all effects) + intercept, before each effect update. JJFixed: the globaljj tilt
    xi = sqrt(E[eta]^2 + V[eta]); TaylorFixed: the working-model anchor zhat (the
    current predictor for anchor="update" = IRLS, the intercept-only null for
    anchor="null" = score mode). No-op for schemes without a row parameter, and
    under kernel="jj" (which tunes its own per-entry tilt from the b-posterior).

    intercept="profiled": the per-candidate intercept b0_j lives INSIDE the kernel and no
    shared intercept is estimated, so the shared parameter is tuned at the
    feature-independent operating point of the full predictor: message + the profiled
    NULL intercept c0 (`_null_row_param_solve`). Tuning at the bare message (intercept 0)
    put the tilt / anchor at the wrong point whenever the intercept is far from 0 (an
    intercept of -3 tuned the JJ tilt at |eta| ~ 0.3 instead of ~3, halving the
    posterior mean and quartering the evidence)."""
    fs = state.family_state
    if (
        fs.kernel == "jj"
        or not isinstance(fs.response, Smoothed)
        or not fs.response.smoother.takes_row_param
    ):
        return state
    mean = jnp.asarray(state.total_message.mean)
    # message variance + intercept variance. A `loo_variance` smoother bakes ov into the
    # parameter, and this full-message value's only consumer is the intercept step, whose
    # own aux excludes the intercept's variance (mean-field self-exclusion): match it. The
    # effect kernels get their own re-tune (update_row_param_loo_index_step).
    smoother = fs.response.smoother
    ov = _offset_var(state, include_intercept_var=not smoother.loo_variance)
    param = _tune_row_param(data, fs, mean, ov)
    return replace(state, family_state=replace(fs, row_param=param))


def _effect_offset(fs, state):
    """The fixed offset an effect update sees: LOO message mean + glm_offset, plus
    the shared intercept on the non-profiled kernels, plus the random intercept mean m_i
    (a per-row offset, always in eta when the random intercept is on)."""
    base = fs.glm_offset if fs.intercept == "profiled" else fs.glm_offset + _nuisance_mean(fs)
    return base + _ri_mean(fs) + state.total_message.mean


# GH order for integrating a Gaussian POINT intercept q(b0)=N(m0, v0) in the self-normalized
# fold (no free-form nodes of its own). 32 makes the fold match a direct N(m0, v0) integral
# to ~1e-13 for the smooth logistic cumulant; it runs once, only when SCORING such a state.
_B0_POINT_GH_ORDER = 32


def _selfnorm_fold_aux(data, state, comp, base, y, n, others, include_intercept=True,
                       keys=None):
    """Self-normalized (`CompressSelfNorm`) offset aux: fold a list of effects -- and,
    when `include_intercept`, the shared intercept -- against their TRUE, non-Gaussian
    posteriors via raw quadrature `(b_nodes, logW)`, not Gaussian moments. Effects carry
    their quad nodes as (order, p) (transposed to the fold's (p, Q)); unfit/empty effects
    (no nodes) contribute 0 and are skipped. The intercept is one more ADDITIVE effect
    (all-ones column) whose zero-mean residual (nodes - posterior mean, the mean kept in
    eta) seeds the fold. Re-centers to obar=0 like the Gaussian path (the offset mean lives
    in eta).

    Used two ways: for an EFFECT update `others` is the leave-one-out list and the
    intercept is folded in (`include_intercept=True`); for the INTERCEPT update `others`
    is ALL fitted effects and the intercept is omitted (`include_intercept=False`), so the
    fold is the effects-integrated cumulant the intercept's exact-CAVI factor integrates."""
    fs = state.family_state
    # Guard: a FITTED effect must carry quad nodes for the self-normalized fold. An
    # unfit/empty effect legitimately has b_nodes=None (it contributes 0 and is
    # dropped), and is identified by kl=inf (the `_empty_effect` sentinel; a fitted
    # effect has finite kl). A fitted effect with no nodes would be SILENTLY dropped
    # here, folding a zero offset and producing a wrong fit -- e.g. before profiled
    # kernels exposed their nodes. Fail loudly instead.
    for e in others:
        if e.b_nodes is None and math.isfinite(float(e.kl)):
            raise ValueError(
                "the self-normalized offset fold requires per-feature quad nodes on every "
                "fitted effect, but a fitted effect (finite kl) has b_nodes=None. This "
                "kernel/intercept combination does not expose quadrature nodes; the fold "
                "would silently use a zero offset. Use kernel='quad'."
            )
    keys = [None] * len(others) if keys is None else list(keys)
    fitted = [(e, k) for e, k in zip(others, keys) if e.b_nodes is not None]  # skip unfit
    others = [e for e, _ in fitted]
    keys = [k for _, k in fitted]
    # intercept as an additive non-Gaussian effect (zero-mean; mean is intercept_value).
    # A shared intercept is folded whether it carries its own free-form quad nodes (Q1 CAVI)
    # or is a Gaussian POINT q(b0)=N(m0, v0) with no nodes (a plug-in gIBSS state being
    # scored): the point case synthesizes Gauss-Hermite nodes for N(m0, v0) below, so its
    # spread is integrated (to GH accuracy) exactly like the free-form case and like the Q2
    # offset_var / analytic-Poisson paths. Dropping it would lose the O(1)-in-n Jensen term
    # (0.5 v0 sum_i A''(eta_i)) while the intercept KL is still charged -- a ~0.5-nat ELBO
    # inflation. During fitting a shared intercept always has nodes (Q1 CAVI sets them), so
    # the synthesized-node branch only runs when scoring a point-intercept state.
    if include_intercept and _has_covariates(fs):
        raise NotImplementedError(
            "the self-normalized (Q1) offset fold folds the shared intercept as a single "
            "all-ones effect; a covariate block (per-row variance w_i' V w_i) has no seam "
            "here yet."
        )
    have_icpt = (
        include_intercept
        and not isinstance(state.total_message, MeanMessage)
        and fs.intercept == "shared"
        and float(fs.intercept_var) > 0.0
    )
    icpt_nodes = icpt_logw = None
    if have_icpt:
        if fs.intercept_b_nodes is not None:  # free-form q(b0): its own raw quad nodes
            icpt_nodes = jnp.asarray(fs.intercept_b_nodes)
            icpt_logw = jnp.asarray(fs.intercept_log_node_weight)
        else:  # Gaussian point q(b0)=N(m0, v0): synthesize GH nodes (self-normalized fold,
            # so the log-weight normalization constant drops out).
            u, logw = _gh_rule(_B0_POINT_GH_ORDER)
            icpt_nodes = float(fs.intercept_value) + math.sqrt(
                2.0 * float(fs.intercept_var)
            ) * jnp.asarray(u)
            icpt_logw = jnp.asarray(logw)

    if isinstance(comp, PoissonSelfNormOffset):
        # Analytic Poisson fold: (y, logkappa) via the closed-form node-weighted MGF -- no
        # Chebyshev table. `logkappa` centers each node law internally (mean lives in eta),
        # so the RAW intercept nodes ride as the `intercept=` term (not the centered `bc`).
        node_effects = [
            (jnp.asarray(e.b_nodes).T, jnp.asarray(e.log_node_weight).T) for e in others
        ]
        icpt = (icpt_nodes, icpt_logw) if have_icpt else None
        # memo validity keys: the effect's STORED node arrays (the .T views are fresh).
        refs = [(e.b_nodes, e.log_node_weight) for e in others]
        if is_bcoo(data.X):
            # centered sparse: an off-support entry contributes the per-feature node MGF at
            # -c_j (not a constant), folded via the baseline+support split (colmean).
            cbar = getattr(data, "column_center", None)
            return comp.build_aux_sparse(
                base, y, data.X, node_effects, intercept=icpt, colmean=cbar, keys=keys,
                refs=refs,
            )
        return comp.build_aux(
            base, y, jnp.asarray(data.X), node_effects, intercept=icpt, keys=keys, refs=refs
        )

    if have_icpt:
        bc = icpt_nodes - float(fs.intercept_value)  # centered (order,)
        lw0 = icpt_logw
        iv = float(fs.intercept_var)

    if isinstance(comp, CharFnSelfNorm):
        # CF product over the node laws (exact w.r.t. the same node measure the peel
        # folds); the intercept is one more row-independent factor on its centered nodes.
        # `keys` (effect slots) drive the per-fit factor memo. Table is already at obar=0.
        icpt = (bc, lw0) if have_icpt else None
        # memo validity keys: the effect's STORED node arrays (the .T views below are
        # fresh objects every call and would never hit).
        refs = [(e.b_nodes, e.log_node_weight) for e in others]
        if is_bcoo(data.X):
            effects = [(e.b_nodes.T, e.log_node_weight.T) for e in others]
            return comp.build_aux_nodes_sparse(
                base, y, data.X, effects, intercept=icpt,
                colmean=getattr(data, "column_center", None), keys=keys, refs=refs,
            )
        Xd = jnp.asarray(data.X)
        effects = [(Xd, e.b_nodes.T, e.log_node_weight.T) for e in others]
        return comp.build_aux_nodes(base, y, effects, intercept=icpt, keys=keys, refs=refs)

    if is_bcoo(data.X):
        effects = [(e.b_nodes.T, e.log_node_weight.T) for e in others]
        init = None
        if have_icpt:
            # the shared intercept is the (uncentered) all-ones effect, so its seed is
            # built the same way whether or not the X-design is centered.
            init = comp.build_selfnorm_init(
                base, y, jnp.ones((n, 1)), bc[None, :], lw0[None, :], iv
            )
        center = getattr(data, "column_center", None)
        if center is not None:  # sparse implicit pre-centering: fold (x_ij - c_j) b
            aux = comp.build_aux_selfnorm_sequential_sparse_centered(
                base, y, data.X, effects, jnp.asarray(center), init=init
            )
        else:
            aux = comp.build_aux_selfnorm_sequential_sparse(
                base, y, data.X, effects, init=init
            )
    else:
        Xd = jnp.asarray(data.X)
        effects = []
        if have_icpt:  # zero-mean intercept effect first (all-ones column)
            effects.append((jnp.ones((n, 1)), bc[None, :], lw0[None, :]))
        effects += [(Xd, e.b_nodes.T, e.log_node_weight.T) for e in others]
        aux = comp.build_aux_selfnorm_sequential(base, y, effects)
    y_, _obar, _center, hw, cll, cg, cw = aux
    z = jnp.zeros_like(hw)  # re-center: obar -> 0, center -> 0 (coeffs unchanged)
    return (y_, z, z, hw, cll, cg, cw)


def _selfnorm_effect_aux(data, state, l):
    """Exact free-form CAVI-in-Q1 offset aux (CompressSelfNorm): fold every OTHER effect
    against its TRUE non-Gaussian posterior via self-normalized raw quadrature
    `(b_nodes, logW)`, plus the shared intercept as one additive all-ones effect. The mean
    rides in eta (the fold re-centers to obar=0). Dense + sparse (zero-clumping)."""
    fs = state.family_state
    keys = [i for i in range(len(state.single_effects)) if i != l]
    others = [state.single_effects[i] for i in keys]
    return _selfnorm_fold_aux(
        data, state, fs.response.smoother, fs.response.base,
        _response_aux(data), data.X.shape[0], others, keys=keys,
    )


def _spectral_solve(data, state, keys, offset, design, law, prior_variance, offset_var,
                    init=None, y=None, profile=None):
    """One `glm_spectral_ser` solve against the effects in `keys` (their Gaussian mixtures
    folded into the CF, plus the homogeneous `offset_var`), on the grid ladder: the first
    rung is sized for `law` (and the fit's reach mark), and the solve climbs a rung while
    the measured aliasing at its solution (`err`, the fine-vs-coarse difference of the
    same sums) exceeds the smoother's `alias_tol`, warm-started from the last solution.
    On a dense design the kernel runs on the Chebyshev-in-x collapse when
    `dense_kernel="chebyshev"`. `y` overrides the observation leaf (default
    `_response_aux(data)`; the two-group family passes its llr). `profile = dict(lo, hi,
    scale)` chooses the prior variance in the same solve (`glm_spectral_ser_profiled`,
    `prior_variance` then the current value) on a collapsed kernel design; on the exact
    per-entry kernels it is ignored. Returns `(aux, (m, v, elbo_rel, kl), pv)`, `pv` the
    chosen prior variance, or None when none was chosen."""
    fs = state.family_state
    sm, base = fs.response.smoother, fs.response.base
    ref = sm.ref_for(base)
    others = [
        (state.single_effects[j].alpha, state.single_effects[j].mu,
         state.single_effects[j].var)
        for j in keys
    ]
    cbar = getattr(data, "column_center", None)
    y = _response_aux(data) if y is None else y
    # rows with no cumulant term (cloglog rows with only a rate term) skip the grid
    design = sm.row_split(design, data.X, cbar, base, y)
    ntau = None
    for _ in range(sm.max_refits + 1):
        aux = sm.build_spectral_aux(
            base, y, data.X, others, offset, design, law,
            offset_var=offset_var, colmean=cbar, keys=keys, ntau=ntau,
        )
        # a dense design's Chebyshev collapse is sized for `law` and re-checked at the
        # solved (m, v): a larger N (or the exact kernel) re-solves on the same aux
        kd = sm.kernel_design(design, aux, base, law)
        while True:  # N only grows and the exact kernel is a fixed point: terminates
            exact = isinstance(_fourier_design(kd), (DenseDesign, SparseDesign))
            if profile is not None and "grid" in profile and not exact:
                out = glm_spectral_ser_grid(
                    kd, aux, offset, prior_variance, init, profile["grid"],
                    profile.get("scale"), base, ref)
            elif profile is not None and not exact:
                out = glm_spectral_ser_profiled(
                    kd, aux, offset, prior_variance, init, profile["lo"], profile["hi"],
                    profile.get("scale"), base, ref)
            else:
                # a profiled effect can sit at sigma^2 = 0 (switched off); the exact
                # kernels solve it at the E[b^2] step's floor instead
                out = glm_spectral_ser(kd, aux, offset, max(float(prior_variance), 1e-8),
                                       base, ref, init=init) + (None,)
            nxt = sm.kernel_design(design, aux, base, (out[0], out[1]), floor=kd)
            if nxt is kd:
                break
            kd = nxt
        m, v, elbo_rel, kl, err, pv = out
        sm.mark_reach(offset, design, m, v, aux.V, base, y)
        if sm.grid_ok(err, v, aux, base):
            return aux, (m, v, elbo_rel, kl), (None if pv is None else float(pv))
        law, init = (m, v), (m, v)
        ntau = 2 * (aux.tau.shape[0] - 1) + 1  # the next rung
    raise RuntimeError(
        f"cf_spectral: the frequency grid still aliases after {sm.max_refits} refits "
        f"(ntau={aux.tau.shape[0]}, max error {float(jnp.max(err)):.2e})."
    )


def _fit_effect_spectral(data, state, l, offset, prior_variance, y=None, profile=None):
    """CAVI-in-Q2 effect update by the spectral kernel (`CharFnSpectral`). The offset
    mean rides in `offset`; the shared and random intercepts' variances fold into the
    CF. `y` overrides the observation leaf (see `_spectral_solve`). With `profile`, the
    prior variance is chosen in the same solve on a collapsed design, and the return is
    `(effect, profiled)`: `profiled` False on the exact kernels, where the effect keeps
    `prior_variance` for the caller's E[b^2] step."""
    fs = state.family_state
    if fs.intercept == "profiled":
        raise ValueError(
            "offset_integration='cf_spectral' supports intercept='shared' or 'null' "
            "(the profiled intercept re-fits b0 per feature, which breaks the collapse)."
        )
    sm = fs.response.smoother
    design = sm.design(data.X, getattr(data, "column_center", None))
    keys = [j for j in range(len(state.single_effects)) if j != l]
    e = state.single_effects[l]
    offset = jnp.asarray(offset)
    # warm start at the effect's last posterior (a fresh effect has var = 0: cold start
    # at (0, prior_variance)); the solve is a monotone ascent, so the start only sets the
    # path, and on a dense design each Newton step is a full pass over X.
    mu0, var0 = jnp.asarray(e.mu), jnp.asarray(e.var)
    warm = jnp.isfinite(mu0) & jnp.isfinite(var0) & (var0 > 0)
    init = (jnp.where(warm, mu0, 0.0), jnp.where(warm, var0, prior_variance))
    # size the grid for where the solve ends, not for a cold start's v = prior_variance:
    # the pad absorbs the transient iterates' wider spread, the measured aliasing catches
    # the end point, and the ntau ratchet would otherwise keep a first-sweep grid all fit
    # long.
    law = (init[0], jnp.where(warm, var0, 0.0))
    aux, (mu, var, log_bf, kl), pv = _spectral_solve(
        data, state, keys, offset, design, law, prior_variance,
        _intercept_ov(state) + _ri_var(state), init=init, y=y, profile=profile,
    )
    base = fs.response.base
    null = float(spectral_null_loglik(aux, offset, base, sm.ref_for(base)))
    effect = build_ser_state(mu, var, log_bf, kl, prior_variance if pv is None else pv,
                             null_log_marginal=null)
    return effect if profile is None else (effect, pv is not None)


def _sample_key(fs):
    """The fit's PRNG key for the sampled-offset update: the stored key, or the seed's."""
    key = fs.offset_sample_key
    return jax.random.PRNGKey(int(fs.offset_sample_seed)) if key is None else key


def _fit_effect_sampled(data, state, l, offset, prior_variance):
    """Effect update by the sampled CAVI-in-Q2 kernel (`SampledOffset`, see
    `sampled_offset`): the other effects' configurations are drawn from their current
    posteriors (plus the shared intercept's N(0, v0)), and the per-feature Gaussian q is the
    Salimans-Knowles regression fixed point with the plug-in point as control variate. The
    offset mean rides in `offset`. Returns `(effect, key)`, the advanced PRNG key."""
    fs = state.family_state
    sm = fs.response.smoother
    iv = _intercept_ov(state)
    if jnp.ndim(iv) != 0:
        raise NotImplementedError(
            "offset_integration='sampled' does not support fixed covariates yet."
        )
    others = [
        (e.alpha, e.mu, e.var)
        for j, e in enumerate(state.single_effects) if j != l
    ]
    key, sub = jax.random.split(_sample_key(fs))
    draws, variances = _sampled_draws(data, state, others, sub, iv)
    e = state.single_effects[l]
    # warm start at the effect's last posterior (a fresh effect has var = 0: cold start at
    # (0, prior_variance)); the regression is exact for a quadratic F from any start.
    mu0, var0 = jnp.asarray(e.mu), jnp.asarray(e.var)
    warm = jnp.isfinite(mu0) & jnp.isfinite(var0) & (var0 > 0)
    init = (jnp.where(warm, mu0, 0.0), jnp.where(warm, var0, prior_variance))
    mu, var, log_bf, kl, null, diag = glm_sampled_ser(
        as_operator(data.X), _response_aux(data), jnp.asarray(offset), draws, prior_variance,
        sm.gaussian_response(fs.response.base), init, order=sm.order, n_iter=sm.n_iter,
        tol=sm.tol, center=getattr(data, "column_center", None), degree=sm.degree,
        **variances,
    )
    effect = build_ser_state(mu, var, log_bf, kl, prior_variance, null_log_marginal=float(null))
    return replace(effect, diagnostics=diag), key


def _sampled_draws(data, state, effects, key, intercept_var):
    """The draws of the sampled kernel for an update whose offset is `effects` (plus the
    shared intercept's N(0, intercept_var) and the random intercept), and the variance
    keywords `glm_sampled_ser` takes with them: none for the vanilla variate; the marginal
    offset variance (the current message variance plus the Gaussian terms: the variate's
    reference, so its expectation is gIBSS-GO at that variance) and the within-configuration
    variance for the Rao-Blackwellized one."""
    fs = state.family_state
    sm = fs.response.smoother
    ri = _ri_var(state)
    draws = sample_offset_deviations(
        key, data.op, effects, sm.n_samples, intercept_var, ri,
        rao_blackwellize=sm.rao_blackwellize,
    )
    if not sm.rao_blackwellize:
        return draws, {}
    n = jnp.shape(jnp.asarray(data.y))[0]
    ov = jnp.asarray(state.total_message.var) + intercept_var + ri
    return draws, dict(
        offset_var=jnp.broadcast_to(ov, (n,)),
        within_var=within_offset_variance(data.op, effects, intercept_var, ri),
    )


def _intercept_sampled(data, state):
    """The shared intercept q(b0) = N(m0, v0) by the sampled kernel: b0 is a column of ones
    whose offset is every effect (drawn from their posteriors; the random intercept's
    variance would fold here too). Warm-started at the current factor. Returns `(m, V,
    key)` with m (1,), V (1, 1)."""
    fs = state.family_state
    sm = fs.response.smoother
    n = jnp.shape(jnp.asarray(data.y))[0]
    effects = [(e.alpha, e.mu, e.var) for e in state.single_effects]
    key, sub = jax.random.split(_sample_key(fs))
    draws, variances = _sampled_draws(data, state, effects, sub, 0.0)  # own factor excluded
    total_mean = jnp.asarray(state.total_message.mean) + fs.glm_offset + _ri_mean(fs)
    total_mean = jnp.broadcast_to(jnp.asarray(total_mean, dtype=jnp.float64), (n,))
    m0 = jnp.asarray(fs.intercept_value, dtype=jnp.float64).reshape(1)
    v0 = jnp.asarray(fs.intercept_var, dtype=jnp.float64).reshape(1)
    v0 = jnp.where(v0 > 0, v0, 1.0)
    m, v, _, _, _, _ = glm_sampled_ser(
        as_operator(jnp.ones((n, 1))), _response_aux(data), total_mean, draws,
        fs.intercept_prior_variance, sm.gaussian_response(fs.response.base), (m0, v0),
        order=sm.order, n_iter=sm.n_iter, tol=sm.tol, **variances,
    )
    return m, v.reshape(1, 1), key


# The profiled sigma^2 search range (logit scale per unit of x). The upper end is a cap,
# not a formality: a likelihood bounded in b (a separated 0/1 feature, the two-group
# marginal) can let F(sigma^2) rise to a plateau as sigma^2 -> inf, and early in a fit the
# search would take whatever the range allows. A huge v also widens the CF grid's reach,
# which only ratchets up (sigma^2 = 1e3 took ntau from 129 to 16384 for the rest of a fit).
# `max_prior_variance` replaces the cap (raise it for a column on a tiny scale).
PROFILE_PV_LO, PROFILE_PV_HI = 1e-8, 1e2


# the fixed grid's floor ("grid"): below it an effect is as good as off (sigma^2 = 0)
GRID_PV_LO = 1e-6


@functools.lru_cache(maxsize=8)
def _pv_grid(lo, hi):
    return prior_variance_grid(lo, hi)


def _pv_method(fs):
    """The fit's prior-variance method, the None default resolved per kernel."""
    if fs.prior_variance_method is not None:
        return fs.prior_variance_method
    return "profile" if isinstance(getattr(fs.response, "smoother", None),
                                   CharFnSpectral) else "em"


def profile_spec(fs):
    """The `profile` argument of `_fit_effect_spectral` for this fit: the search range
    (or the fixed grid) and the half-normal scale when the fit profiles its prior
    variances, else None."""
    method = _pv_method(fs)
    if not (fs.estimate_prior_variance and method in ("profile", "grid")):
        return None
    hi = PROFILE_PV_HI if fs.max_prior_variance is None else float(fs.max_prior_variance)
    if method == "grid":
        return dict(grid=_pv_grid(GRID_PV_LO, hi), scale=fs.prior_variance_scale)
    return dict(lo=PROFILE_PV_LO, hi=hi, scale=fs.prior_variance_scale)


def profile_prior_variance(solve, current, lo, hi, scale=None, n_coarse=9, n_refine=8,
                           xtol=1e-2, n_golden=16):
    """`sigma^2* = argmax F(sigma^2)` over `{0} U [lo, hi]` for a kernel that solves one
    sigma^2 at a time: the search of `cf_spectral.glm_spectral_ser_profiled`, run in
    Python around `solve(pv) -> (out, elbo_rel, S)`, `elbo_rel` the per-feature ELBO (or
    log BF) against b = 0 at the solved q and `S = sum_j alpha_j (m_j^2 + v_j)`.

    F is `ser_profile_value` (the SER's evidence, minus the half-normal penalty under
    `scale`); its envelope derivative in x = log sigma^2 is g = (S - sigma^2) / (2
    sigma^2) (minus sigma^2 / scale^2), zero at the E[b^2] fixed point. Three trials at
    current / 8, current, 8 current; a log grid of `n_coarse` points on [lo, hi] when
    they do not bracket a maximum above the boundary; then up to `n_refine` Illinois
    steps on g to an `xtol`-wide bracket. F need not be unimodal (a tiny bump near 0, a
    dip, then the main peak): when the best trial's neighbours do not bracket a sign
    change of g, golden section on F over those neighbours finds the peak (the best
    trial has the larger F, so the triple brackets a maximum). The best F seen wins, so
    the result is never worse than the solve at `current`. Returns `(sigma^2, out)`, or `(0.0, None)` when
    no trial beats the boundary F(0) = 0 (the effect switched off)."""
    def trial(x):
        pv = math.exp(x)
        out, er, S = solve(pv)
        F = float(ser_profile_value(jnp.asarray(er), pv, scale))
        g = 0.5 * (float(S) - pv) / pv - (0.0 if scale is None else pv / scale**2)
        return F, g, out

    xlo, xhi = math.log(lo), math.log(hi)
    xc = min(max(math.log(max(float(current), lo)), xlo), xhi)
    seen = {}

    def scan(xs):
        """Solve the trials `xs`; the bracket around the best one where g changes sign,
        and the best one's neighbours (the F bracket)."""
        xs = sorted(set(xs))
        for x in xs:
            if x not in seen:
                seen[x] = trial(x)
        k = max(range(len(xs)), key=lambda i: seen[xs[i]][0])
        left = seen[xs[k]][1] < 0.0
        i, j = (max(k - 1, 0), k) if left else (k, min(k + 1, len(xs) - 1))
        triple = (xs[k - 1], xs[k], xs[k + 1]) if 0 < k < len(xs) - 1 else None
        return xs[i], xs[j], triple

    step = math.log(8.0)
    xa, xb, triple = scan([min(max(xc + d, xlo), xhi) for d in (-step, 0.0, step)])
    best = max(seen, key=lambda x: seen[x][0])
    if not (seen[xa][1] > 0.0 > seen[xb][1] and seen[best][0] > 0.0):
        grid = [xlo + (xhi - xlo) * k / (n_coarse - 1) for k in range(n_coarse)]
        xa, xb, triple = scan(grid + [xc])
    ga, gb = seen[xa][1], seen[xb][1]
    if not ga > 0.0 > gb and triple is not None:
        a, c, b = triple  # golden section on F: F(c) >= F(a), F(b)
        for _ in range(n_golden):
            if b - a <= xtol:
                break
            x = c + 0.381966 * (b - c) if b - c > c - a else c - 0.381966 * (c - a)
            seen[x] = trial(x)
            if seen[x][0] > seen[c][0]:
                a, b = (c, b) if x > c else (a, c)
                c = x
            else:
                a, b = (a, x) if x > c else (x, b)
    elif ga > 0.0 > gb:
        side = 0
        for _ in range(n_refine):
            if xb - xa <= xtol:
                break
            x = (xa * gb - xb * ga) / (gb - ga)  # regula falsi on g
            x = min(max(x, xa + 0.05 * (xb - xa)), xb - 0.05 * (xb - xa))
            seen[x] = trial(x)
            gx = seen[x][1]
            if gx > 0.0:  # Illinois: halve the stale end's g when the same end stays
                xa, ga, gb, side = x, gx, (0.5 * gb if side == 1 else gb), 1
            else:
                xb, gb, ga, side = x, gx, (0.5 * ga if side == -1 else ga), -1
    best = max(seen, key=lambda x: seen[x][0])
    if seen[best][0] <= 0.0:
        return 0.0, None
    return math.exp(best), seen[best][2]


def _off_effect(fs, aux, offset, p):
    """The effect switched off by a profiled sigma^2 = 0: q(b) = delta_0, F = 0."""
    z = jnp.zeros(p)
    return build_ser_state(z, z, z, z, 0.0,
                           null_log_marginal=_null_log_marginal(fs, aux, offset))


def update_effect_index_step(data, l, state):
    """The effect's update, then its prior variance (when `estimate_prior_variance`):
    profiled inside the spectral solve under `prior_variance_method="profile"` (on a
    collapsed design), else one E[b^2] step (`linear.update_prior_variance_index_step`)."""
    state, profiled = _update_effect(data, l, state)
    if profiled:
        return state
    return update_prior_variance_index_step(data, l, state)


def _update_effect(data, l, state):
    """The effect's update alone; returns `(state, profiled)`, `profiled` True when the
    spectral solve chose the prior variance too."""
    effect = state.single_effects[l]
    fs = state.family_state
    # profiled: offset is the leave-one-out message (+ base glm_offset; b0 profiled
    # per feature); shared-intercept (quad/jj): also add the estimated intercept. A
    # Smoothed response additionally receives the LOO message offset through aux:
    #   vi_gh (Q2 CAVI): the OTHER effects' Gaussian mixtures folded exactly, via the
    #     CF product or the Compress peel (`_offset_table_aux`).
    #   quad + CompressSelfNorm (Q1 CAVI, exact free-form): the OTHER effects folded
    #     against their true self-normalized posteriors (`_selfnorm_effect_aux`).
    # The LOO message MEAN carries the offset mean in eta in every case; the same
    # `_cavi_mode` the intercept step routes on selects the offset aux here.
    offset = _effect_offset(fs, state)
    mode = _cavi_mode(fs)
    if mode == "q2" and isinstance(fs.response.smoother, CharFnSpectral):
        profile = profile_spec(fs)
        out = _fit_effect_spectral(data, state, l, offset, effect.prior_variance,
                                   profile=profile)
        new_effect, profiled = out if profile is not None else (out, False)
        return replace_effect_in_gibss_state(state, l, new_effect), profiled
    if mode == "q2" and isinstance(fs.response.smoother, SampledOffset):
        new_effect, key = _fit_effect_sampled(data, state, l, offset, effect.prior_variance)
        state = replace_effect_in_gibss_state(state, l, new_effect)
        return replace(state, family_state=replace(fs, offset_sample_key=key)), False
    if mode == "q2":
        aux = _offset_table_aux(data, state, l)
    elif mode == "q1":
        aux = _selfnorm_effect_aux(data, state, l)
    else:
        aux = _aux(data, state, exclude_effect=l)
    if fs.estimate_prior_variance and _pv_method(fs) == "profile":
        # sigma^2 profiled around the kernel's own solve; the LOO aux and offset do not
        # depend on this effect's sigma^2, so one build serves every trial
        def solve(pv):
            raw = _fit_effect_raw(data, fs, aux, offset, pv, fs.quadrature_order)
            mu, var, log_bf = raw[0], raw[1], raw[2]
            alpha = jax.nn.softmax(log_bf)
            return raw, log_bf, jnp.sum(alpha * (mu * mu + var))

        spec = profile_spec(fs)
        pv, raw = profile_prior_variance(solve, effect.prior_variance, spec["lo"],
                                         spec["hi"], spec["scale"])
        new_effect = (_off_effect(fs, aux, offset, data.X.shape[1]) if raw is None
                      else _finish_effect(fs, aux, offset, pv, raw))
        return replace_effect_in_gibss_state(state, l, new_effect), True
    new_effect = _fit_effect(
        data, fs, aux, offset, effect.prior_variance, fs.quadrature_order
    )
    return replace_effect_in_gibss_state(state, l, new_effect), False


def check_glm_convergence_step(data, prev_state, state):
    """Sweep-level convergence for the GLM families: the full distributional SKL between the
    sweep's start and end (alpha AND the alpha-weighted Gaussian moments, plus the random
    intercept when enabled). Alpha alone is not enough. Each per-column fit is exact given
    its offset, but at L > 1 the offsets are coupled: effect l's (mu, var) feeds the other
    effects' offsets, so a saturated selection freezes alpha at sweep 1 or 2 while the
    effect sizes are still moving and the ELBO still climbing. The row-parameterized
    schemes (globaljj's tilt, IRLS's anchor) add a second slow mode on top of that, the
    engine-tuned row parameter co-converging with the posterior; the moment SKL sees both."""
    return check_skl_convergence_step(data, prev_state, state)


def default_schedule() -> Schedule:
    return Schedule(
        # the random intercept is a block coordinate updated once per sweep (a no-op unless
        # enabled); the shared intercept is refit before each effect as usual.
        before_sweep=(estimate_random_intercept_step, estimate_covariate_blocks_step),
        before_effect_update=(update_row_param_step, estimate_intercept_step),
        effect_update=(
            subtract_message_index_step,
            update_row_param_loo_index_step,
            update_effect_index_step,  # (+ its prior variance)
            add_message_index_step,
        ),
        check_convergence=check_glm_convergence_step,
        # reference_intercept_step runs on the jax state (it rebuilds the offset table), so it
        # must precede to_numpy_state_step; it is a no-op unless the intercept is profiled.
        after_fit=(reference_intercept_step, to_numpy_state_step),
    )


def _gaussian_effect_kl(effect):
    """The SER-level KL of a Gaussian-factor effect: the categorical part plus the
    alpha-weighted per-feature KL(N(mu, var) || N(0, prior_variance))."""
    alpha, mu, var = jnp.asarray(effect.alpha), jnp.asarray(effect.mu), jnp.asarray(effect.var)
    pv = float(effect.prior_variance)
    p = alpha.shape[0]
    var = jnp.maximum(var, 1e-300)
    coef_kl = 0.5 * (jnp.log(pv / var) + (var + mu**2) / pv - 1.0)
    return float(jnp.sum(alpha * (jnp.log(alpha + 1e-30) + math.log(p))) + jnp.sum(alpha * coef_kl))


def to_gaussian_family(state):
    """Moment-based reduction of a free-form (Q1) state to the Gaussian family (Q2).

    Each effect's per-feature conditional `q(b | gamma = c)` is replaced by the Gaussian with
    the same mean and variance -- the `mu`/`var` the quad kernel already reports as the
    node-measure moments (at `effect_quadrature_points=1` the Laplace `N(mode, 1/H)`) -- and
    its raw quadrature nodes are dropped, so every consumer that dispatches on `b_nodes is
    None` (`compute_elbo`, `compute_elbo_gaussian`, the Q2 offset folds) treats the state as
    Q2. `alpha` is shared by both families and is kept; each effect's `kl` is recomputed as
    the Gaussian factor's KL (the stored one was the free-form conditional's), so the reduced
    state's Gaussian ELBO is a valid bound. The shared intercept's free-form `q(b0)` reduces
    to `N(intercept_value, intercept_var)` -- already its moments -- and its nodes are dropped
    (its KL is left as stored: the free-form KL against the same N(0, tau) prior, a scoring
    detail below the effects' O(1/n) reduction gap).

    The reduced state is a feasible Q2 point, NOT the Q2 CAVI optimum: the moment-matched
    Gaussian is not the KL-optimal Gaussian given the other factors. Its ELBO is therefore
    <= the Q2 CAVI fixed point's, and one `cf_cavi` sweep warm-started from it
    (`fit_glm_susie(..., initial_state=reduced)`) closes that gap. A state that already has
    Gaussian effects is returned unchanged. `feature_log_marginal` / `marginal_log_likelihood`
    keep the free-form evidence they were fit with."""
    effects = list(state.single_effects)
    if all(e.b_nodes is None for e in effects):
        return state
    new_effects = [
        replace(e, b_nodes=None, log_node_weight=None, kl=_gaussian_effect_kl(e))
        if e.b_nodes is not None else e
        for e in effects
    ]
    fs = state.family_state
    if getattr(fs, "intercept_b_nodes", None) is not None:
        fs = replace(fs, intercept_b_nodes=None, intercept_log_node_weight=None)
    return replace(state, single_effects=new_effects, family_state=fs)
