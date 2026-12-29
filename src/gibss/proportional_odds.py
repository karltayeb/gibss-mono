"""Proportional-odds (cumulative-logit) SuSiE: transformation-model SuSiE on the step basis.

Model: an ordinal response T_i in bins 0 < 1 < ... < K-1 (ordinal labels, or a ranking cut
into quantile bins), with

    logit P(T_i <= bin k) = theta_{k+1} + eta_i,    eta = X (sum_l b_l gamma_l),

theta_1 < ... < theta_{K-1} free (the semiparametric model of R's `ordinal::clm` and
`rms::orm`). A positive effect moves a row toward the LOW bins. At K = 2 it is logistic
regression with intercept theta_1.

This is `transformation.fit_transformation_susie` with the logistic law on the step basis
(h free at each cut, `CensoredResponse.from_ordinal`: bin k is Y in (k, k + 1]), so the
thresholds are h at the cuts, fitted on -X (the transformation model moves Y up with a
positive effect). Its h-step is O(n + K) per Newton step on ordinal rows, so K = n (every
distinct value its own bin) costs about what K = 20 does. The fit's offset law defaults to
"gaussian" (gIBSS-GO), which stops when the effects and thresholds stop moving; "mixture"
(CAVI in Q2) stops on the exact ELBO.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .monotone_spline import CensoredResponse
from .transformation import fit_transformation_susie

__all__ = ["fit_proportional_odds_susie", "ordinal_bins"]


def ordinal_bins(y, n_bins=None):
    """`(bins, K)`: the ordinal codes 0..K-1 of `y`, ascending. With `n_bins=None` every
    distinct value of `y` is its own bin (ordinal labels). With `n_bins`, `y` is cut into at
    most `n_bins` bins of about equal size by rank; tied values always share a bin (each
    row is binned at its tie group's lowest rank), so a bin can be larger than n / n_bins
    and fewer than `n_bins` bins can come out."""
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D; got shape {y.shape}.")
    _, codes = np.unique(y, return_inverse=True)
    if n_bins is not None:
        n_bins = int(n_bins)
        if n_bins < 2:
            raise ValueError(f"n_bins must be at least 2; got {n_bins}.")
        counts = np.bincount(codes)
        min_rank = np.concatenate([[0], np.cumsum(counts)[:-1]])[codes]  # 0-based
        cut = (min_rank * n_bins) // y.shape[0]
        _, codes = np.unique(cut, return_inverse=True)
    K = int(codes.max()) + 1
    if K < 2:
        raise ValueError("the proportional-odds model needs at least 2 distinct bins.")
    return codes.astype(np.int32), K


def fit_proportional_odds_susie(
    X,
    y,
    n_bins=None,
    L=5,  # int, or "auto" for greedy forward selection (grows to max_L)
    max_iter=50,
    offset_law="gaussian",
    family_state_kwargs=None,
    prior_variance=1.0,
    center=True,
    max_L=None,
    tol_L=1.0,
    stride=1,
    covariate_blocks=(),
    initial_state=None,
):
    """One-call proportional-odds SuSiE. `y` is the ordinal response: labels (every distinct
    value its own bin) or, with `n_bins`, a continuous score or ranking cut into about
    `n_bins` equal-size bins by rank (ties share a bin). A positive effect moves rows toward
    LOW values of `y`. Returns the fitted GIBSSState: PIPs in `state.single_effects[l].alpha`,
    the thresholds in `state.family_state.thresholds`.

    `offset_law` picks how the other effects enter each update ("gaussian" gIBSS-GO, the
    default; "point" gIBSS; "mixture" CAVI in Q2). `covariate_blocks` adds row-level
    covariates to eta, each with its own Gaussian factor and prior
    (`gibss.covariate_blocks`), on the same sign convention as the effects; do not include
    a constant column."""
    bins, K = ordinal_bins(y, n_bins)
    r = CensoredResponse.from_ordinal(bins, K)
    blocks = tuple(replace(b, Z=-np.asarray(b.Z, dtype=float)) for b in covariate_blocks)
    return fit_transformation_susie(
        -X, r.lower, r.upper, error="logistic", basis="step", offset_law=offset_law, L=L,
        max_iter=max_iter, family_state_kwargs=family_state_kwargs,
        prior_variance=prior_variance, center=center, max_L=max_L, tol_L=tol_L,
        stride=stride, covariate_blocks=blocks, initial_state=initial_state)
