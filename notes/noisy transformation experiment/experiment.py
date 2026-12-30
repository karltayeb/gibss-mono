"""EM vs collapsed noisy proportional-odds SuSiE, one simulated data set per call.

usage: experiment.py SE_KIND SE_LEVEL SEED OUTDIR [SCENARIO]
SE_KIND: "homo" (se_i = SE_LEVEL) or "hetero" (se_i = SE_LEVEL * lognormal(0, 0.8)).
"""

import dataclasses
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from gibss import glm  # noqa: E402
from gibss import noisy_transformation as NT  # noqa: E402
from gibss import transformation as TM  # noqa: E402
from gibss.engine import subtract_message_index_step  # noqa: E402

N, P, L = 1000, 30, 5
SCENARIOS = {"signal": {0: 0.3, 5: -0.2, 9: 0.15},  # feature 1: a 0.95-correlated decoy of 0
             "strong": {0: 0.45, 5: -0.35, 9: 0.25},
             "null": {}}
CAUSAL = SCENARIOS["signal"]
RHO = 0.95


def simulate(kind, level, seed, causal):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, P))
    X[:, 1] = RHO * X[:, 0] + np.sqrt(1 - RHO**2) * X[:, 1]
    b = np.zeros(P)
    for j, v in causal.items():
        b[j] = v
    y = X @ b + rng.logistic(size=N)
    if kind == "homo":
        se = np.full(N, level)
    else:
        se = level * np.exp(0.8 * rng.normal(size=N))
    return X, y, y + se * rng.normal(size=N), se


def pips(st):
    return 1.0 - np.prod([1.0 - np.asarray(e.alpha) for e in st.single_effects], axis=0)


def coef(st):
    """Posterior mean and sd of each b_j (sum over effects of the SER mixtures)."""
    mean = sum(np.asarray(e.alpha) * np.asarray(e.mu) for e in st.single_effects)
    var = sum(np.asarray(e.alpha) * (np.asarray(e.var) + np.asarray(e.mu) ** 2)
              - (np.asarray(e.alpha) * np.asarray(e.mu)) ** 2 for e in st.single_effects)
    return mean, np.sqrt(np.maximum(var, 0.0))


def effects(st):
    out = []
    for e in st.single_effects:
        j = int(np.argmax(e.alpha))
        a = np.asarray(e.alpha)
        order = np.argsort(-a)
        cs = order[: int(np.searchsorted(np.cumsum(a[order]), 0.95) + 1)]
        out.append({"top": j, "alpha": float(a[j]), "mu": float(e.mu[j]),
                    "sd": float(np.sqrt(e.var[j])), "pv": float(e.prior_variance),
                    "lbf_top": float(e.feature_log_bf[j]),
                    "lbf_ser": float(jax.nn.logsumexp(jnp.asarray(e.feature_log_bf))
                                     - np.log(P)),
                    "cs": [int(c) for c in cs], "lbf": np.asarray(e.feature_log_bf).tolist()})
    return out


def rescore(data, st, method, retune_r=False):
    """Each effect's per-feature log BF re-computed at the fit's state (h, the other
    effects, its prior variance) under `method`'s rows: the collapsed rows (the exact
    evidence), or EM rows with r re-tuned with the effect removed (the globaljj null fix)."""
    fs = st.family_state
    out = []
    for l in range(len(st.single_effects)):
        s1 = subtract_message_index_step(data, l, st)
        f1 = s1.family_state
        if method == "collapsed":
            f1 = NT._with(dataclasses.replace(f1, method="collapsed"), data, f1.theta)
        elif retune_r:
            m = TM._z(s1)
            law = TM.h_law(data, s1)
            f1 = NT._with(f1, data, f1.theta, NT._em_r(data, f1, f1.theta, m, law))
        s1 = dataclasses.replace(s1, family_state=f1)
        e = st.single_effects[l]
        offset = glm._effect_offset(f1, s1)
        new = glm._fit_effect_spectral(data, s1, l, offset, e.prior_variance, y=f1.rows)
        out.append({"lbf": np.asarray(new.feature_log_bf).tolist(),
                    "mu": np.asarray(new.mu).tolist(), "sd": np.sqrt(np.asarray(new.var)).tolist()})
    del fs
    return out


def collapsed_elbo_at(data, st):
    fs = st.family_state
    col = dataclasses.replace(st, family_state=NT._with(
        dataclasses.replace(fs, method="collapsed"), data, fs.theta))
    return NT.compute_elbo(data, col)


def main():
    kind, level, seed, outdir = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    scen = sys.argv[5] if len(sys.argv) > 5 else "signal"
    X, y, yhat, se = simulate(kind, level, seed, SCENARIOS[scen])
    noisy = NT.NoisyResponse.build(yhat, se)
    data = NT.prep_data(X, noisy, "logistic")
    rec = {"scenario": scen, "kind": kind, "se": level, "seed": seed, "K": int(noisy.atoms.size),
           "M": int(noisy.window), "fits": {}}
    for method in ("collapsed", "em"):
        t = time.time()
        st = NT.fit_noisy_transformation_susie(X, yhat, se, method=method, L=L,
                                               max_iter=150)
        dt = time.time() - t
        fs = st.family_state
        mean, sd = coef(st)
        r = {"time": dt, "sweeps": len(fs.elbo_history), "converged": bool(st.converged),
             "elbo": fs.elbo_history, "pip": pips(st).tolist(), "mean": mean.tolist(),
             "sd": sd.tolist(), "effects": effects(st),
             "theta": np.asarray(fs.theta).tolist()}
        if method == "em":
            t = time.time()
            r["elbo_collapsed_at_em"] = collapsed_elbo_at(data, st)
            r["rescore_collapsed"] = rescore(data, st, "collapsed")
            r["rescore_em_retuned"] = rescore(data, st, "em", retune_r=True)
            r["rescore_em_same"] = rescore(data, st, "em")
            r["rescore_time"] = time.time() - t
        rec["fits"][method] = r
    # the naive fit: yhat as if exact (rank-map spline), logistic law
    t = time.time()
    st = TM.fit_transformation_susie(X, yhat, error="logistic", L=L, max_iter=100)
    mean, sd = coef(st)
    rec["fits"]["naive"] = {"time": time.time() - t,
                            "sweeps": len(st.family_state.elbo_history),
                            "pip": pips(st).tolist(), "mean": mean.tolist(),
                            "sd": sd.tolist(), "effects": effects(st)}
    # the oracle: y itself, no noise
    st = TM.fit_transformation_susie(X, y, error="logistic", L=L, max_iter=100)
    mean, sd = coef(st)
    rec["fits"]["oracle"] = {"pip": pips(st).tolist(), "mean": mean.tolist(),
                             "sd": sd.tolist(), "effects": effects(st)}
    with open(f"{outdir}/{scen}_{kind}_{level}_{seed}.json", "w") as f:
        json.dump(rec, f)


if __name__ == "__main__":
    main()
