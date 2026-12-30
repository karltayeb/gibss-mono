"""Summarize experiment.py outputs: usage analyze.py OUTDIR."""

import glob
import json
import sys
from collections import defaultdict

import numpy as np

TRUTH = {"signal": {0: 0.3, 5: -0.2, 9: 0.15}, "strong": {0: 0.45, 5: -0.35, 9: 0.25},
         "null": {0: 0.0, 5: 0.0, 9: 0.0}}
DECOY = 1
NULLS = [j for j in range(30) if j not in (0, 1, 5, 9)]

recs = [json.load(open(f)) for f in sorted(glob.glob(f"{sys.argv[1]}/*.json"))]
groups = defaultdict(list)
for r in recs:
    groups[(r.get("scenario", "strong"), r["kind"], r["se"])].append(r)


def top_effect(fit, j):
    """The effect whose top feature is j or its decoy pair (0/1), else None."""
    for k, e in enumerate(fit["effects"]):
        if e["top"] == j or (j in (0, 1) and e["top"] in (0, 1)):
            return k, e
    return None, None


def row(label, vals):
    print(f"  {label:34s}" + "  ".join(f"{v:>9}" for v in vals))


for key in sorted(groups):
    rs = groups[key]
    CAUSAL = TRUTH[key[0]]
    print(f"\n== {key[0]} se {key[1]} {key[2]}  (reps {len(rs)}, K {rs[0]['K']}, M {rs[0]['M']})")
    methods = ["oracle", "naive", "collapsed", "em"]
    row("", methods)

    def avg(fn, ms=methods):
        out = []
        for m in ms:
            v = [fn(r["fits"][m], r) for r in rs]
            v = [x for x in v if x is not None]
            out.append(f"{np.mean(v):.3f}" if v else "-")
        return out

    for j in (0, 5, 9):
        row(f"PIP b{j} (true {CAUSAL[j]})", avg(lambda f, r, j=j: f["pip"][j]))
    row("PIP decoy b1", avg(lambda f, r: f["pip"][DECOY]))
    row("PIP b0 + b1", avg(lambda f, r: f["pip"][0] + f["pip"][DECOY]))
    row("max null PIP", avg(lambda f, r: max(f["pip"][k] for k in NULLS)))
    for j in (0, 5, 9):
        row(f"E b{j} / true", avg(lambda f, r, j=j: (f["mean"][j] + (f["mean"][1] if j == 0 else 0)) / CAUSAL[j] if CAUSAL[j] else f["mean"][j]))
    ms = ["collapsed", "em"]
    for j in (5, 9):
        row(f"sd b{j} | selected", ["", ""] + avg(
            lambda f, r, j=j: f["sd"][j] / max(f["pip"][j], 1e-9) ** 0.5 if f["pip"][j] > 0.5 else None, ms))
    # per-effect sd at the top feature, EM / collapsed, matched by top feature
    ratios, mu_ratio = [], []
    for r in rs:
        for e in r["fits"]["em"]["effects"]:
            if e["alpha"] < 0.5:
                continue
            _, c = top_effect(r["fits"]["collapsed"], e["top"])
            if c is not None and c["top"] == e["top"]:
                ratios.append(e["sd"] / c["sd"])
                mu_ratio.append(e["mu"] / c["mu"])
    print(f"  sd(EM)/sd(collapsed), top features: {np.mean(ratios):.3f} (n {len(ratios)})"
          f"   mu(EM)/mu(collapsed): {np.mean(mu_ratio):.3f}")
    row("sweeps", ["", ""] + avg(lambda f, r: f["sweeps"], ms))
    row("converged", ["", ""] + avg(lambda f, r: float(f["converged"]), ms))
    row("time s", ["", ""] + avg(lambda f, r: f["time"], ms))
    row("final ELBO - collapsed final", ["", ""] + avg(
        lambda f, r: f["elbo"][-1] - r["fits"]["collapsed"]["elbo"][-1], ms))
    gap = [r["fits"]["em"]["elbo_collapsed_at_em"] - r["fits"]["em"]["elbo"][-1] for r in rs]
    print(f"  EM gap (collapsed ELBO at EM state - EM ELBO): {np.mean(gap):.3f}")
    # evidence at EM's state: EM's own lbf vs the collapsed rescore vs r retuned
    d_c, d_t, d_same, dec_em, dec_c = [], [], [], [], []
    msd, mmu, lbf_c, ser_em, ser_c = [], [], [], [], []
    for r in rs:
        em = r["fits"]["em"]
        for l, e in enumerate(em["effects"]):
            if e["alpha"] < 0.5:
                continue
            j = e["top"]
            own = np.array(e["lbf"])
            col = np.array(em["rescore_collapsed"][l]["lbf"])
            ret = np.array(em["rescore_em_retuned"][l]["lbf"])
            same = np.array(em["rescore_em_same"][l]["lbf"])
            d_c.append(own[j] - col[j])
            d_t.append(ret[j] - col[j])
            d_same.append(np.max(np.abs(same - own)))
            msd.append(e["sd"] / em["rescore_collapsed"][l]["sd"][j])
            mmu.append(e["mu"] / em["rescore_collapsed"][l]["mu"][j])
            lbf_c.append(col[j])
            ser_em.append(float(np.log(np.mean(np.exp(own - own.max()))) + own.max()))
            ser_c.append(float(np.log(np.mean(np.exp(col - col.max()))) + col.max()))
            if j in (0, 1):
                o = 1 - j
                dec_em.append(own[j] - own[o])
                dec_c.append(col[j] - col[o])
    if d_c:
        print(f"  top lbf: EM - collapsed rescore {np.mean(d_c):+.3f} (range {np.min(d_c):+.2f}..{np.max(d_c):+.2f});"
              f" EM retuned - collapsed {np.mean(d_t):+.3f}; self-check {np.max(d_same):.1e}")
    if msd:
        print(f"  matched state (EM's): sd EM/collapsed {np.mean(msd):.3f}, mu EM/collapsed {np.mean(mmu):.3f},"
              f" collapsed top lbf {np.mean(lbf_c):.2f}, SER lbf EM {np.mean(ser_em):.2f} vs collapsed {np.mean(ser_c):.2f}")
    if dec_em:
        print(f"  winner - decoy lbf: EM {np.mean(dec_em):.3f}  collapsed rescore {np.mean(dec_c):.3f}")
