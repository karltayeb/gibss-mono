"""EM started from the collapsed fit: does EM keep the collapsed fit's effects?

usage: warm.py [OUT.json]
"""

import dataclasses
import json
import os
import sys

import jax

from gibss import noisy_transformation as NT
from gibss import transformation as TM
from gibss.engine import fit_ibss

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment as E  # noqa: E402


def main():
    out = {}
    for se, seed in [(2.0, 1), (2.0, 3), (3.0, 2), (1.0, 1)]:
        X, y, yhat, s = E.simulate("homo", se, seed, E.SCENARIOS["signal"])
        noisy = NT.NoisyResponse.build(yhat, s)
        data = NT.prep_data(X, noisy, "logistic")
        st_c = NT.fit_noisy_transformation_susie(X, yhat, s, method="collapsed", L=5,
                                                 max_iter=150)
        fs = st_c.family_state
        em_fs = dataclasses.replace(fs, method="em", elbo_history=[])
        st = dataclasses.replace(st_c, family_state=em_fs, converged=False)
        r = NT._em_r(data, em_fs, em_fs.theta, TM._z(st), TM.h_law(data, st))
        st = dataclasses.replace(st, family_state=NT._with(em_fs, data, em_fs.theta, r))
        st = fit_ibss(data, st, NT.default_schedule(), max_iter=150)
        key = f"{se}_{seed}"

        def summary(state):
            return [(e["top"], e["alpha"], e["pv"], e["lbf_ser"]) for e in E.effects(state)][:3]

        out[key] = {"collapsed": summary(st_c), "em_from_collapsed": summary(st),
                    "em_sweeps": len(st.family_state.elbo_history),
                    "pip_c": E.pips(st_c)[[0, 1, 5, 9]].tolist(),
                    "pip_em": E.pips(st)[[0, 1, 5, 9]].tolist(),
                    "elbo_c": st_c.family_state.elbo_history[-1],
                    "elbo_em": st.family_state.elbo_history[-1]}
        print(key, json.dumps(out[key]), flush=True)
    with open(sys.argv[1] if len(sys.argv) > 1 else "warm.json", "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
