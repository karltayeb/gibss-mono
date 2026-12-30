"""A benchmark-sized check: n = 2000, p = 200, L = 5, three causal features. Each law on
noisy data (the front-door default method, and EM), and on the exact y (the plain
transformation model). Time cold (first fit of a shape) and warm (a second dataset of
the same shape), and recovery: PIP of the causal features, and the largest non-causal."""
import sys, time, numpy as np, jax
jax.config.update("jax_enable_x64", True)
from gibss import noisy_transformation as NT, transformation as TM
laws = sys.argv[1].split(",") if len(sys.argv) > 1 else ["logistic", "gumbel_max", "gumbel_min", "normal"]
methods = sys.argv[2].split(",") if len(sys.argv) > 2 else ["default", "em", "exact"]
n, p = 2000, 200
causal = [3, 50, 120]
beta = np.array([0.6, -0.5, 0.4])
def data(seed, err):
    rng = np.random.default_rng(seed)
    X = (rng.random((n, p)) < rng.uniform(0.1, 0.5, p)) * 1.0
    eta = X[:, causal] @ beta
    eps = {"logistic": rng.logistic, "normal": rng.normal, "gumbel_max": rng.gumbel,
           "gumbel_min": lambda size: -rng.gumbel(size=size)}[err](size=n)
    y = eta + eps
    se = rng.uniform(0.3, 1.0, n)
    return X, y, y + se * rng.normal(size=n), se
for err in laws:
    for meth in methods:
        out = []
        for seed in (1, 2):
            X, y, yhat, se = data(seed, err)
            t = time.time()
            if meth == "exact":
                st = TM.fit_transformation_susie(X, y, error=err, L=5, max_iter=50)
            else:
                st = NT.fit_noisy_transformation_susie(X, yhat, se, error=err, L=5, max_iter=50,
                                                       method=None if meth == "default" else meth)
            dt = time.time() - t
            pip = 1 - np.prod(1 - np.stack([np.asarray(e.alpha) for e in st.single_effects]), 0)
            fs = st.family_state
            sweeps = len(fs.elbo_history) or len(fs.skl_history)
            out.append(f"{dt:6.1f}s sweeps {sweeps:2d} conv {st.converged!s:5s} causal PIP {np.round(pip[causal], 3)} max other {np.max(np.delete(pip, causal)):.3f}")
        name = fs.method if hasattr(fs, "method") else "exact"
        print(f"{err:10s} {meth:8s} ({name:9s}) cold: {out[0]}\n{'':31s} warm: {out[1]}", flush=True)
