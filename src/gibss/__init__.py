import os
import warnings

import jax

jax.config.update("jax_enable_x64", True)


def enable_compilation_cache(path: str | None = None) -> str:
    """Enable JAX's persistent (on-disk) compilation cache.

    XLA compilations are keyed by computation + shapes, so a fresh process /
    repeated run with the same shapes skips recompilation. Pure performance --
    no effect on results.

    Path resolution: explicit `path` arg, else $GIBSS_JAX_CACHE_DIR, else
    ~/.cache/gibss/jax. `min_compile_time_secs` is set to 0 because the gibss
    kernels compile in well under JAX's 1s default threshold (they would
    otherwise never be cached).
    """
    if path is None:
        path = os.environ.get("GIBSS_JAX_CACHE_DIR") or os.path.join(
            os.path.expanduser("~"), ".cache", "gibss", "jax"
        )
    jax.config.update("jax_compilation_cache_dir", path)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    return path


# Off by default; opt in with GIBSS_USE_JAX_CACHE=1. Persisting XLA
# compilations to disk is a side effect the user should choose deliberately.
if os.environ.get("GIBSS_USE_JAX_CACHE", "").lower() in ("1", "true", "yes"):
    try:
        enable_compilation_cache()
    except OSError as err:
        # Never let cache setup break import (e.g. unwritable home dir).
        warnings.warn(f"gibss: JAX compilation cache disabled ({err})", stacklevel=2)

from ._logistic_intercept import _logistic_intercept
from .cox_poisson import fit_cox_susie
from .history import History, Snapshot
from .lehmann_twogroup import fit_lehmann_twogroup_susie
from .linear import fit_linear_susie
from .methods import PRESETS, fit_glm_susie
from .noisy_transformation import (
    fit_latent_ordinal_susie,
    fit_noisy_transformation_susie,
)
from .proportional_odds import fit_proportional_odds_susie
from .transformation import fit_transformation_susie
from .twogroup import fit_twogroup_susie

__all__ = [
    "PRESETS",
    "History",
    "Snapshot",
    "_logistic_intercept",
    "enable_compilation_cache",
    "fit_cox_susie",
    "fit_glm_susie",
    "fit_latent_ordinal_susie",
    "fit_lehmann_twogroup_susie",
    "fit_linear_susie",
    "fit_noisy_transformation_susie",
    "fit_proportional_odds_susie",
    "fit_transformation_susie",
    "fit_twogroup_susie",
]
