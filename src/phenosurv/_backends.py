"""Sampling backends: stanli (default, no C++ toolchain) and CmdStan (optional).

Each backend compiles a Stan program, samples it with NUTS and returns its
native fit object, plus a common way to read diagnostics, a summary table and
posterior draws. Model classes such as `ThreshSurvGDD` choose a backend and
never call stanli or cmdstanpy directly for these steps.
"""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Columns returned by `summary()` for every backend, in cmdstanpy's naming.
SUMMARY_COLUMNS = [
    "Mean", "MCSE", "StdDev", "5%", "50%", "95%",
    "ESS_bulk", "ESS_tail", "R_hat",
]
_MAX_SEED = 2**31 - 1


def cache_root() -> Path:
    """
    Per-user cache for compiled CmdStan models.

    Set PHENOSURV_CACHE_DIR to override. Otherwise %LOCALAPPDATA%/phenosurv
    on Windows and $XDG_CACHE_HOME/phenosurv (default ~/.cache/phenosurv)
    elsewhere.
    """
    if os.environ.get("PHENOSURV_CACHE_DIR"):
        return Path(os.environ["PHENOSURV_CACHE_DIR"])
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "phenosurv"
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "phenosurv"


def cmdstan_build_dir(code: str, cmdstan_path: str, prefix: str,
                      root: Path) -> Path:
    """
    Build directory for one model in one environment.

    A CmdStan executable links to libraries of the environment that built
    it, so builds are keyed by the model code, the CmdStan install and the
    Python environment (`sys.prefix`). Changing any of them gives a fresh
    build instead of reusing a stale one.
    """
    key = hashlib.sha256(
        "\0".join((code, str(cmdstan_path), str(prefix))).encode()
    ).hexdigest()[:16]
    return Path(root) / key


class _StanliBackend:
    """Runs models with stanli, which needs no compiler or CmdStan install."""

    name = "stanli"

    def __init__(self, stan_file):
        import stanli

        self._stanli = stanli
        self.code = stan_file.read_text()
        # stanli binds data when it builds a model, so the model itself is
        # built in `sample()`. Translating the program now still catches
        # Stan errors early, and takes milliseconds.
        stanli.stan_to_mir(self.code)
        self.model = None

    def sample(self, data, chains, iter_warmup, iter_sampling, seed,
               show_progress, **kwargs):
        if data.get("use_threading", 0) == 1 or "threads_per_chain" in kwargs:
            raise ValueError(
                "Within-chain threading is not supported with the stanli "
                "backend: stanli cannot parallelize this model's reduce_sum, "
                "so it would run serially. Set use_threading = 0 in the data "
                "(and drop threads_per_chain), or use "
                "ThreshSurvGDD(backend=\"cmdstan\")."
            )
        if seed is None:
            # Like CmdStan, sample with a fresh random seed unless given one
            # (stanli itself would default to seed=1).
            seed = int(np.random.default_rng().integers(_MAX_SEED))
        if not show_progress:
            kwargs.setdefault("refresh", 0)
        self.model = self._stanli.Model(stan_code=self.code, data=data)
        return self.model.sample(
            chains=chains, warmup=iter_warmup, samples=iter_sampling,
            seed=seed, **kwargs,
        )

    @staticmethod
    def diagnose(fit) -> str:
        return fit.diagnose()

    @staticmethod
    def summary(fit) -> pd.DataFrame:
        table = fit.summary().to_pandas().rename(columns={
            "mean": "Mean", "mcse_mean": "MCSE", "sd": "StdDev",
            "q5": "5%", "q50": "50%", "q95": "95%",
            "ess_bulk": "ESS_bulk", "ess_tail": "ESS_tail", "r_hat": "R_hat",
        })
        return table[SUMMARY_COLUMNS]

    @staticmethod
    def draws(fit, name) -> np.ndarray:
        return np.asarray(fit.stan_variable(name))


class _CmdStanBackend:
    """Runs models with CmdStan through cmdstanpy (optional extra)."""

    name = "cmdstan"

    def __init__(self, stan_file):
        try:
            import cmdstanpy
        except ImportError as e:
            raise ImportError(
                "backend=\"cmdstan\" needs the optional CmdStan support. "
                "Install it with  pip install \"phenosurv[cmdstan]\"  (plus "
                "CmdStan itself, e.g. conda install -c conda-forge cmdstan), "
                "or with pixi use  pixi run -e cmdstan ...  Otherwise use the "
                "default backend=\"stanli\", which needs no C++ toolchain."
            ) from e
        # Check for CmdStan before trying to compile, which would otherwise
        # fail with a less helpful error.
        try:
            cmdstan_path = cmdstanpy.cmdstan_path()
        except ValueError as e:
            raise RuntimeError(
                "backend=\"cmdstan\" needs CmdStan and a C++ toolchain, but "
                "cmdstanpy cannot find CmdStan. Install it with  conda install "
                "-c conda-forge cmdstan  or  python -m cmdstanpy.install_cmdstan"
                ", or use the default backend=\"stanli\"."
            ) from e
        self._cmdstanpy = cmdstanpy
        # cmdstanpy writes the executable next to the .stan file, so compile
        # a copy in a per-environment cache: the installed package may be
        # read-only, and environments must not share executables.
        code = stan_file.read_text()
        build_dir = cmdstan_build_dir(
            code, cmdstan_path, sys.prefix, cache_root()
        )
        build_dir.mkdir(parents=True, exist_ok=True)
        build_file = build_dir / stan_file.name
        if not build_file.is_file() or build_file.read_text() != code:
            build_file.write_text(code)
        self.model = cmdstanpy.CmdStanModel(stan_file=build_file)

    def sample(self, data, chains, iter_warmup, iter_sampling, seed,
               show_progress, **kwargs):
        return self.model.sample(
            data=data, chains=chains, iter_warmup=iter_warmup,
            iter_sampling=iter_sampling, seed=seed,
            show_progress=show_progress, **kwargs,
        )

    @staticmethod
    def diagnose(fit) -> str:
        return fit.diagnose()

    @staticmethod
    def summary(fit) -> pd.DataFrame:
        return fit.summary()[SUMMARY_COLUMNS]

    @staticmethod
    def draws(fit, name) -> np.ndarray:
        return np.asarray(fit.stan_variable(name))


BACKENDS = {b.name: b for b in (_StanliBackend, _CmdStanBackend)}


def make_backend(name, stan_file):
    """Returns the backend called `name` for `stan_file`."""
    if name not in BACKENDS:
        raise ValueError(
            f"Unknown backend {name!r}; choose one of {sorted(BACKENDS)}."
        )
    return BACKENDS[name](stan_file)
