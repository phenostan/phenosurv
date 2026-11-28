"""Sampling backends: stanli (default, no C++ toolchain) and CmdStan (optional).

Each backend compiles a Stan program, samples it with NUTS and returns its
native fit object, plus a common way to read diagnostics, a summary table and
posterior draws. Model classes such as `ThreshSurvGDD` choose a backend and
never call stanli or cmdstanpy directly for these steps.
"""

import numpy as np
import pandas as pd

# Columns returned by `summary()` for every backend, in cmdstanpy's naming.
SUMMARY_COLUMNS = [
    "Mean", "MCSE", "StdDev", "5%", "50%", "95%",
    "ESS_bulk", "ESS_tail", "R_hat",
]
_MAX_SEED = 2**31 - 1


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
            cmdstanpy.cmdstan_path()
        except ValueError as e:
            raise RuntimeError(
                "backend=\"cmdstan\" needs CmdStan and a C++ toolchain, but "
                "cmdstanpy cannot find CmdStan. Install it with  conda install "
                "-c conda-forge cmdstan  or  python -m cmdstanpy.install_cmdstan"
                ", or use the default backend=\"stanli\"."
            ) from e
        self._cmdstanpy = cmdstanpy
        self.model = cmdstanpy.CmdStanModel(stan_file=stan_file)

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
