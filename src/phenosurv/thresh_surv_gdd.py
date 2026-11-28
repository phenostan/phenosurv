"""Threshold survival model with growing-degree-day (GDD) forcing."""

import json
import os
from importlib.resources import files

import numpy as np
import pandas as pd
import stanli

from phenosurv._backends import make_backend

# Data fields the Stan prediction function needs to locate each event.
_INDEX_FIELDS = (
    "obs_temps", "temp_start_idxs", "N_days",
    "precursor_events", "event_start_idxs", "N_events",
)


class ThreshSurvGDD:
    """
    Threshold survival model with growing-degree-day forcing.

    From each plant's precursor day (e.g. planting), every day adds forcing
    max(T - T_base, 0) degree-days, and the event (e.g. flowering) happens
    on the day accumulated forcing crosses a plant-specific threshold.

    Args:
        backend (str): "stanli" (default) runs the model with stanli, which
            needs no C++ toolchain. "cmdstan" uses CmdStan through cmdstanpy;
            it needs the optional extra (pip install "phenosurv[cmdstan]")
            and CmdStan, and is checked and compiled here, before fitting.

    Example:
        >>> model = ThreshSurvGDD().fit("tests/data/testdata.json", seed=1)
        >>> print(model.diagnose())
        >>> pred = model.predict(seed=2)   # (n_draws, N) predicted event days
    """

    def __init__(self, backend: str = "stanli"):
        self.stan_file = files("phenosurv") / "stan" / "thresh-surv-gdd.stan"
        self._backend = make_backend(backend, self.stan_file)
        self.backend = self._backend.name
        self._predict_fn = None
        self.fit_obj = None
        self.data = None

    @property
    def model(self):
        """The backend's model object (for stanli, built when fitting)."""
        return self._backend.model

    def print_code(self):
        """Print the model's Stan code."""
        print(self.stan_file.read_text())

    def fit(
        self,
        data: dict | str | os.PathLike,
        chains: int = 4,
        iter_warmup: int = 1000,
        iter_sampling: int = 1000,
        seed: int | None = None,
        show_progress: bool = True,
        **kwargs,
    ):
        """
        Fits the model to `data` with the No-U-Turn Sampler (NUTS).

        Calling `fit()` again replaces the previous fit.

        Args:
            data (dict | str | PathLike): Data dict, or a path to a JSON file,
                in the layout described in the README.
            chains (int): Number of MCMC chains.
            iter_warmup (int): Warmup iterations per chain.
            iter_sampling (int): Sampling iterations (draws) per chain.
            seed (int | None): Random seed, for reproducible fits.
            show_progress (bool): Show sampler progress.
            **kwargs: Passed to the backend's sampler, with that backend's
                argument names: stanli.Model.sample (e.g. `delta`,
                `max_depth`) or cmdstanpy.CmdStanModel.sample (e.g.
                `adapt_delta`, `max_treedepth`).

        Returns:
            self: The instance, so methods can be chained.

        Raises:
            ValueError: If threading is requested with the stanli backend.
        """
        data = self._load_data(data)
        self.fit_obj = self._backend.sample(
            data,
            chains=chains,
            iter_warmup=iter_warmup,
            iter_sampling=iter_sampling,
            seed=seed,
            show_progress=show_progress,
            **kwargs,
        )
        self.data = data
        return self

    def _check_is_fitted(self):
        """Raises RuntimeError unless the model has been fitted."""
        if self.fit_obj is None:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")

    def diagnose(self) -> str:
        """
        Checks whether the sampler ran well enough to trust the results:
        divergences, tree depth, E-BFMI, R-hat and effective sample size.

        Returns:
            str: The backend's diagnostic report.
        """
        self._check_is_fitted()
        return self._backend.diagnose(self.fit_obj)

    def summary(self) -> pd.DataFrame:
        """
        Summarizes the posterior distribution of every model quantity.

        Returns:
            pd.DataFrame: One row per quantity, with the same columns for
                every backend: Mean, MCSE, StdDev, 5%, 50%, 95%, ESS_bulk,
                ESS_tail, R_hat.
        """
        self._check_is_fitted()
        return self._backend.summary(self.fit_obj)

    def predict(
        self,
        data: dict | str | os.PathLike | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """
        Predicts event days (day of year) from the fitted posterior.

        For every posterior draw, each event gets a forcing threshold drawn
        from logistic(Psi0[genotype], sigma), and its predicted day is the
        first day on which forcing accumulated from its precursor day reaches
        that threshold (the last day of its site-year if never reached). The
        day search is the model's own Stan function `predict_event_days`,
        called through stanli, so the model is not refit and the result does
        not depend on the backend used to fit.

        Args:
            data (dict | str | PathLike | None): Data in the same format as
                for `fit()`. `events` may be omitted, since it is what is
                being predicted. Defaults to the data the model was fitted to.
            seed (int | None): Random seed for the threshold draws.

        Returns:
            np.ndarray: Integer array of shape (n_draws, N). Rows are
                posterior draws (chains concatenated); columns are events, in
                the order they appear in `data`.
        """
        self._check_is_fitted()
        data = self._load_data(self.data if data is None else data)

        T_base = self._backend.draws(self.fit_obj, "T_base")
        Psi0 = self._backend.draws(self.fit_obj, "Psi0")
        sigma = self._backend.draws(self.fit_obj, "sigma")
        genotype = np.asarray(data["genotype"], dtype=int) - 1

        rng = np.random.default_rng(seed)
        noise = rng.logistic(size=(T_base.shape[0], genotype.size))
        thresholds = Psi0[:, genotype] + sigma[:, None] * noise

        if self._predict_fn is None:
            self._predict_fn = stanli.Function(
                "predict_event_days_draws",
                stan_code=self.stan_file.read_text(),
            )
        pred = self._predict_fn(
            **{k: data[k] for k in _INDEX_FIELDS},
            T_base=T_base,
            thresholds=thresholds,
        )
        return np.asarray(pred, dtype=int)

    @staticmethod
    def _load_data(data) -> dict:
        """Returns a shallow copy of `data` as a dict, reading it if a JSON path."""
        if isinstance(data, (str, os.PathLike)):
            with open(data) as f:
                return json.load(f)
        return dict(data)
