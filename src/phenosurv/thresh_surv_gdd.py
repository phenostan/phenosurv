"""Threshold survival model with growing-degree-day (GDD) forcing."""

import os
from importlib.resources import files

import numpy as np
import pandas as pd
import stanli

from phenosurv._backends import make_backend
from phenosurv._data import load_data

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
        >>> events = pd.read_csv("tests/data/testdata_events.csv")
        >>> temps = pd.read_csv("tests/data/testdata_temps.csv")
        >>> model = ThreshSurvGDD().fit(
        ...     events, temps, site_year=["site", "year"], seed=1)
        >>> print(model.diagnose())
        >>> model.predict(seed=2, summarize=True)  # one row per plant
    """

    def __init__(self, backend: str = "stanli"):
        self.stan_file = files("phenosurv") / "stan" / "thresh-surv-gdd.stan"
        self._backend = make_backend(backend, self.stan_file)
        self.backend = self._backend.name
        self._predict_fn = None
        self._prepared = None
        self.fit_obj = None
        self.data = None
        self.genotypes = None
        self.site_year = None

    @property
    def model(self):
        """The backend's model object (for stanli, built when fitting)."""
        return self._backend.model

    def print_code(self):
        """Print the model's Stan code."""
        print(self.stan_file.read_text())

    def fit(
        self,
        data: pd.DataFrame | dict | str | os.PathLike,
        temps: pd.DataFrame | None = None,
        *,
        site_year: str | list[str] = "site_year",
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
            data (DataFrame | dict | str | PathLike): Either a DataFrame of
                events, one row per plant, with columns for its site-year,
                `genotype`, `precursor` day and `event` day (extra columns
                are allowed); or data already in the Stan layout, as a dict
                or a path to a JSON file. See the README's Data format.
            temps (DataFrame | None): Daily temperatures, one row per
                site-year per day, with columns for the site-year, `doy` and
                `temp`. Required with a DataFrame of events; not used with
                Stan-layout data.
            site_year (str | list[str]): Column, or columns, identifying a
                site-year in both data frames, e.g. ["site", "year"].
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
            TypeError: If the data are not of a supported type.
            ValueError: If the data are invalid (the message names the
                problem), or threading is requested with the stanli backend.
        """
        prepared = load_data(data, temps, site_year=site_year)
        data = prepared.stan
        if "threads_per_chain" in kwargs and self._backend.name == "cmdstan":
            data["use_threading"] = 1
        self.fit_obj = self._backend.sample(
            data,
            chains=chains,
            iter_warmup=iter_warmup,
            iter_sampling=iter_sampling,
            seed=seed,
            show_progress=show_progress,
            **kwargs,
        )
        self._prepared = prepared
        self.data = data
        self.genotypes = prepared.genotypes
        self.site_year = prepared.site_year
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
        data: pd.DataFrame | dict | str | os.PathLike | None = None,
        temps: pd.DataFrame | None = None,
        *,
        seed: int | None = None,
        summarize: bool = False,
        interval: float = 0.9,
    ) -> pd.DataFrame:
        """
        Predicts event days from the fitted posterior.

        For every posterior draw, each event gets a forcing threshold drawn
        from logistic(Psi0[genotype], sigma), and its predicted day is the
        first day on which forcing accumulated from its precursor day reaches
        that threshold (the last day of its temperature series if never
        reached). The day search is the model's own Stan function
        `predict_event_days`, called through stanli, so the model is not refit
        and the result does not depend on the backend used to fit.

        Args:
            data (DataFrame | dict | str | PathLike | None): Events to
                predict, in the same format as for `fit()` (with `temps` for
                a DataFrame). The event day may be omitted, since it is what
                is being predicted; if given, it is carried through to the
                summary as the observed day. Genotypes must be ones the model
                was fitted to. Defaults to the data the model was fitted to.
            temps (DataFrame | None): Daily temperatures, for a DataFrame of
                events. Site-years may be new ones.
            seed (int | None): Random seed for the threshold draws.
            summarize (bool): Return one row per event instead of every draw.
            interval (float): Width of the predictive interval reported when
                `summarize=True`, between 0 and 1 (0.9 gives the 5% and 95%
                quantiles).

        Returns:
            pd.DataFrame: With `summarize=False`, an integer table of
                predicted days with one row per posterior draw (index `draw`,
                chains concatenated) and one column per event, in the order
                of the input rows. Columns are a MultiIndex of the site-year
                column(s), `genotype` and the events' index (`event_id` if it
                has no name).
                With `summarize=True`, the input events (same index and
                columns) plus `pred_mean`, `pred_median`, `pred_lower` and
                `pred_upper`, the predictive mean, median and `interval`
                bounds. Days are in the same day numbers as the input.
        """
        self._check_is_fitted()
        if summarize and not 0 < interval < 1:
            raise ValueError(
                f"interval must be between 0 and 1 (exclusive); got {interval}."
            )
        if data is None:
            if temps is not None:
                raise TypeError("temps was given without data.")
            prepared = self._prepared
        else:
            prepared = load_data(
                data, temps, site_year=self.site_year,
                genotypes=self.genotypes, require_events=False,
            )
        stan = prepared.stan

        T_base = self._backend.draws(self.fit_obj, "T_base")
        Psi0 = self._backend.draws(self.fit_obj, "Psi0")
        sigma = self._backend.draws(self.fit_obj, "sigma")
        genotype = np.asarray(stan["genotype"], dtype=int) - 1

        # Noise is drawn in the user's row order, then put in Stan order.
        rng = np.random.default_rng(seed)
        noise = rng.logistic(size=(T_base.shape[0], genotype.size))
        noise = noise[:, prepared.order]
        thresholds = Psi0[:, genotype] + sigma[:, None] * noise

        if self._predict_fn is None:
            self._predict_fn = stanli.Function(
                "predict_event_days_draws",
                stan_code=self.stan_file.read_text(),
            )
        pred_stan = np.asarray(self._predict_fn(
            **{k: stan[k] for k in _INDEX_FIELDS},
            T_base=T_base,
            thresholds=thresholds,
        ), dtype=int) + prepared.offset
        pred = np.empty_like(pred_stan)
        pred[:, prepared.order] = pred_stan

        if not summarize:
            return pd.DataFrame(
                pred,
                index=pd.RangeIndex(pred.shape[0], name="draw"),
                columns=prepared.labels,
            )
        q = (1 - interval) / 2
        table = prepared.events.copy()
        table["pred_mean"] = pred.mean(axis=0)
        table["pred_median"] = np.median(pred, axis=0)
        table["pred_lower"] = np.quantile(pred, q, axis=0)
        table["pred_upper"] = np.quantile(pred, 1 - q, axis=0)
        table.attrs["interval"] = interval
        return table
