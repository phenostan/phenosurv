# phenosurv <img src="assets/phenosurv-hex.png" align="right" width="140" alt="phenosurv hex logo" />

**phenosurv** is a Python interface to [phenostan](https://github.com/phenostan/phenostan), a set of Bayesian models for modeling when plants reach a phenological stage (for example flowering) from daily temperature. It lets ecologists fit those models to their own data, check the fit, conduct inference, and make predictions without writing reinventing Stan code. We also plan to develop an R interface to `phenostan`, `phenostanr`, as well as a website.

Most existing phenological modeling software in Python and R contain process models for trees (e.g. Uniforc, Sequential, etc.) and are fit with maximum likelihood or simulated annealing. Other phenological software are designed for use with remote sensing data or herbaria records. Instead, this package provides simple, reproducible access to advanced models purpose-built for field collected data including censoring, random effects, and sequential multi-stage data (e.g. emergece -> anthesis -> senescence). We plan to equip `phenostan` (and therefore `phenosurv`) with several models from recent methodological advances to address these challenges unique to phenological field observations of angiosperms, including:
- Thresholding Survival Models (Betancourt 2022) with process-based forcing kernels
  - Growing Degree Day (**This model currently available as `phenosurv.ThreshSurvGDD`**)
  - Wang & Engel (planned)
- Sequential Survival Models for multi-stage categorical phenology observations (planned)
  - Exponential hazards
  - Weibull hazards
  - Log Logistic hazards

> **Status:** early release (v0.1.0, not yet on PyPI). One model, `ThreshSurvGDD`, is available. The API is being built test-first and may change in later 0.x releases; see [CHANGELOG.md](CHANGELOG.md) for what changed in each release. This package started as part of a class project on software engineering for scientists. In this class, we are learning to use industry standard best practices and generative artificial intelligence (gen-A.I) tools in thoughtful ways to develop scientifc software. Review the AI-POLICY.md file to read more about our view on responsible gen-AI use in scientific software development.

### Model Overview

#### Thresholding Survival Model with GDD forcing kernel
`ThreshSurvGDD` is a *threshold survival model with growing-degree-day forcing*. From a starting day (the **precursor** event, e.g. planting), each day adds forcing `max(T − T_base, 0)` in degree-days. The event (eg flowering) happens on the day that accumulated forcing passes a threshold. The threshold varies from plant to plant: it is drawn from a logistic distribution centred on a genotype-specific requirement `Psi0[g]` with spread `sigma`, and genotype requirements share a common mean `Psi0_bar` and spread `tau_psi0`. The model estimates `T_base`, `Psi0`, `sigma` and the genotype-level parameters from observed precursor and event days. Use `ThreshSurvGDD().print_code()` to read the Stan source. The original source code, prior to modification, is from Betancourt (2022).

## Installation

`phenosurv` runs its models with [stanli](https://github.com/seantalts/stanli), a Stan interpreter that ships the Stan compiler, Stan Math and the NUTS sampler in one small Python wheel (about 11 MB). **No C++ compiler and no CmdStan install are needed.** Optionally, phenosurv can also run models with [CmdStan](https://mc-stan.org/docs/cmdstan-guide/) through [cmdstanpy](https://mc-stan.org/cmdstanpy/) (see [Optional: the CmdStan backend](#optional-the-cmdstan-backend)).

### Recommended: pixi

[pixi](https://pixi.sh) installs Python and every dependency at the versions pinned in `pixi.lock`. Nothing outside the project folder is changed. The environment needs about **0.5 GB** of disk space.

```sh
# 1. Install pixi (once per computer; restart the terminal afterwards)
curl -fsSL https://pixi.sh/install.sh | sh  # macOS / Linux
# powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 | iex"   # Windows

# 2. Get the code and build the environment
git clone https://github.com/phenostan/phenosurv.git
cd phenosurv
pixi install

# 3. Check it works
pixi run test       # test suite (CmdStan tests are skipped unless installed)
pixi run example    # worked example below; regenerates docs/figures/
```

Use `pixi run python ...` for single commands or enter the environment with `pixi shell` before running commands to work inside the environment. For those coming from `mamba` or `conda`, `pixi shell` is similar to running `conda activate this-environment.yml`.

### Alternative: pip

```sh
pip install git+https://github.com/phenostan/phenosurv.git          # latest
pip install "git+https://github.com/phenostan/phenosurv.git@v0.1.0" # a specific release
```

This installs phenosurv with stanli, numpy and pandas. Wheels for stanli exist for macOS, Linux and Windows, so nothing is compiled. The worked example also needs `matplotlib`.

### Optional: the CmdStan backend

`ThreshSurvGDD(backend="cmdstan")` runs the same model with CmdStan instead. CmdStan compiles each model to a C++ program, so it needs a C++ toolchain and about 1 GB more disk space. Most users don't need it. It is useful for comparing results with CmdStan, or for within-chain threading, which the stanli backend does not support for this model.

- **pixi:** `pixi run -e cmdstan python ...` (or `pixi run -e cmdstan test`) uses a second environment that adds CmdStan and its compiler from conda-forge.
- **pip/conda:** `pip install "phenosurv[cmdstan] @ git+https://github.com/phenostan/phenosurv.git"` adds cmdstanpy. CmdStan itself must also be installed. The simplest way is `conda install -c conda-forge cmdstan`, which includes the compiler. With plain pip, run `python -m cmdstanpy.install_cmdstan`. This needs a working C++ toolchain (Xcode Command Line Tools on macOS, `g++` and `make` on Linux, RTools on Windows).

phenosurv checks for cmdstanpy and CmdStan when you create the model, before compiling, and tells you what is missing. Compiled CmdStan models are cached per environment in `~/.cache/phenosurv` (`%LOCALAPPDATA%\phenosurv` on Windows). Set `PHENOSURV_CACHE_DIR` to change this.

## Quick start

```python
from phenosurv import ThreshSurvGDD

model = ThreshSurvGDD()                          # stanli backend; or ThreshSurvGDD(backend="cmdstan")
model.fit("tests/data/testdata.json", seed=1)    # dict or path to a JSON file; runs 4 MCMC chains
print(model.diagnose())                          # sampler health check
print(model.summary())                           # pandas DataFrame of posterior summaries
pred = model.predict(new_data, seed=2)           # (n_draws, N) array of predicted event days
```

| Method | What it does | Returns |
| --- | --- | --- |
| `ThreshSurvGDD(backend="stanli")` | Sets up the model. `backend="cmdstan"` checks for and compiles with CmdStan instead | the model |
| `print_code()` | Prints the Stan model | `None` |
| `fit(data, chains=4, iter_warmup=1000, iter_sampling=1000, seed=None, show_progress=True, **kwargs)` | Draws posterior samples with NUTS. Calling it again replaces the previous fit. Extra arguments go to the backend's sampler with its own names: [`stanli.Model.sample`](https://github.com/seantalts/stanli/blob/main/python/README.md#api-reference) (e.g. `delta`, `max_depth`) or [`CmdStanModel.sample`](https://mc-stan.org/cmdstanpy/api.html#cmdstanpy.CmdStanModel.sample) (e.g. `adapt_delta`, `max_treedepth`) | `self` |
| `diagnose()` | Checks divergences, tree depth, E-BFMI, R-hat and effective sample size | `str` |
| `summary()` | Mean, MCSE, SD, 5/50/95% quantiles, bulk and tail ESS, and R-hat for every quantity. Same columns for both backends | `pandas.DataFrame` |
| `predict(data=None, seed=None)` | Predicts event days for new data (`events` may be omitted) or, by default, for the fitted data | `numpy` int array, shape `(n_draws, N)`: rows are posterior draws, columns are events in the order of `data` |

The backend's own fit object is available as `model.fit_obj` (a `stanli.Fit` or `cmdstanpy.CmdStanMCMC`), for example for `model.fit_obj.to_arviz()` (stanli) or ArviZ's `from_cmdstanpy` (CmdStan).

Planned (see issue #2): `posterior()`, `visualize()`, `report()`.

### Data format

Data is a dict (or JSON file) in the layout the Stan program expects. Site-years have different numbers of days and events, so each kind of value is concatenated into one flat array, and `*_start_idxs` give where each site-year begins. **All indices and day numbers are 1-based**, since Stan counts from 1.

| Field | Shape | Meaning |
| --- | --- | --- |
| `N_site_years` | int | Number of site-years (one site in one year = 1) |
| `obs_temps` | `N_obs_temps` | Daily mean temperature (°C) for every site-year, concatenated |
| `N_days`, `temp_start_idxs` | `N_site_years` | Days in each site-year, and where its temperatures start in `obs_temps` |
| `N` | int | Number of events (e.g. individual plants) |
| `precursor_events`, `events` | `N` | Day of year forcing starts (e.g. planting) and the event happens (e.g. flowering). Grouped by site-year |
| `N_events`, `event_start_idxs` | `N_site_years` | Events in each site-year, and where they start in the event arrays |
| `N_geno`, `genotype` | int, `N` | Number of genotypes, and the genotype (1..`N_geno`) of each event |
| `N_temp_grid`, `temp_grid` | int, `N_temp_grid` | Temperatures at which to report the fitted forcing curve |
| `use_threading`, `grainsize` | int, int | Within-chain parallelism. Use `0` and `1`. Threading (`use_threading = 1`) needs the CmdStan backend; the stanli backend raises an error |

`tests/data/testdata.json` is a complete example, simulated by `scripts/simulate_testdata.py` from the known parameter values in `tests/data/testdata_truth.json`.

## Worked example

[`examples/worked_example.py`](examples/worked_example.py) fits the model to the simulated test data, checks the fit and predicts flowering under a warmer climate. Run it with `pixi run example`. Below is a condensed version; the script also makes the figures.

```python
import json
import numpy as np
from phenosurv import ThreshSurvGDD

data = json.load(open("tests/data/testdata.json"))

model = ThreshSurvGDD().fit(data, seed=1)
print(model.diagnose())
print(model.summary().loc[["T_base", "sigma", "Psi0[1]", "Psi0[2]", "Psi0[3]"]])

pred_obs = model.predict(seed=2)            # retrodict the observed events

warm = {k: v for k, v in data.items() if k != "events"}
warm["obs_temps"] = [t + 2.0 for t in data["obs_temps"]]
pred_warm = model.predict(warm, seed=3)     # new data: same sites and plantings, +2 °C
```

**The data.** Four site-years of daily temperature (top of each panel) and, below it, one row per plant: two plants of each of three genotypes, each drawn as a bar from planting (the precursor) to flowering (the event). The shaded area is the forcing the model accumulates, degrees above `T_base` each day. Flowering comes later in the cooler site-years 3 and 4, because forcing builds up more slowly there.

![Daily temperature per site-year with each plant's planting-to-flowering interval](docs/figures/data.png)

**Diagnostics.** `diagnose()` reports no divergent transitions, satisfactory tree depth, E-BFMI, effective sample size and R-hat ("No problems detected"). Some *"Scale parameter is inf"* messages appear at the start of warmup. These are normal: the sampler tries extreme values while it adapts and reports the rejected proposals. Pass `show_messages=False` to `fit()` to hide them (stanli backend).

**Parameter recovery.** Because the data were simulated, we know the true values. The posterior for each parameter contains its true value:

![Posterior histograms for T_base, sigma and Psi0 with true values marked](docs/figures/posterior.png)

| Parameter | True | Posterior mean (SD) |
| --- | --- | --- |
| `T_base` (°C) | 5.0 | 5.2 (0.8) |
| `sigma` (degree-days) | 40 | 38 (8) |
| `Psi0[1]` | 1021 | 1008 (66) |
| `Psi0[2]` | 1060 | 1073 (66) |
| `Psi0[3]` | 759 | 758 (51) |

**Retrodictive check.** Predicting the data the model was fitted to shows whether it reproduces what was observed. Observed flowering days fall near the 1:1 line, and 23 of 24 lie inside their 90% predictive intervals (about 22 would be expected):

![Observed against predicted flowering day with 90% intervals](docs/figures/retrodictive.png)

**Predicting new data.** With every day 2 °C warmer, the model predicts earlier flowering for every plant: a median of about 10 to 12 days earlier for genotypes 1 and 2, and 6 days earlier for genotype 3, which needs less forcing. Cooler site-years shift more, because a 2 °C rise is a larger fraction of their daily forcing.

![Predicted flowering day under observed and +2 °C temperatures, per event](docs/figures/prediction.png)


## Project layout

```
src/phenosurv/thresh_surv_gdd.py   ThreshSurvGDD class (the Python API)
src/phenosurv/_backends.py         stanli and CmdStan sampling backends
src/phenosurv/stan/                Stan models vendored from phenostan; do not edit (see CONTRIBUTING)
tests/                             unittest suite and simulated test data
examples/worked_example.py         the worked example above
scripts/                           test-data simulator and model sync tool
```

## Contributing and code review

Read [CONTRIBUTING.md](CONTRIBUTING.md) before reviewing or changing code. It covers the development setup, the test-first workflow the project follows, and what reviewers should look for.
