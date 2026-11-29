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
import pandas as pd
from phenosurv import ThreshSurvGDD

events = pd.read_csv("tests/data/testdata_events.csv")   # one row per plant
temps = pd.read_csv("tests/data/testdata_temps.csv")     # one row per site-year day

model = ThreshSurvGDD()                          # stanli backend; or ThreshSurvGDD(backend="cmdstan")
model.fit(events, temps, site_year=["site", "year"], seed=1)   # runs 4 MCMC chains
print(model.diagnose())                          # sampler health check
print(model.summary())                           # pandas DataFrame of posterior summaries
model.predict(seed=2, summarize=True)            # one row per plant: observed day, predictive median and 90% interval
model.predict(new_events, new_temps, seed=2)     # every posterior draw for new data (draws x plants)
```

| Method | What it does | Returns |
| --- | --- | --- |
| `ThreshSurvGDD(backend="stanli")` | Sets up the model. `backend="cmdstan"` checks for and compiles with CmdStan instead | the model |
| `print_code()` | Prints the Stan model | `None` |
| `fit(data, temps=None, site_year="site_year", chains=4, iter_warmup=1000, iter_sampling=1000, seed=None, show_progress=True, **kwargs)` | Checks the data (see [Data format](#data-format)), then draws posterior samples with NUTS. Calling it again replaces the previous fit. `data` is a DataFrame of events (or Stan-layout data); arguments after `temps` are keyword-only. Extra arguments go to the backend's sampler with its own names: [`stanli.Model.sample`](https://github.com/seantalts/stanli/blob/main/python/README.md#api-reference) (e.g. `delta`, `max_depth`) or [`CmdStanModel.sample`](https://mc-stan.org/cmdstanpy/api.html#cmdstanpy.CmdStanModel.sample) (e.g. `adapt_delta`, `max_treedepth`) | `self` |
| `diagnose()` | Checks divergences, tree depth, E-BFMI, R-hat and effective sample size | `str` |
| `summary()` | Mean, MCSE, SD, 5/50/95% quantiles, bulk and tail ESS, and R-hat for every quantity. Same columns for both backends | `pandas.DataFrame` |
| `predict(data=None, temps=None, seed=None, summarize=False, interval=0.9)` | Predicts event days for new data (the `event` column may be omitted) or, by default, for the fitted data. Site-years may be new; genotypes must be ones the model was fitted to | `pandas.DataFrame`, see [Predictions](#predictions) |
| `genotypes` (attribute) | Genotype labels in model order: `Psi0[g]` in `summary()` belongs to `model.genotypes[g - 1]` | `list` |

The backend's own fit object is available as `model.fit_obj` (a `stanli.Fit` or `cmdstanpy.CmdStanMCMC`), for example for `model.fit_obj.to_arviz()` (stanli) or ArviZ's `from_cmdstanpy` (CmdStan).

Planned (see issue #2): `posterior()`, `visualize()`, `report()`.

### Data format

`fit()` and `predict()` take two tidy tables (pandas DataFrames), the way you would record the data in the field:

**`events`: one row per plant** (or other individual)

| Column | Meaning |
| --- | --- |
| site-year column(s) | Which site-year the plant grew in. One column (default name `site_year`) or several, e.g. `site_year=["site", "year"]`. Any labels (text or numbers) |
| `genotype` | The plant's genotype. Any labels; `model.genotypes` lists them in model order (sorted) |
| `precursor` | Day forcing starts (e.g. planting), as a whole day number such as day of year |
| `event` | Day the event happened (e.g. flowering); must be after `precursor`. Required by `fit()`, optional for `predict()` |
| anything else | Allowed and kept (e.g. a plant id or treatment). They are carried through to `predict(summarize=True)` |

The index of `events` labels each plant in the predictions, so setting a plant id as the index (`events.set_index("plant")`) is useful. It must be unique.

**`temps`: one row per site-year per day**

| Column | Meaning |
| --- | --- |
| site-year column(s) | Same column(s) as in `events` |
| `doy` | Day number, in the same units as `precursor` and `event` |
| `temp` | Daily mean temperature (°C) |

```
events                                          temps
site  year  plant  genotype  precursor  event   site  year  doy   temp
A     2024  P01    G1        136        202     A     2024    1   0.41
A     2024  P02    G1        132        188     A     2024    2   2.38
...                                             ...
```

Each site-year needs a temperature for every day from its first to its last day, with no gaps or duplicates. The series does not have to start on day 1, but it must cover every plant's precursor and event day. Rows can be in any order, and site-years in `temps` without any plants are ignored. Every day number is a whole number, but it can be stored as a float (e.g. `152.0`), which is how pandas reads a column with missing values.

phenosurv checks all of this before running Stan and raises a `TypeError` or `ValueError` that names the column, site-year, day or row at fault. For example, if day 201 of site A in 2024 is missing:

```
ValueError: temps has a gap in the temperatures for site-year ('A', 2024): missing day(s) 201. Each site-year
needs one temperature for every day from its first to its last day; fill or interpolate gaps first.
```

Behind the scenes, phenosurv converts the two tables to the layout the Stan program expects (temperatures of all site-years concatenated into one array, events grouped by site-year, start indices into both, genotype codes `1..N_geno` and day numbers counted from the start of each temperature series). It converts the predictions back to your day numbers and rows. `model.data` holds the converted Stan data.

`tests/data/testdata_events.csv` and `tests/data/testdata_temps.csv` are a complete example, simulated by `scripts/simulate_testdata.py` from the known parameter values in `tests/data/testdata_truth.json`.

<details>
<summary>Advanced: data already in the Stan layout</summary>

`fit()` and `predict()` also accept the Stan program's own data layout, as a dict or a path to a JSON file (`tests/data/testdata.json` is the test data in this layout). It is checked the same way, including that the start indices agree with the counts. In predictions its site-years are numbered from 1, genotypes are their codes and events are labelled `event_id` from 0. **All indices and day numbers are 1-based**, since Stan counts from 1.

| Field | Shape | Meaning |
| --- | --- | --- |
| `N_site_years` | int | Number of site-years (one site in one year = 1) |
| `obs_temps` | `N_obs_temps` | Daily mean temperature (°C) for every site-year, concatenated |
| `N_days`, `temp_start_idxs` | `N_site_years` | Days in each site-year, and where its temperatures start in `obs_temps` |
| `N` | int | Number of events (e.g. individual plants) |
| `precursor_events`, `events` | `N` | Day forcing starts (e.g. planting) and the event happens (e.g. flowering), counted from the first day of the site-year's temperatures. Grouped by site-year. `events` is optional for `predict()` |
| `N_events`, `event_start_idxs` | `N_site_years` | Events in each site-year, and where they start in the event arrays |
| `N_geno`, `genotype` | int, `N` | Number of genotypes, and the genotype (1..`N_geno`) of each event |
| `N_temp_grid`, `temp_grid` | int, `N_temp_grid` | Optional. Temperatures at which to report the fitted forcing curve (default: whole degrees spanning the data) |
| `use_threading`, `grainsize` | int, int | Optional, default `0` and `1`. Within-chain parallelism (`use_threading = 1`) needs the CmdStan backend; the stanli backend raises an error. With tidy data, passing `threads_per_chain` to `fit()` with the CmdStan backend turns it on |

</details>

### Predictions

`predict()` returns predicted event days in the same day numbers as the input, as a pandas DataFrame in one of two shapes.

**Every draw** (default): one row per posterior draw (index `draw`, chains concatenated) and one column per plant, in the order of the `events` rows. The columns are labelled with a MultiIndex of the site-year column(s), `genotype` and the `events` index:

```python
>>> model.predict(seed=2)          # events indexed by plant
site        A               ...
year     2024               ...
genotype   G1        G2     ...
plant     P01  P02  P03  P04 ...
draw
0         193  191  203  193 ...
1         191  196  197  197 ...
```

Use this for anything beyond a summary, for example `pred.xs("G1", level="genotype", axis=1)` for one genotype or `pred.to_numpy()` for a plain `(n_draws, n_plants)` array.

**Summary** (`summarize=True`): one row per plant, with the `events` table (same index and columns, so the observed `event` is included when given) plus the predictive `pred_mean`, `pred_median`, and `pred_lower` and `pred_upper`, the bounds of the central `interval` (default 0.9, so the 5% and 95% quantiles):

```python
>>> model.predict(seed=2, summarize=True)
      site  year genotype  precursor  event   pred_mean  pred_median  pred_lower  pred_upper
plant
P01      A  2024       G1        136    202  192.2      192.0        186.0       199.0
...
```

## Worked example

[`examples/worked_example.py`](examples/worked_example.py) fits the model to the simulated test data, checks the fit and predicts flowering under a warmer climate. Run it with `pixi run example`. Below is a condensed version; the script also makes the figures.

```python
import pandas as pd
from phenosurv import ThreshSurvGDD

events = pd.read_csv("tests/data/testdata_events.csv").set_index("plant")
temps = pd.read_csv("tests/data/testdata_temps.csv")

model = ThreshSurvGDD().fit(events, temps, site_year=["site", "year"], seed=1)
print(model.diagnose())
print(model.genotypes)                      # ['G1', 'G2', 'G3']: Psi0[1] is G1, ...
print(model.summary().loc[["T_base", "sigma", "Psi0[1]", "Psi0[2]", "Psi0[3]"]])

# Retrodict the observed events: one row per plant with its observed day
# and the predictive median and 90% interval.
pred_obs = model.predict(seed=2, summarize=True)

# New data: same sites and plantings, every day 2 °C warmer.
warm_temps = temps.assign(temp=temps["temp"] + 2.0)
pred_warm = model.predict(events.drop(columns="event"), warm_temps,
                          seed=3, summarize=True)
print((pred_warm["pred_median"] - pred_obs["pred_median"]).groupby(events["genotype"]).median())
```

**The data.** Two sites in each of two years. Each panel shows the site-year's daily temperature and, below it, one row per plant: two plants of each of three genotypes, each drawn as a bar from planting (the precursor) to flowering (the event). The shaded area is the forcing the model accumulates, degrees above `T_base` each day. Flowering comes later at the cooler site B, because forcing builds up more slowly there.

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

**Retrodictive check.** Predicting the data the model was fitted to shows whether it reproduces what was observed. With `summarize=True` the observed day sits next to its prediction, so the check is one line: `((pred_obs.event >= pred_obs.pred_lower) & (pred_obs.event <= pred_obs.pred_upper)).sum()`. Observed flowering days fall near the 1:1 line, and 23 of 24 lie inside their 90% predictive intervals (about 22 would be expected):

![Observed against predicted flowering day with 90% intervals](docs/figures/retrodictive.png)

**Predicting new data.** With every day 2 °C warmer, the model predicts earlier flowering for every plant: a median of about 10 to 12 days earlier for genotypes 1 and 2, and 6 days earlier for genotype 3, which needs less forcing. Plants at the cooler site B shift more, because a 2 °C rise is a larger fraction of their daily forcing.

![Predicted flowering day under observed and +2 °C temperatures, per event](docs/figures/prediction.png)


## Project layout

```
src/phenosurv/thresh_surv_gdd.py   ThreshSurvGDD class (the Python API)
src/phenosurv/_data.py             input checks and conversion to the Stan data layout
src/phenosurv/_backends.py         stanli and CmdStan sampling backends
src/phenosurv/stan/                Stan models vendored from phenostan; do not edit (see CONTRIBUTING)
tests/                             unittest suite and simulated test data
examples/worked_example.py         the worked example above
scripts/                           test-data simulator and model sync tool
```

## Contributing and code review

Read [CONTRIBUTING.md](CONTRIBUTING.md) before reviewing or changing code. It covers the development setup, the test-first workflow the project follows, and what reviewers should look for.
