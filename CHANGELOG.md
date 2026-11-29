# Changelog

All notable changes to phenosurv are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/). Until 1.0, minor releases may
change the API.

## [Unreleased]

## [0.1.0] - 2026-11-28

First release.

### Added

- `ThreshSurvGDD`, a thresholding survival model with growing-degree-day
  forcing, adapted from Betancourt (2022).
- `fit()` checks the data, then samples with NUTS. Extra keyword arguments go
  to the backend's sampler.
- `diagnose()` checks divergences, tree depth, E-BFMI, R-hat and effective
  sample size.
- `summary()` returns posterior summaries as a pandas DataFrame, with the same
  columns for both backends.
- `predict()` predicts event days for the fitted data or for new data, which
  may include new site-years. It returns every posterior draw by default, or
  with `summarize=True` one row per event with the predictive mean, median and
  interval.
- `print_code()` prints the Stan source, and the `genotypes` attribute maps
  `Psi0[g]` back to the genotype labels.
- `fit()` and `predict()` accept tidy data: an `events` DataFrame (one row per
  plant) and a `temps` DataFrame (one row per site-year per day). A site-year
  can be a single column or span several columns. Data already in the Stan
  layout (a dict or JSON file) is still accepted.
- All input is checked in Python before Stan runs, and each error names the
  column, site-year, day or row that caused it.
- The default backend is stanli, which needs no C++ compiler. There is an
  optional CmdStan backend (`backend="cmdstan"`, installed with the `cmdstan`
  extra) that caches compiled models per user.
- Stan models are vendored from phenostan at a pinned commit (`main` @
  `1d101a7`). `pixi run sync-models` updates them.
- A pixi environment with a committed lock file, and a `unittest` suite that
  runs in GitHub Actions.
- A worked example (`examples/worked_example.py`) using simulated test data.

[Unreleased]: https://github.com/phenostan/phenosurv/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/phenostan/phenosurv/releases/tag/v0.1.0
