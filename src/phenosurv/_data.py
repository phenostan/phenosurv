"""Input data: validation and conversion to the layout the Stan program needs.

Users give `fit()` and `predict()` two tidy data frames:

    events   one row per plant (or other individual): its site-year, genotype,
             precursor day (e.g. planting) and event day (e.g. flowering)
    temps    one row per site-year per day: the day number and the daily mean
             temperature

The Stan program instead needs every site-year's temperatures concatenated
into one flat array, the events grouped by site-year, start indices into both,
1-based genotype codes and day numbers counted from the first day of each
temperature series. `prepare_data` builds that and remembers how to map the
results back onto the user's rows. Data already in the Stan layout (a dict or
a JSON file) is validated by `validate_stan_data` and then goes through the
same path, so both inputs give the same checks and labelled output.

Everything here raises TypeError or ValueError naming the offending column,
key, site-year or day, before Stan runs (issue #21).
"""

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

EVENT_COLUMNS = ("genotype", "precursor", "event")
TEMP_COLUMNS = ("doy", "temp")
# Label of an event in predict() output when the events frame's index has no
# name, and the index name used for Stan-layout input.
EVENT_ID = "event_id"


@dataclass
class PreparedData:
    """Stan data plus what is needed to label results by the user's rows."""

    stan: dict              # data for the Stan program
    events: pd.DataFrame    # the user's events, in their order and index
    labels: pd.MultiIndex   # one label per event: site-year, genotype, id
    order: np.ndarray       # order[k] = user's row position of Stan event k
    offset: np.ndarray      # day offset of each Stan event (user day - Stan day)
    genotypes: list         # genotype labels; Stan code g is genotypes[g - 1]
    site_year: list         # column(s) identifying a site-year


def load_data(data, temps=None, *, site_year="site_year", genotypes=None,
              require_events=True) -> PreparedData:
    """
    Validates `data` and converts it to Stan data.

    Args:
        data: A DataFrame of events (then `temps` is required), or Stan-layout
            data as a dict or a path to a JSON file.
        temps: DataFrame of daily temperatures, for a DataFrame of events.
        site_year: Column name, or list of names, identifying a site-year in
            both frames. Ignored for Stan-layout data.
        genotypes: Genotype labels the model was fitted with, when predicting.
            None (fitting) takes them from the data.
        require_events: Whether the event day is required (fitting) or
            optional (predicting).
    """
    if isinstance(data, pd.DataFrame):
        if temps is None:
            raise TypeError(
                "temps is required when data is a DataFrame of events: pass "
                "the daily temperatures as a second DataFrame, e.g. "
                "fit(events, temps)."
            )
        return prepare_data(data, temps, site_year=site_year,
                            genotypes=genotypes, require_events=require_events)

    if isinstance(data, (str, os.PathLike)):
        with open(data) as f:
            data = json.load(f)
    if not isinstance(data, Mapping):
        raise TypeError(
            "data must be a pandas DataFrame of events (with temps), or "
            "Stan-layout data as a dict or a path to a JSON file; got "
            f"{type(data).__name__}."
        )
    if temps is not None:
        raise TypeError(
            "temps is only used with a DataFrame of events. Stan-layout data "
            "already holds the temperatures (obs_temps)."
        )
    stan = validate_stan_data(data, require_events=require_events)
    events, temps = _stan_to_tidy(stan)
    if genotypes is None:
        genotypes = list(range(1, stan["N_geno"] + 1))
    prepared = prepare_data(events, temps, site_year="site_year",
                            genotypes=genotypes, require_events=require_events)
    for key in ("N_temp_grid", "temp_grid", "use_threading", "grainsize"):
        if key in stan:
            prepared.stan[key] = stan[key]
    return prepared


# --- Tidy data frames ---------------------------------------------------------

def prepare_data(events, temps, *, site_year="site_year", genotypes=None,
                 require_events=True) -> PreparedData:
    """Validates tidy `events` and `temps` frames and builds the Stan data."""
    site_year = _site_year_columns(site_year)
    if not isinstance(events, pd.DataFrame):
        raise TypeError(
            f"events must be a pandas DataFrame; got {type(events).__name__}."
        )
    if not isinstance(temps, pd.DataFrame):
        raise TypeError(
            f"temps must be a pandas DataFrame; got {type(temps).__name__}."
        )
    event_cols = [*site_year, "genotype", "precursor"]
    if require_events:
        event_cols.append("event")
    _require_columns(events, "events", event_cols)
    _require_columns(temps, "temps", [*site_year, *TEMP_COLUMNS])
    for frame, name in ((events, "events"), (temps, "temps")):
        if len(frame) == 0:
            raise ValueError(f"{name} has no rows.")
    if not events.index.is_unique:
        raise ValueError(
            "The events index must be unique, since it labels each event in "
            "predict() output. Use events.reset_index(drop=True), or set a "
            "unique id column (e.g. a plant id) as the index."
        )
    _require_complete(events, "events", event_cols)
    _require_complete(temps, "temps", [*site_year, "doy"])

    series = _temperature_series(temps, site_year)

    # Events: site-year of each row, checked against the temperature series.
    keys = _keys(events, site_year)
    unknown = sorted({k for k in keys if k not in series}, key=repr)
    if unknown:
        raise ValueError(
            "events has site-year(s) with no temperatures in temps: "
            + _show(unknown)
        )
    first = np.array([series[k]["first"] for k in keys])
    last = np.array([series[k]["last"] for k in keys])
    precursor = _whole_numbers(events["precursor"], "events", "precursor")
    _check_days(precursor, "precursor", first, last, keys, events.index)
    use_event = require_events
    if use_event:
        event = _whole_numbers(events["event"], "events", "event")
        _check_days(event, "event", first, last, keys, events.index)
        early = event <= precursor
        if early.any():
            raise ValueError(
                "The event day must be after the precursor day, but is not "
                f"for events row(s) {_show(events.index[early])}."
            )

    # Genotypes: labels -> 1-based codes.
    observed = list(pd.unique(events["genotype"]))
    if genotypes is None:
        try:
            genotypes = sorted(observed)
        except TypeError:           # labels that cannot be ordered
            genotypes = observed
        genotypes = [_py(g) for g in genotypes]
    code = {g: i + 1 for i, g in enumerate(genotypes)}
    new = [g for g in observed if g not in code]
    if new:
        raise ValueError(
            f"events has genotype(s) the model was not fitted to: {_show(new)}. "
            f"Fitted genotypes: {_show(genotypes)}."
        )
    geno = np.array([code[g] for g in events["genotype"]], dtype=int)

    # Stan order: events grouped by site-year (in temps order), stably.
    rank = {k: i for i, k in enumerate(series)}
    sy = np.array([rank[k] for k in keys])
    order = np.argsort(sy, kind="stable")
    used = list(dict.fromkeys(sy[order]))               # site-years with events
    used_keys = [list(series)[i] for i in used]
    obs_temps = np.concatenate([series[k]["temp"] for k in used_keys])
    n_days = [len(series[k]["temp"]) for k in used_keys]
    n_events = [int((sy == i).sum()) for i in used]
    offset = first[order] - 1

    stan = {
        "N_site_years": len(used),
        "N_obs_temps": len(obs_temps),
        "obs_temps": obs_temps.tolist(),
        "temp_start_idxs": _start_idxs(n_days),
        "N_days": n_days,
        "N": len(events),
        "precursor_events": (precursor[order] - offset).tolist(),
        "N_geno": len(genotypes),
        "genotype": geno[order].tolist(),
        "event_start_idxs": _start_idxs(n_events),
        "N_events": n_events,
        "use_threading": 0,
        "grainsize": 1,
    }
    if use_event:
        stan["events"] = (event[order] - offset).tolist()
    grid = np.arange(math.floor(obs_temps.min()),
                     math.ceil(obs_temps.max()) + 1, dtype=float)
    if len(grid) < 2:
        grid = np.array([grid[0], grid[0] + 1.0])
    stan["temp_grid"] = grid.tolist()
    stan["N_temp_grid"] = len(grid)

    index = events.index
    ids = [index.get_level_values(i) for i in range(index.nlevels)]
    id_names = [n if n is not None else EVENT_ID for n in index.names]
    labels = pd.MultiIndex.from_arrays(
        [events[c] for c in site_year] + [events["genotype"]] + ids,
        names=[*site_year, "genotype", *id_names],
    )
    return PreparedData(
        stan=stan, events=events.copy(), labels=labels, order=order,
        offset=offset, genotypes=list(genotypes), site_year=site_year,
    )


def _site_year_columns(site_year) -> list:
    cols = [site_year] if isinstance(site_year, str) else list(site_year)
    if not cols or not all(isinstance(c, str) for c in cols):
        raise TypeError(
            "site_year must be a column name or a list of column names, "
            'e.g. "site_year" or ["site", "year"].'
        )
    return cols


def _require_columns(frame, name, columns):
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(
            f"{name} is missing column(s) {_show(missing)}. It has columns "
            f"{_show(list(frame.columns))}. See the README's Data format "
            "section; site-year columns are set with site_year=."
        )


def _require_complete(frame, name, columns):
    for c in columns:
        bad = frame[c].isna().to_numpy()
        if bad.any():
            raise ValueError(
                f"{name} has missing values in column {c!r}, in row(s) "
                f"{_show(frame.index[bad])}."
            )


def _whole_numbers(values, name, column) -> np.ndarray:
    """Integer array from a column of whole numbers (e.g. 152 or 152.0)."""
    numbers = pd.to_numeric(values, errors="coerce")
    bad = numbers.isna() & values.notna()
    if bad.any():
        raise ValueError(
            f"{name} column {column!r} must be numeric; found "
            f"{_show(values[bad].unique()[:5])}."
        )
    numbers = numbers.to_numpy(dtype=float)
    fractional = numbers != np.round(numbers)
    if fractional.any():
        raise ValueError(
            f"{name} column {column!r} must hold whole day numbers; found "
            f"{_show(numbers[fractional][:5])}."
        )
    return numbers.astype(np.int64)


def _temperature_series(temps, site_year) -> dict:
    """Checked daily temperatures per site-year, keyed in temps order."""
    doy = _whole_numbers(temps["doy"], "temps", "doy")
    temp = pd.to_numeric(temps["temp"], errors="coerce")
    bad = temp.isna() & temps["temp"].notna()
    if bad.any():
        raise ValueError(
            "temps column 'temp' must be numeric; found "
            f"{_show(temps['temp'][bad].unique()[:5])}."
        )
    temp = temp.to_numpy(dtype=float)
    keys = _keys(temps, site_year)
    rows = {}
    for i, k in enumerate(keys):
        rows.setdefault(k, []).append(i)

    series = {}
    for k, idx in rows.items():
        days, values = doy[idx], temp[idx]
        sort = np.argsort(days, kind="stable")
        days, values = days[sort], values[sort]
        dup = np.unique(days[1:][days[1:] == days[:-1]])
        if dup.size:
            raise ValueError(
                f"temps has duplicate days for site-year {k!r}: "
                f"day(s) {_show(dup)}."
            )
        gaps = np.setdiff1d(np.arange(days[0], days[-1] + 1), days)
        if gaps.size:
            raise ValueError(
                f"temps has a gap in the temperatures for site-year {k!r}: "
                f"missing day(s) {_show(gaps)}. Each site-year needs one "
                "temperature for every day from its first to its last day; "
                "fill or interpolate gaps first."
            )
        missing = ~np.isfinite(values)
        if missing.any():
            raise ValueError(
                f"temps has missing temperature ('temp') for site-year {k!r} "
                f"on day(s) {_show(days[missing])}. Fill or interpolate gaps "
                "first."
            )
        series[k] = {"first": int(days[0]), "last": int(days[-1]),
                     "temp": values}
    return series


def _check_days(days, column, first, last, keys, index):
    for bad, side, bound in ((days < first, "before the first", first),
                             (days > last, "after the last", last)):
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"events: the {column} day {days[i]} in row {_show([index[i]])} "
                f"(site-year {keys[i]!r}) is {side} temperature day, day "
                f"{bound[i]}. {int(bad.sum())} row(s) are affected: "
                f"{_show(index[bad])}."
            )


def _keys(frame, cols) -> list:
    """Site-year key of each row: the value, or a tuple for several columns."""
    if len(cols) == 1:
        return frame[cols[0]].tolist()
    return list(zip(*(frame[c].tolist() for c in cols)))


def _start_idxs(counts) -> list:
    return (1 + np.concatenate([[0], np.cumsum(counts)[:-1]])).astype(int).tolist()


def _py(value):
    """Plain Python scalar from a NumPy one, for readable labels."""
    return value.item() if isinstance(value, np.generic) else value


def _show(values, limit=10) -> str:
    values = [_py(v) for v in values]
    text = ", ".join(repr(v) for v in values[:limit])
    return text + (f", ... ({len(values)} in all)" if len(values) > limit else "")


# --- Stan-layout data ---------------------------------------------------------

_STAN_SCALARS = ("N_site_years", "N", "N_geno")
_STAN_REQUIRED = (
    "N_site_years", "obs_temps", "temp_start_idxs", "N_days",
    "N", "precursor_events", "N_geno", "genotype",
    "event_start_idxs", "N_events",
)


def validate_stan_data(data, require_events=True) -> dict:
    """
    Checks Stan-layout data for internal consistency.

    Returns a copy with NumPy arrays for the array fields. Raises ValueError
    naming the key for missing keys, zero sizes, array lengths that disagree
    with their counts, start indices that disagree with the counts, and
    values out of range.
    """
    required = _STAN_REQUIRED + (("events",) if require_events else ())
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(
            f"Stan-layout data is missing required key(s) {_show(missing, 50)}. "
            "See the README's Data format section, or pass tidy events and "
            "temps data frames instead."
        )
    d = dict(data)
    for k in _STAN_SCALARS:
        d[k] = _int_scalar(d[k], k)
        if d[k] < 1:
            raise ValueError(f"{k} must be at least 1; got {d[k]}.")
    for k in ("temp_start_idxs", "N_days", "event_start_idxs", "N_events",
              "precursor_events", "genotype", "events"):
        if k in d:          # `events` is optional when predicting
            d[k] = _int_array(d[k], k)
    d["obs_temps"] = _float_array(d["obs_temps"], "obs_temps")

    n_sy, n = d["N_site_years"], d["N"]
    for k in ("N_days", "N_events", "temp_start_idxs", "event_start_idxs"):
        _check_length(d, k, n_sy, "N_site_years")
    for k, what in (("N_days", "day"), ("N_events", "event")):
        if (d[k] < 1).any():
            raise ValueError(f"{k} must be at least 1 for every site-year "
                             f"(each site-year needs at least one {what}).")
    n_obs = int(d["N_days"].sum())
    if "N_obs_temps" in d:
        d["N_obs_temps"] = _int_scalar(d["N_obs_temps"], "N_obs_temps")
        if d["N_obs_temps"] != n_obs:
            raise ValueError(f"N_obs_temps = {d['N_obs_temps']}, but N_days "
                             f"sums to {n_obs}.")
    _check_length(d, "obs_temps", n_obs, "sum(N_days)")
    if int(d["N_events"].sum()) != n:
        raise ValueError(f"N = {n}, but N_events sums to "
                         f"{int(d['N_events'].sum())}.")
    for k in ("precursor_events", "genotype", "events"):
        if k in d:
            _check_length(d, k, n, "N")
    for k, counts in (("temp_start_idxs", "N_days"),
                      ("event_start_idxs", "N_events")):
        expected = _start_idxs(d[counts])
        if d[k].tolist() != expected:
            raise ValueError(
                f"{k} must be {expected} (where each site-year starts, from "
                f"the cumulative sum of {counts}, 1-based); got "
                f"{d[k].tolist()}."
            )

    g = d["genotype"]
    if ((g < 1) | (g > d["N_geno"])).any():
        raise ValueError(f"genotype values must be between 1 and N_geno = "
                         f"{d['N_geno']}; got {_show(np.unique(g))}.")
    n_days = np.repeat(d["N_days"], d["N_events"])
    p = d["precursor_events"]
    if ((p < 1) | (p > n_days)).any():
        raise ValueError("precursor_events must be between 1 and N_days of "
                         "their site-year.")
    if "events" in d:
        e = d["events"]
        if (e > n_days).any():
            raise ValueError("events must not exceed N_days of their "
                             "site-year.")
        if (e <= p).any():
            raise ValueError("events must be after precursor_events, but are "
                             f"not at position(s) {_show(np.flatnonzero(e <= p) + 1)} "
                             "(1-based).")
    if "use_threading" in d and d["use_threading"] not in (0, 1):
        raise ValueError("use_threading must be 0 or 1.")
    if "grainsize" in d and _int_scalar(d["grainsize"], "grainsize") < 1:
        raise ValueError("grainsize must be at least 1.")
    if "temp_grid" in d:
        grid = _float_array(d["temp_grid"], "temp_grid")
        if len(grid) != d.get("N_temp_grid", len(grid)):
            raise ValueError("N_temp_grid must equal the length of temp_grid.")
    return d


def _int_scalar(value, key) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) \
            or value != int(value):
        raise ValueError(f"{key} must be a whole number; got {value!r}.")
    return int(value)


def _int_array(value, key) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a list of whole numbers.") from None
    if arr.ndim != 1 or not np.isfinite(arr).all() or (arr != np.round(arr)).any():
        raise ValueError(f"{key} must be a list of whole numbers.")
    return arr.astype(np.int64)


def _float_array(value, key) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a list of numbers.") from None
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError(f"{key} must be a list of finite numbers.")
    return arr


def _check_length(d, key, expected, what):
    if len(d[key]) != expected:
        raise ValueError(f"{key} has {len(d[key])} values, but {what} = "
                         f"{expected}.")


def _stan_to_tidy(d):
    """Validated Stan-layout data as tidy (events, temps) frames."""
    sy = np.arange(1, d["N_site_years"] + 1)
    temps = pd.DataFrame({
        "site_year": np.repeat(sy, d["N_days"]),
        "doy": np.concatenate([np.arange(1, n + 1) for n in d["N_days"]]),
        "temp": d["obs_temps"],
    })
    events = pd.DataFrame({
        "site_year": np.repeat(sy, d["N_events"]),
        "genotype": d["genotype"],
        "precursor": d["precursor_events"],
    })
    if "events" in d:
        events["event"] = d["events"]
    events.index.name = EVENT_ID
    return events, temps
