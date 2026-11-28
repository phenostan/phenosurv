"""Tests for the input data layer (issues #16 and #21).

`fit()` and `predict()` take tidy data frames, one row per plant and one row
per site-year day, and convert them to the flat, concatenated layout the Stan
program expects. Data in the Stan layout (a dict or a JSON file) is still
accepted. Either way, bad input must fail in Python with an error that names
the problem, before Stan runs.

None of these tests sample: fitting is replaced with a mock that records the
Stan data it would have been given.
"""

import copy
import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from phenosurv import ThreshSurvGDD
from phenosurv._data import prepare_data

DATA_DIR = Path("tests", "data")
TEST_JSON = DATA_DIR / "testdata.json"
EVENTS_CSV = DATA_DIR / "testdata_events.csv"
TEMPS_CSV = DATA_DIR / "testdata_temps.csv"
SITE_YEAR = ["site", "year"]

# Stan data fields that must be identical for the tidy and Stan-layout inputs.
STAN_FIELDS = (
    "N_site_years", "N_obs_temps", "obs_temps", "temp_start_idxs", "N_days",
    "N", "precursor_events", "events", "N_geno", "genotype",
    "event_start_idxs", "N_events", "use_threading", "grainsize",
)


def load_json():
    with open(TEST_JSON) as f:
        return json.load(f)


def load_tidy():
    return pd.read_csv(EVENTS_CSV), pd.read_csv(TEMPS_CSV)


def small_tidy():
    """Two site-years of 10 days at 15 C; three plants, two genotypes."""
    temps = pd.DataFrame({
        "site_year": ["a"] * 10 + ["b"] * 10,
        "doy": list(range(1, 11)) * 2,
        "temp": [15.0] * 20,
    })
    events = pd.DataFrame({
        "site_year": ["a", "b", "a"],
        "genotype": ["x", "y", "y"],
        "precursor": [2, 3, 1],
        "event": [6, 9, 8],
    })
    return events, temps


class _RecordingMixin:
    """Fits with a mocked sampler and keeps the Stan data it received."""

    def fit_and_capture(self, *args, **kwargs):
        model = ThreshSurvGDD()
        with mock.patch.object(model._backend, "sample") as sample:
            model.fit(*args, **kwargs)
        sample.assert_called_once()
        return model, sample.call_args.args[0]

    def assert_fails_before_stan(self, error, pattern, *args, **kwargs):
        model = ThreshSurvGDD()
        with mock.patch.object(model._backend, "sample") as sample:
            with self.assertRaisesRegex(error, pattern):
                model.fit(*args, **kwargs)
        sample.assert_not_called()


# --- Tidy input (#16) ---------------------------------------------------------

class TestTidyInput(_RecordingMixin, unittest.TestCase):

    def test_tidy_data_matches_stan_layout(self):
        events, temps = load_tidy()
        _, stan = self.fit_and_capture(events, temps, site_year=SITE_YEAR)
        expected = load_json()
        for field in STAN_FIELDS:
            with self.subTest(field=field):
                np.testing.assert_allclose(stan[field], expected[field])

    def test_stan_data_has_a_temperature_grid(self):
        events, temps = load_tidy()
        _, stan = self.fit_and_capture(events, temps, site_year=SITE_YEAR)
        self.assertEqual(stan["N_temp_grid"], len(stan["temp_grid"]))
        self.assertGreater(stan["N_temp_grid"], 1)
        self.assertLessEqual(min(stan["temp_grid"]), min(temps["temp"]))
        self.assertGreaterEqual(max(stan["temp_grid"]), max(temps["temp"]))

    def test_single_site_year_column(self):
        events, temps = small_tidy()
        _, stan = self.fit_and_capture(events, temps)   # default "site_year"
        self.assertEqual(stan["N_site_years"], 2)
        self.assertEqual(stan["N_days"], [10, 10])

    def test_events_are_grouped_by_site_year(self):
        # Rows are a, b, a: Stan needs each site-year's events together.
        events, temps = small_tidy()
        _, stan = self.fit_and_capture(events, temps)
        self.assertEqual(stan["N_events"], [2, 1])
        self.assertEqual(stan["event_start_idxs"], [1, 3])
        self.assertEqual(stan["precursor_events"], [2, 1, 3])
        self.assertEqual(stan["events"], [6, 8, 9])

    def test_genotype_labels_are_coded_in_sorted_order(self):
        events, temps = small_tidy()
        model, stan = self.fit_and_capture(events, temps)
        self.assertEqual(model.genotypes, ["x", "y"])
        self.assertEqual(stan["N_geno"], 2)
        self.assertEqual(stan["genotype"], [1, 2, 2])   # a/x, a/y, b/y

    def test_genotypes_from_stan_layout_are_their_codes(self):
        model, _ = self.fit_and_capture(load_json())
        self.assertEqual(model.genotypes, [1, 2, 3])

    def test_temperature_rows_may_be_in_any_order(self):
        events, temps = small_tidy()
        _, ordered = self.fit_and_capture(events, temps)
        shuffled = temps.sample(frac=1, random_state=1)
        _, stan = self.fit_and_capture(events, shuffled)
        self.assertEqual(stan["obs_temps"], ordered["obs_temps"])
        self.assertEqual(stan["N_days"], ordered["N_days"])

    def test_temperature_series_may_start_after_day_one(self):
        # Days 101..110 instead of 1..10: Stan counts from the first day of
        # each series, so the days are shifted by 100 behind the scenes.
        events, temps = small_tidy()
        temps["doy"] += 100
        events[["precursor", "event"]] += 100
        _, stan = self.fit_and_capture(events, temps)
        self.assertEqual(stan["N_days"], [10, 10])
        self.assertEqual(stan["precursor_events"], [2, 1, 3])
        self.assertEqual(stan["events"], [6, 8, 9])

    def test_site_years_without_events_are_dropped(self):
        events, temps = small_tidy()
        extra = temps[temps.site_year == "a"].assign(site_year="c")
        _, stan = self.fit_and_capture(events, pd.concat([temps, extra]))
        self.assertEqual(stan["N_site_years"], 2)

    def test_extra_event_columns_are_allowed(self):
        events, temps = small_tidy()
        events["plant"] = ["p1", "p2", "p3"]
        events["notes"] = ["", "late", ""]
        self.fit_and_capture(events, temps)

    def test_float_day_columns_holding_whole_numbers_are_accepted(self):
        events, temps = small_tidy()
        events["precursor"] = events["precursor"].astype(float)
        temps["doy"] = temps["doy"].astype(float)
        _, stan = self.fit_and_capture(events, temps)
        self.assertEqual(stan["precursor_events"], [2, 1, 3])

    def test_fit_does_not_mutate_inputs(self):
        events, temps = small_tidy()
        before = events.copy(), temps.copy()
        self.fit_and_capture(events, temps)
        pd.testing.assert_frame_equal(events, before[0])
        pd.testing.assert_frame_equal(temps, before[1])

    def test_threads_per_chain_turns_on_threading_for_cmdstan(self):
        events, temps = small_tidy()
        model = ThreshSurvGDD()
        model._backend.name = "cmdstan"     # no CmdStan needed: sampler mocked
        with mock.patch.object(model._backend, "sample") as sample:
            model.fit(events, temps, threads_per_chain=2)
        self.assertEqual(sample.call_args.args[0]["use_threading"], 1)


# --- Validation of tidy input (#16, #21) --------------------------------------

class TestTidyValidation(_RecordingMixin, unittest.TestCase):

    def setUp(self):
        self.events, self.temps = small_tidy()

    def check(self, error, pattern, events=None, temps=None, **kwargs):
        events = self.events if events is None else events
        temps = self.temps if temps is None else temps
        self.assert_fails_before_stan(error, pattern, events, temps, **kwargs)

    def test_temps_required_with_events_frame(self):
        self.assert_fails_before_stan(TypeError, "temps", self.events)

    def test_temps_must_be_a_data_frame(self):
        self.check(TypeError, "temps", temps=self.temps.to_dict())

    def test_temps_not_allowed_with_stan_layout(self):
        self.assert_fails_before_stan(
            TypeError, "temps", load_json(), self.temps
        )

    def test_missing_event_column_is_named(self):
        for column in ("site_year", "genotype", "precursor", "event"):
            with self.subTest(column=column):
                self.check(ValueError, rf"events.*'{column}'",
                           events=self.events.drop(columns=column))

    def test_missing_temps_column_is_named(self):
        for column in ("site_year", "doy", "temp"):
            with self.subTest(column=column):
                self.check(ValueError, rf"temps.*'{column}'",
                           temps=self.temps.drop(columns=column))

    def test_custom_site_year_columns_must_exist(self):
        self.check(ValueError, "'site'", site_year=["site", "year"])

    def test_empty_frames(self):
        self.check(ValueError, "events.*no rows", events=self.events.iloc[:0])
        self.check(ValueError, "temps.*no rows", temps=self.temps.iloc[:0])

    def test_missing_values_in_events(self):
        for column in ("site_year", "genotype", "precursor", "event"):
            with self.subTest(column=column):
                events = self.events.astype(object)
                events.loc[1, column] = None
                self.check(ValueError, rf"missing.*'{column}'", events=events)

    def test_missing_temperature(self):
        temps = self.temps.copy()
        temps.loc[3, "temp"] = np.nan
        self.check(ValueError, r"missing.*temp.*'a'.*4", temps=temps)

    def test_non_numeric_temperature(self):
        temps = self.temps.astype({"temp": object})
        temps.loc[3, "temp"] = "warm"
        self.check(ValueError, "temp.*numeric", temps=temps)

    def test_non_whole_day_numbers(self):
        events = self.events.astype({"precursor": float})
        events.loc[0, "precursor"] = 2.5
        self.check(ValueError, "precursor.*whole", events=events)
        temps = self.temps.astype({"doy": float})
        temps.loc[0, "doy"] = 1.5
        self.check(ValueError, "doy.*whole", temps=temps)

    def test_duplicate_days(self):
        temps = pd.concat([self.temps, self.temps.iloc[[4]]])
        self.check(ValueError, r"duplicate.*'a'.*5", temps=temps)

    def test_gap_in_days(self):
        temps = self.temps.drop(index=4)          # day 5 of site-year a
        self.check(ValueError, r"gap.*'a'.*5", temps=temps)

    def test_event_must_follow_precursor(self):
        events = self.events.copy()
        events.loc[0, "event"] = events.loc[0, "precursor"]
        self.check(ValueError, "after.*precursor", events=events)

    def test_event_site_year_must_have_temperatures(self):
        events = self.events.copy()
        events.loc[0, "site_year"] = "zz"
        self.check(ValueError, r"temperature.*'zz'", events=events)

    def test_days_must_lie_within_temperature_series(self):
        events = self.events.copy()
        events.loc[0, "event"] = 11              # series ends on day 10
        self.check(ValueError, "event.*day 10", events=events)
        temps = self.temps.copy()
        temps["doy"] += 1                         # series starts on day 2
        events = self.events.copy()               # plant 3 planted on day 1
        self.check(ValueError, "precursor.*day 2", events=events, temps=temps)

    def test_duplicate_event_index(self):
        events = self.events.set_axis([0, 0, 1])
        self.check(ValueError, "index.*unique", events=events)


# --- Validation of Stan-layout input (#21) ------------------------------------

class TestStanLayoutValidation(_RecordingMixin, unittest.TestCase):

    def setUp(self):
        self.data = load_json()

    def check(self, pattern, data, error=ValueError):
        self.assert_fails_before_stan(error, pattern, data)

    def test_list_is_rejected(self):                    # review case 1
        self.check("dict", [1, 2, 3], error=TypeError)

    def test_empty_dict_is_rejected(self):              # review case 2
        self.check("missing", {})

    def test_wrong_start_indices_are_rejected(self):    # review case 3
        self.data["event_start_idxs"] = [1, 2, 3, 4]
        self.check("event_start_idxs", self.data)

    def test_wrong_temperature_start_indices(self):
        self.data["temp_start_idxs"] = [1, 2, 3, 4]
        self.check("temp_start_idxs", self.data)

    def test_json_path_is_validated(self):
        import tempfile
        self.data["event_start_idxs"] = [1, 2, 3, 4]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "bad.json")
            path.write_text(json.dumps(self.data))
            self.check("event_start_idxs", str(path))

    def test_missing_key_is_named(self):
        for key in ("obs_temps", "N_days", "genotype", "events"):
            with self.subTest(key=key):
                data = copy.deepcopy(self.data)
                del data[key]
                self.check(f"missing.*{key}", data)

    def test_zero_sizes(self):
        for key in ("N_site_years", "N", "N_geno"):
            with self.subTest(key=key):
                data = copy.deepcopy(self.data)
                data[key] = 0
                self.check(key, data)

    def test_array_lengths_must_match_counts(self):
        cases = {
            "obs_temps": self.data["obs_temps"][:-1],
            "precursor_events": self.data["precursor_events"][:-1],
            "events": self.data["events"][:-1],
            "genotype": self.data["genotype"][:-1],
            "N_days": self.data["N_days"][:-1],
            "N_events": self.data["N_events"][:-1],
        }
        for key, value in cases.items():
            with self.subTest(key=key):
                data = copy.deepcopy(self.data)
                data[key] = value
                self.check(key, data)

    def test_counts_must_agree(self):
        for key, value in (("N", 23), ("N_obs_temps", 1459)):
            with self.subTest(key=key):
                data = copy.deepcopy(self.data)
                data[key] = value
                self.check(key, data)

    def test_genotype_out_of_range(self):
        self.data["genotype"][0] = 4                    # N_geno = 3
        self.check("genotype", self.data)
        self.data["genotype"][0] = 0
        self.check("genotype", self.data)

    def test_day_values_out_of_range(self):
        cases = (
            ("precursor_events", 0, 0),
            ("events", 0, 400),                         # N_days = 365
            ("events", 0, 100),                         # before its precursor
        )
        for key, index, value in cases:
            with self.subTest(key=key, value=value):
                data = copy.deepcopy(self.data)
                data[key][index] = value
                self.check(key, data)

    def test_non_integer_values(self):
        self.data["genotype"][0] = 1.5
        self.check("genotype", self.data)

    def test_valid_stan_layout_still_fits(self):
        _, stan = self.fit_and_capture(self.data)
        for field in STAN_FIELDS:
            self.assertEqual(stan[field], self.data[field])


# --- Prediction inputs --------------------------------------------------------

class TestPredictInputValidation(unittest.TestCase):
    """predict() validates its data too; a fit is faked so nothing samples."""

    def setUp(self):
        self.events, self.temps = small_tidy()
        self.model = ThreshSurvGDD()
        with mock.patch.object(self.model._backend, "sample"):
            self.model.fit(self.events, self.temps)

    def test_event_column_is_optional(self):
        prepared = prepare_data(
            self.events.drop(columns="event"), self.temps,
            genotypes=self.model.genotypes, require_events=False,
        )
        self.assertNotIn("events", prepared.stan)

    def test_unknown_genotype_is_rejected(self):
        events = self.events.copy()
        events.loc[0, "genotype"] = "new"
        with self.assertRaisesRegex(ValueError, "genotype.*'new'"):
            self.model.predict(events, self.temps)

    def test_temps_required_with_events_frame(self):
        with self.assertRaisesRegex(TypeError, "temps"):
            self.model.predict(self.events)

    def test_missing_values_in_optional_event_column_are_allowed(self):
        events = self.events.astype({"event": float})
        events.loc[0, "event"] = np.nan
        prepare_data(events, self.temps, genotypes=self.model.genotypes,
                     require_events=False)


if __name__ == "__main__":
    unittest.main()
