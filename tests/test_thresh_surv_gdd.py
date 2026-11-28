"""Tests for the ThreshSurvGDD model class (threshold survival model, GDD forcing).

Behaviour shared by every backend lives in `FittedModelTests`, which runs once
per backend. CmdStan is optional, so its tests are skipped when cmdstanpy or
CmdStan is not installed.
"""

import contextlib
import importlib.util
import inspect
import io
import json
import os
import sys
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from phenosurv import ThreshSurvGDD

TEST_DATA = Path("tests", "data", "testdata.json")
EVENTS_CSV = Path("tests", "data", "testdata_events.csv")
TEMPS_CSV = Path("tests", "data", "testdata_temps.csv")
PRED_COLUMNS = ["pred_mean", "pred_median", "pred_lower", "pred_upper"]
SUMMARY_COLUMNS = [
    "Mean", "MCSE", "StdDev", "5%", "50%", "95%",
    "ESS_bulk", "ESS_tail", "R_hat",
]
FIT_ARGS = dict(
    chains=2, iter_warmup=300, iter_sampling=300, seed=1997,
    show_progress=False,
)


def _cmdstan_available():
    if importlib.util.find_spec("cmdstanpy") is None:
        return False
    import cmdstanpy
    try:
        cmdstanpy.cmdstan_path()
    except ValueError:
        return False
    return True


CMDSTAN_AVAILABLE = _cmdstan_available()
needs_cmdstan = unittest.skipUnless(
    CMDSTAN_AVAILABLE, "cmdstanpy and CmdStan are not installed"
)


def _load_test_data():
    with open(TEST_DATA) as f:
        return json.load(f)


class TestThreshSurvGDDClass(unittest.TestCase):

    def test_is_a_class(self):
        self.assertTrue(inspect.isclass(ThreshSurvGDD))

    def test_can_instantiate_without_data(self):
        # Inspecting the Stan code should not require data.
        self.assertIsInstance(ThreshSurvGDD(), ThreshSurvGDD)

    def test_default_backend_is_stanli(self):
        self.assertEqual(ThreshSurvGDD().backend, "stanli")

    def test_unknown_backend_raises(self):
        with self.assertRaisesRegex(ValueError, "backend"):
            ThreshSurvGDD(backend="pystan")

    @needs_cmdstan
    def test_cmdstan_backend_compiles_cmdstanmodel(self):
        import cmdstanpy
        m = ThreshSurvGDD(backend="cmdstan")
        self.assertEqual(m.backend, "cmdstan")
        self.assertIsInstance(m.model, cmdstanpy.CmdStanModel)
        self.assertIsNotNone(m.model.exe_file)


class TestCmdStanBackendChecks(unittest.TestCase):
    """backend="cmdstan" must fail early, with install advice, when missing."""

    def test_missing_cmdstanpy_raises_import_error(self):
        # A None entry in sys.modules makes `import cmdstanpy` fail.
        with mock.patch.dict(sys.modules, {"cmdstanpy": None}):
            with self.assertRaisesRegex(ImportError, r"phenosurv\[cmdstan\]"):
                ThreshSurvGDD(backend="cmdstan")

    def test_missing_cmdstanpy_does_not_affect_stanli(self):
        with mock.patch.dict(sys.modules, {"cmdstanpy": None}):
            self.assertEqual(ThreshSurvGDD().backend, "stanli")

    @unittest.skipUnless(
        importlib.util.find_spec("cmdstanpy"), "cmdstanpy is not installed"
    )
    def test_missing_cmdstan_raises_before_compiling(self):
        import cmdstanpy
        with mock.patch.object(
            cmdstanpy, "cmdstan_path", side_effect=ValueError("no CmdStan")
        ), mock.patch.object(cmdstanpy, "CmdStanModel") as compile_model:
            with self.assertRaisesRegex(RuntimeError, "CmdStan"):
                ThreshSurvGDD(backend="cmdstan")
            compile_model.assert_not_called()


class TestCmdStanBuildCache(unittest.TestCase):
    """CmdStan executables link to their environment's libraries, so each
    environment (and model version) needs its own build, outside the
    possibly read-only package directory."""

    def setUp(self):
        from phenosurv._backends import cmdstan_build_dir
        self.build_dir = cmdstan_build_dir
        self.root = Path("cache-root")
        self.args = dict(code="model {}", cmdstan_path="/cmdstan-2.40",
                         prefix="/envs/a", root=self.root)

    def test_same_inputs_give_same_directory(self):
        self.assertEqual(
            self.build_dir(**self.args), self.build_dir(**self.args)
        )

    def test_directory_is_under_cache_root(self):
        self.assertEqual(self.build_dir(**self.args).parent, self.root)

    def test_directory_changes_with_environment_cmdstan_or_model(self):
        base = self.build_dir(**self.args)
        for key, value in (
            ("prefix", "/envs/b"),
            ("cmdstan_path", "/cmdstan-2.41"),
            ("code", "model { }"),
        ):
            with self.subTest(changed=key):
                self.assertNotEqual(
                    self.build_dir(**dict(self.args, **{key: value})), base
                )

    @needs_cmdstan
    def test_executable_is_built_in_cache_not_package(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"PHENOSURV_CACHE_DIR": tmp}
        ):
            exe = Path(ThreshSurvGDD(backend="cmdstan").model.exe_file)
            self.assertTrue(exe.resolve().is_relative_to(Path(tmp).resolve()))
            self.assertTrue(exe.is_file())


class TestStanliThreading(unittest.TestCase):

    def setUp(self):
        self.data = _load_test_data()

    def test_use_threading_raises_with_stanli(self):
        self.data["use_threading"] = 1
        with self.assertRaisesRegex(ValueError, "threading"):
            ThreshSurvGDD().fit(self.data, **FIT_ARGS)

    def test_threads_per_chain_raises_with_stanli(self):
        with self.assertRaisesRegex(ValueError, "threading"):
            ThreshSurvGDD().fit(self.data, threads_per_chain=2, **FIT_ARGS)


class TestThreshSurvGDDPrintCode(unittest.TestCase):

    def setUp(self):
        self.model = ThreshSurvGDD()

    def _printed_code(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.model.print_code()
        return buffer.getvalue()

    def test_has_print_code_method(self):
        self.assertTrue(callable(getattr(self.model, "print_code", None)))

    def test_print_code_writes_to_stdout(self):
        self.assertNotEqual(self._printed_code().strip(), "")

    def test_printed_code_contains_stan_program_blocks(self):
        code = self._printed_code()
        for block in (
            "functions {",
            "data {",
            "transformed data {",
            "parameters {",
            "transformed parameters {",
            "model {",
            "generated quantities {",
        ):
            with self.subTest(block=block):
                self.assertIn(block, code)

    def test_printed_code_is_the_gdd_threshold_model(self):
        code = self._printed_code()
        self.assertIn(
            "MODIFIED (THRESHOLDING) SURVIVAL MODEL w/ LINEAR (GDD) FORCING",
            code,
        )
        for declaration in (
            "real T_base;", "real Psi0_bar;", "real<lower=0> sigma;"
        ):
            with self.subTest(declaration=declaration):
                self.assertIn(declaration, code)

    def test_printed_code_matches_packaged_stan_file(self):
        packaged = (
            files("phenosurv") / "stan" / "thresh-surv-gdd.stan"
        ).read_text()
        self.assertEqual(
            self._printed_code().rstrip("\n"), packaged.rstrip("\n")
        )


class TestThreshSurvGDDUnfitted(unittest.TestCase):

    def test_methods_before_fit_raise(self):
        m = ThreshSurvGDD()
        for method in (m.predict, m.diagnose, m.summary):
            with self.subTest(method=method.__name__):
                with self.assertRaises(RuntimeError):
                    method()


class FittedModelTests:
    """Shared tests for a fitted model; subclasses set `backend`."""

    backend = None

    @classmethod
    def setUpClass(cls):
        cls.data = _load_test_data()
        cls.n_draws = FIT_ARGS["chains"] * FIT_ARGS["iter_sampling"]
        cls.m = ThreshSurvGDD(backend=cls.backend)
        cls.returned = cls.m.fit(data=str(TEST_DATA), **FIT_ARGS)

    def _first_site_year(self):
        """New data: only the first site-year of the test data, no `events`."""
        d = self.data
        n_days = d["N_days"][0]
        n_events = d["N_events"][0]
        new = dict(d)
        new.update(
            N_site_years=1,
            N_obs_temps=n_days,
            obs_temps=d["obs_temps"][:n_days],
            temp_start_idxs=[1],
            N_days=[n_days],
            N=n_events,
            precursor_events=d["precursor_events"][:n_events],
            genotype=d["genotype"][:n_events],
            event_start_idxs=[1],
            N_events=[n_events],
        )
        del new["events"]
        return new

    # fit / diagnose / summary ------------------------------------------

    def test_fit_returns_self(self):
        self.assertIs(self.returned, self.m)

    def test_diagnose_returns_nonempty_string(self):
        output = self.m.diagnose()
        self.assertIsInstance(output, str)
        self.assertNotEqual(output.strip(), "")

    def test_summary_is_dataframe_with_standard_columns(self):
        summary = self.m.summary()
        self.assertIsInstance(summary, pd.DataFrame)
        self.assertEqual(list(summary.columns), SUMMARY_COLUMNS)

    def test_summary_has_model_parameters(self):
        index = self.m.summary().index
        for name in (
            "T_base", "Psi0_bar", "tau_psi0", "sigma",
            "Psi0[1]", "Psi0[2]", "Psi0[3]",
        ):
            with self.subTest(parameter=name):
                self.assertIn(name, index)

    # predict -----------------------------------------------------------

    def test_predict_defaults_to_training_data(self):
        pred = self.m.predict(seed=1)
        self.assertIsInstance(pred, pd.DataFrame)
        self.assertEqual(pred.shape, (self.n_draws, self.data["N"]))

    def test_predict_rows_are_labelled_draws(self):
        pred = self.m.predict(seed=1)
        self.assertEqual(pred.index.name, "draw")
        self.assertEqual(list(pred.index), list(range(self.n_draws)))

    def test_predict_columns_are_labelled_events(self):
        # Stan-layout data has no labels of its own: site-years and
        # genotypes are their 1-based codes, events their 0-based position.
        pred = self.m.predict(seed=1)
        self.assertEqual(
            list(pred.columns.names), ["site_year", "genotype", "event_id"]
        )
        site_year = np.repeat(
            np.arange(1, self.data["N_site_years"] + 1), self.data["N_events"]
        )
        expected = list(zip(
            site_year, self.data["genotype"], range(self.data["N"])
        ))
        self.assertEqual(list(pred.columns), expected)

    def test_predict_accepts_dict_and_path(self):
        from_dict = self.m.predict(data=self.data, seed=1)
        from_path = self.m.predict(data=str(TEST_DATA), seed=1)
        pd.testing.assert_frame_equal(from_dict, from_path)

    def test_predictions_are_integer_days_within_window(self):
        pred = self.m.predict(seed=1)
        self.assertTrue(all(np.issubdtype(t, np.integer) for t in pred.dtypes))
        precursors = np.asarray(self.data["precursor_events"])
        self.assertTrue(np.all(pred.to_numpy() >= precursors))
        self.assertTrue(np.all(pred.to_numpy() <= max(self.data["N_days"])))

    def test_predict_is_reproducible_with_seed(self):
        pd.testing.assert_frame_equal(
            self.m.predict(seed=42), self.m.predict(seed=42)
        )

    def test_predict_new_data_without_events(self):
        new = self._first_site_year()
        pred = self.m.predict(data=new, seed=1)
        self.assertEqual(pred.shape, (self.n_draws, new["N"]))
        self.assertTrue(
            np.all(pred.to_numpy() >= np.asarray(new["precursor_events"]))
        )

    # predict(summarize=True) -------------------------------------------

    def test_summarize_gives_one_row_per_event(self):
        summary = self.m.predict(seed=1, summarize=True)
        self.assertIsInstance(summary, pd.DataFrame)
        self.assertEqual(len(summary), self.data["N"])
        self.assertEqual(summary.index.name, "event_id")
        self.assertEqual(
            list(summary.columns),
            ["site_year", "genotype", "precursor", "event"] + PRED_COLUMNS,
        )
        np.testing.assert_array_equal(summary["event"], self.data["events"])
        np.testing.assert_array_equal(
            summary["precursor"], self.data["precursor_events"]
        )

    def test_summarize_matches_the_draws(self):
        draws = self.m.predict(seed=1)
        summary = self.m.predict(seed=1, summarize=True)
        values = draws.to_numpy()
        np.testing.assert_allclose(summary["pred_mean"], values.mean(axis=0))
        np.testing.assert_allclose(
            summary["pred_median"], np.median(values, axis=0)
        )
        np.testing.assert_allclose(
            summary["pred_lower"], np.quantile(values, 0.05, axis=0)
        )
        np.testing.assert_allclose(
            summary["pred_upper"], np.quantile(values, 0.95, axis=0)
        )

    def test_summarize_interval_width(self):
        wide = self.m.predict(seed=1, summarize=True, interval=0.9)
        narrow = self.m.predict(seed=1, summarize=True, interval=0.5)
        self.assertTrue(np.all(narrow["pred_lower"] >= wide["pred_lower"]))
        self.assertTrue(np.all(narrow["pred_upper"] <= wide["pred_upper"]))
        self.assertTrue(np.all(wide["pred_lower"] <= wide["pred_median"]))
        self.assertTrue(np.all(wide["pred_median"] <= wide["pred_upper"]))
        self.assertEqual(wide.attrs["interval"], 0.9)

    def test_summarize_rejects_bad_interval(self):
        for interval in (0, 1, 1.5, -0.1):
            with self.subTest(interval=interval):
                with self.assertRaisesRegex(ValueError, "interval"):
                    self.m.predict(summarize=True, interval=interval)

    def test_summarize_new_data_has_no_event_column(self):
        summary = self.m.predict(self._first_site_year(), summarize=True)
        self.assertNotIn("event", summary.columns)

    def test_retrodictive_intervals_cover_most_observed_events(self):
        s = self.m.predict(seed=1, summarize=True)
        covered = (s["event"] >= s["pred_lower"]) & (s["event"] <= s["pred_upper"])
        self.assertGreaterEqual(covered.mean(), 0.75)

    def test_predict_does_not_mutate_input(self):
        new = self._first_site_year()
        before = json.dumps(new, sort_keys=True)
        self.m.predict(data=new, seed=1)
        self.assertEqual(json.dumps(new, sort_keys=True), before)

    def test_predictions_track_observed_events(self):
        # Fitted to simulated data, the posterior mean prediction should be
        # close to the observed event days on average.
        pred = self.m.predict(seed=1)
        mae = np.mean(np.abs(
            pred.to_numpy().mean(axis=0) - np.asarray(self.data["events"])
        ))
        self.assertLess(mae, 15)

    def test_warmer_temperatures_predict_earlier_events(self):
        warm = {k: v for k, v in self.data.items() if k != "events"}
        warm["obs_temps"] = [t + 2.0 for t in self.data["obs_temps"]]
        observed = np.median(self.m.predict(seed=1).to_numpy(), axis=0)
        warmer = np.median(
            self.m.predict(data=warm, seed=1).to_numpy(), axis=0
        )
        self.assertTrue(np.all(warmer <= observed))
        self.assertLess(warmer.mean(), observed.mean())


class TestStanliFitted(FittedModelTests, unittest.TestCase):
    backend = "stanli"

    def test_fit_obj_is_stanli_fit(self):
        import stanli
        self.assertIsInstance(self.m.fit_obj, stanli.Fit)


class TestTidyFitted(unittest.TestCase):
    """A fit to tidy data frames: predictions carry the user's labels."""

    @classmethod
    def setUpClass(cls):
        cls.events = pd.read_csv(EVENTS_CSV).set_index("plant")
        cls.temps = pd.read_csv(TEMPS_CSV)
        cls.n_draws = FIT_ARGS["chains"] * FIT_ARGS["iter_sampling"]
        cls.m = ThreshSurvGDD().fit(
            cls.events, cls.temps, site_year=["site", "year"], **FIT_ARGS
        )

    def test_genotypes_are_the_users_labels(self):
        self.assertEqual(self.m.genotypes, ["G1", "G2", "G3"])

    def test_predict_columns_carry_user_labels(self):
        pred = self.m.predict(seed=1)
        self.assertEqual(
            list(pred.columns.names), ["site", "year", "genotype", "plant"]
        )
        self.assertEqual(pred.columns[0], ("A", 2024, "G1", "P01"))
        self.assertEqual(pred.shape, (self.n_draws, len(self.events)))

    def test_summarize_keeps_user_columns_and_index(self):
        events = self.events.assign(treatment="control")
        summary = self.m.predict(events, self.temps, seed=1, summarize=True)
        pd.testing.assert_index_equal(summary.index, events.index)
        pd.testing.assert_frame_equal(
            summary[events.columns], events, check_dtype=False
        )
        self.assertEqual(list(summary.columns[-4:]), PRED_COLUMNS)

    def test_predictions_follow_input_row_order(self):
        shuffled = self.events.sample(frac=1, random_state=3)
        a = self.m.predict(seed=1, summarize=True)
        b = self.m.predict(shuffled, self.temps, seed=1, summarize=True)
        self.assertEqual(list(b.index), list(shuffled.index))
        # Per-plant medians agree up to Monte Carlo error.
        diff = (b["pred_median"] - a.loc[b.index, "pred_median"]).abs()
        self.assertLess(diff.max(), 6)

    def test_predicted_days_are_in_the_users_day_numbers(self):
        # Shifting every day number by 100 (temperatures and events) shifts
        # the predictions by exactly 100.
        events = self.events.assign(
            precursor=self.events.precursor + 100, event=self.events.event + 100
        )
        temps = self.temps.assign(doy=self.temps.doy + 100)
        a = self.m.predict(seed=1)
        b = self.m.predict(events, temps, seed=1)
        np.testing.assert_array_equal(b.to_numpy(), a.to_numpy() + 100)

    def test_predict_new_data_without_event_column(self):
        new = self.events.drop(columns="event")
        summary = self.m.predict(new, self.temps, seed=1, summarize=True)
        self.assertNotIn("event", summary.columns)
        self.assertEqual(len(summary), len(new))


@needs_cmdstan
class TestCmdStanFitted(FittedModelTests, unittest.TestCase):
    backend = "cmdstan"

    def test_fit_obj_is_cmdstanmcmc(self):
        import cmdstanpy
        self.assertIsInstance(self.m.fit_obj, cmdstanpy.CmdStanMCMC)

    def test_diagnose_runs_cmdstan_checks(self):
        output = self.m.diagnose().lower()
        for check in ("treedepth", "divergences", "e-bfmi"):
            with self.subTest(check=check):
                self.assertIn(check, output)


@needs_cmdstan
class TestBackendsAgree(unittest.TestCase):
    """Both backends fit the same model, so their answers should agree."""

    @classmethod
    def setUpClass(cls):
        cls.data = _load_test_data()
        args = dict(FIT_ARGS, iter_warmup=500, iter_sampling=500)
        cls.fits = {
            b: ThreshSurvGDD(backend=b).fit(cls.data, **args)
            for b in ("stanli", "cmdstan")
        }

    def test_posterior_means_agree(self):
        s = self.fits["stanli"].summary()
        c = self.fits["cmdstan"].summary()
        for name in ("T_base", "sigma", "Psi0[1]", "Psi0[2]", "Psi0[3]"):
            with self.subTest(parameter=name):
                # Means differ only by Monte Carlo error.
                se = np.hypot(s.loc[name, "MCSE"], c.loc[name, "MCSE"])
                self.assertLess(
                    abs(s.loc[name, "Mean"] - c.loc[name, "Mean"]), 5 * se
                )

    def test_predictions_agree(self):
        ps = self.fits["stanli"].predict(seed=1)
        pc = self.fits["cmdstan"].predict(seed=1)
        np.testing.assert_allclose(
            np.median(ps.to_numpy(), axis=0),
            np.median(pc.to_numpy(), axis=0), atol=3,
        )


if __name__ == "__main__":
    unittest.main()
