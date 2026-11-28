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
        self.assertIsInstance(pred, np.ndarray)
        self.assertEqual(pred.shape, (self.n_draws, self.data["N"]))

    def test_predict_accepts_dict_and_path(self):
        from_dict = self.m.predict(data=self.data, seed=1)
        from_path = self.m.predict(data=str(TEST_DATA), seed=1)
        np.testing.assert_array_equal(from_dict, from_path)

    def test_predictions_are_integer_days_within_window(self):
        pred = self.m.predict(seed=1)
        self.assertTrue(np.issubdtype(pred.dtype, np.integer))
        precursors = np.asarray(self.data["precursor_events"])
        self.assertTrue(np.all(pred >= precursors))
        self.assertTrue(np.all(pred <= max(self.data["N_days"])))

    def test_predict_is_reproducible_with_seed(self):
        np.testing.assert_array_equal(
            self.m.predict(seed=42), self.m.predict(seed=42)
        )

    def test_predict_new_data_without_events(self):
        new = self._first_site_year()
        pred = self.m.predict(data=new, seed=1)
        self.assertEqual(pred.shape, (self.n_draws, new["N"]))
        self.assertTrue(np.all(pred >= np.asarray(new["precursor_events"])))

    def test_predict_does_not_mutate_input(self):
        new = self._first_site_year()
        before = json.dumps(new, sort_keys=True)
        self.m.predict(data=new, seed=1)
        self.assertEqual(json.dumps(new, sort_keys=True), before)

    def test_predictions_track_observed_events(self):
        # Fitted to simulated data, the posterior mean prediction should be
        # close to the observed event days on average.
        pred = self.m.predict(seed=1)
        mae = np.mean(
            np.abs(pred.mean(axis=0) - np.asarray(self.data["events"]))
        )
        self.assertLess(mae, 15)

    def test_warmer_temperatures_predict_earlier_events(self):
        warm = {k: v for k, v in self.data.items() if k != "events"}
        warm["obs_temps"] = [t + 2.0 for t in self.data["obs_temps"]]
        observed = np.median(self.m.predict(seed=1), axis=0)
        warmer = np.median(self.m.predict(data=warm, seed=1), axis=0)
        self.assertTrue(np.all(warmer <= observed))
        self.assertLess(warmer.mean(), observed.mean())


class TestStanliFitted(FittedModelTests, unittest.TestCase):
    backend = "stanli"

    def test_fit_obj_is_stanli_fit(self):
        import stanli
        self.assertIsInstance(self.m.fit_obj, stanli.Fit)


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
            np.median(ps, axis=0), np.median(pc, axis=0), atol=3
        )


if __name__ == "__main__":
    unittest.main()
