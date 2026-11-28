"""Tests for the Stan prediction functions in the vendored thresh-surv-gdd model.

`predict_event_days` (one posterior draw) and `predict_event_days_draws` (many
draws) are pure Stan functions, so stanli can call them directly. They are
checked here against an independent NumPy implementation of the rule the
likelihood implies: the event happens on the first day d >= precursor on which

    sum_{day=precursor}^{d} max(T_day - T_base, 0) >= threshold,

that is, the day during which accumulated forcing crosses the threshold. If it
is never reached, the last day of the site-year is returned.
"""

import json
import unittest
from importlib.resources import files
from pathlib import Path

import numpy as np
import stanli

STAN_FILE = str(files("phenosurv") / "stan" / "thresh-surv-gdd.stan")
TEST_DATA = Path("tests", "data", "testdata.json")
INDEX_KEYS = (
    "obs_temps", "temp_start_idxs", "N_days",
    "precursor_events", "event_start_idxs", "N_events",
)


def reference_event_days(data, T_base, thresholds):
    """NumPy reference: predicted event day (1-based) for each event."""
    pred = np.empty(len(data["precursor_events"]), dtype=int)
    for i, n_days in enumerate(data["N_days"]):
        t0 = data["temp_start_idxs"][i] - 1
        temps = np.asarray(data["obs_temps"][t0:t0 + n_days], dtype=float)
        daily = np.maximum(temps - T_base, 0.0)
        e0 = data["event_start_idxs"][i] - 1
        for trial in range(e0, e0 + data["N_events"][i]):
            p = data["precursor_events"][trial]
            psi = np.cumsum(daily[p - 1:])        # forcing through days p..N
            crossed = np.nonzero(psi >= thresholds[trial])[0]
            pred[trial] = p + crossed[0] if crossed.size else n_days
    return pred


def _index_args(data):
    return {k: data[k] for k in INDEX_KEYS}


class TestPredictEventDays(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with open(TEST_DATA) as f:
            cls.data = json.load(f)
        cls.one = stanli.Function("predict_event_days", stan_file=STAN_FILE)
        cls.many = stanli.Function(
            "predict_event_days_draws", stan_file=STAN_FILE
        )
        cls.rng = np.random.default_rng(20261128)

    def _one(self, T_base, thresholds):
        return np.asarray(self.one(
            **_index_args(self.data), T_base=T_base, thresholds=thresholds
        ))

    def test_matches_reference_for_random_draws(self):
        N = self.data["N"]
        for _ in range(50):
            T_base = self.rng.uniform(0, 12)
            thresholds = self.rng.logistic(900, 150, size=N)
            with self.subTest(T_base=T_base):
                np.testing.assert_array_equal(
                    self._one(T_base, thresholds),
                    reference_event_days(self.data, T_base, thresholds),
                )

    def test_non_positive_threshold_gives_precursor_day(self):
        pred = self._one(5.0, np.full(self.data["N"], -10.0))
        np.testing.assert_array_equal(pred, self.data["precursor_events"])

    def test_unreachable_threshold_gives_last_day(self):
        pred = self._one(5.0, np.full(self.data["N"], 1e9))
        expected = np.repeat(self.data["N_days"], self.data["N_events"])
        np.testing.assert_array_equal(pred, expected)

    def test_threshold_exactly_reached_counts_as_crossing(self):
        # Threshold equal to the forcing accumulated through some day d must
        # give d (the rule is ">="), not d + 1.
        d = self.data
        T_base = 5.0
        p = d["precursor_events"][0]
        temps = np.asarray(d["obs_temps"][: d["N_days"][0]])
        psi = np.cumsum(np.maximum(temps - T_base, 0.0)[p - 1:])
        day = p + 20
        thresholds = np.full(d["N"], 1e9)
        thresholds[0] = psi[day - p]
        self.assertEqual(self._one(T_base, thresholds)[0], day)

    def test_prediction_is_consistent_with_likelihood_forcing(self):
        # The likelihood scores an event on day e with the forcing accumulated
        # before day e, Psi = sum_{precursor}^{e-1}. Feeding each observed
        # event's own forcing interval back in must reproduce that day: a
        # threshold just above Psi(e) is crossed during day e.
        d = self.data
        T_base = 5.0
        thresholds = np.empty(d["N"])
        for i, n_days in enumerate(d["N_days"]):
            t0 = d["temp_start_idxs"][i] - 1
            daily = np.maximum(
                np.asarray(d["obs_temps"][t0:t0 + n_days]) - T_base, 0.0
            )
            e0 = d["event_start_idxs"][i] - 1
            for trial in range(e0, e0 + d["N_events"][i]):
                p, e = d["precursor_events"][trial], d["events"][trial]
                psi_before = daily[p - 1:e - 1].sum()
                thresholds[trial] = psi_before + 0.5 * daily[e - 1]
        np.testing.assert_array_equal(
            self._one(T_base, thresholds), d["events"]
        )

    def test_draws_version_matches_single_draw_version(self):
        S, N = 40, self.data["N"]
        T_base = self.rng.uniform(2, 8, size=S)
        thresholds = self.rng.logistic(900, 60, size=(S, N))
        many = np.asarray(self.many(
            **_index_args(self.data), T_base=T_base, thresholds=thresholds
        ))
        self.assertEqual(many.shape, (S, N))
        for s in range(S):
            np.testing.assert_array_equal(
                many[s], self._one(T_base[s], thresholds[s])
            )


if __name__ == "__main__":
    unittest.main()
