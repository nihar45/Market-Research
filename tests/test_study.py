"""Regression checks for data boundaries, scoring, and portfolio arithmetic."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import study


class StudyTests(unittest.TestCase):
    def test_monthly_parser_uses_first_block_and_converts_percentage_units(self):
        sample = "Average Value Weighted Returns -- Monthly\n,A,B\n200001,5,-99.99\n200002,0,2\n\n,A,B\n200001,10,10\n"
        parsed = study.monthly_table(sample, "Value Weighted")
        self.assertEqual(list(parsed.index.astype(str)), ["2000-01", "2000-02"])
        self.assertAlmostEqual(parsed.iloc[0, 0], 0.05)
        self.assertTrue(np.isnan(parsed.iloc[0, 1]))

    def test_future_changes_do_not_change_lagged_features(self):
        raw = study.ROOT / "data" / "raw"
        if not all((raw / file).exists() for file in study.FILES.values()):
            self.skipTest("Run study.py once to populate the official-data cache")
        returns, factors, _ = study.ingest(raw, False, True)
        date = pd.Period("2014-01", freq="M")
        changed_returns = returns.copy()
        changed_factors = factors.copy()
        changed_returns.loc[date - 1:] = changed_returns.loc[date - 1:] + 0.01
        changed_returns.loc[date - 1:, "Softw"] += 0.02
        changed_factors.loc[date - 1:, "Mkt-RF"] += 0.01
        original = study.design(returns, factors, lag=2)
        revised = study.design(changed_returns, changed_factors, lag=2)
        idx = original[0].get_loc(date)
        np.testing.assert_array_equal(original[1][:idx + 1], revised[1][:idx + 1])
        for name in original[3]:
            np.testing.assert_array_equal(original[3][name][:idx + 1], revised[3][name][:idx + 1])
        self.assertFalse(np.array_equal(original[2][idx], revised[2][idx]))

    def test_walk_does_not_fit_latest_unknown_labels(self):
        class Recorder:
            def fit(self, x, y):
                seen.append(y[-1])
            def predict(self, x):
                return x[:, 0].astype(float)

        months = pd.period_range("2009-01", "2010-12", freq="M")
        progression = np.arange(len(months))
        y = np.tile(progression[:, None], (1, 2))
        seen = []
        with patch.object(study, "estimator", return_value=Recorder()):
            study.walk("ridge", {}, months, y[..., None], y, pd.Period("2010-01", freq="M"), months[-1], 2)
            study.walk("ridge", {}, months, y[..., None], y, pd.Period("2010-01", freq="M"), months[-1], 3)
        self.assertEqual(seen, [months.get_loc("2009-11"), months.get_loc("2009-10")])

    def test_rank_information_coefficient_and_ties(self):
        ranks = np.array([[1, 2, 3], [3, 2, 1], [1, 1, 1]], dtype=float)
        targets = np.tile([1, 2, 3], (3, 1))
        np.testing.assert_allclose(study.rank_ic(ranks, targets), [1, -1, 0])
        np.testing.assert_array_equal(study.holdings(ranks, 1)[2], [1, 0, 0])

    def test_costs_include_initial_allocation_and_drift(self):
        weights = np.array([[0.5, 0.5], [0.5, 0.5], [1, 0]])
        returns = np.array([[0.2, 0], [0, 0], [0.1, 0]])
        gross, turnover = study.backtest(weights, returns)
        np.testing.assert_allclose(turnover, [1, abs(0.6 / 1.1 - 0.5), 0.5])
        np.testing.assert_allclose(study.net_returns(gross, turnover, 0), gross)
        self.assertAlmostEqual(study.net_returns(gross, turnover, 10)[0], 1.1 * 0.999 - 1)

    def test_paired_circular_bootstrap_preserves_blocks(self):
        index = study.bootstrap_indices(24, 6, draws=8)
        self.assertEqual(index.shape, (8, 24))
        self.assertTrue(np.all(np.diff(index.reshape(-1, 6), axis=1) % 24 == 1))
        self.assertEqual(study.interval(np.zeros(24), index), dict(estimate=0.0, low=0.0, high=0.0))

    def test_hac_factor_fit_recovers_known_exposure(self):
        rng = np.random.default_rng(801)
        x = rng.normal(0, 0.03, (96, 6))
        y = 0.001 + 0.2 * x[:, 0] + rng.normal(0, 0.002, len(x))
        result = study.hac_factor_regression(y, x)
        self.assertAlmostEqual(result["loadings"]["Mkt-RF"], 0.2, delta=0.025)
        self.assertLess(result["low"], result["alpha"])
        self.assertLess(result["alpha"], result["high"])


if __name__ == "__main__":
    unittest.main()
