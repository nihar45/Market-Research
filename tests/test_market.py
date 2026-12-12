import unittest

import numpy as np
import pandas as pd

from analysis.diagnostics import holm
from analysis.market import band_weights, forecast, forward_spread, predictors


class MarketTests(unittest.TestCase):
    def test_compound_label_and_right_censoring(self):
        ff = pd.DataFrame({"Mkt-RF": [.1, -.1, .03], "RF": [.01, .02, .01]})
        y = forward_spread(ff, 2)
        self.assertAlmostEqual(y.iloc[0], 1.11 * .92 - 1.01 * 1.02)
        self.assertTrue(np.isnan(y.iloc[-1]))

    def test_horizon_purge_and_data_availability(self):
        rng = np.random.default_rng(250)
        months = pd.period_range("1970-01", "2002-12", freq="M")
        ff = pd.DataFrame(rng.normal(0, .03, (len(months), 4)), index=months,
                          columns=["Mkt-RF", "RF", "HML", "SMB"])
        returns = pd.DataFrame(rng.normal(0, .06, (len(months), 7)), index=months)
        target = pd.period_range("2001-01", "2001-01", freq="M")
        base = forecast(predictors(returns, ff), ff, target, 6)
        ff.loc["2000-12":] = .3
        returns.loc["2000-12":] = -.4
        revised = forecast(predictors(returns, ff), ff, target, 6)
        pd.testing.assert_frame_equal(base, revised)
        self.assertEqual(base.last_training_outcome.iloc[0], "2000-11")
        self.assertEqual(base.training_months.iloc[0], len(pd.period_range("1974-01", "2000-06", freq="M")))

    def test_retention_rule_preserves_names_and_fills_vacancies(self):
        ranks = np.array([[1, 2, 3, 4], [1, 3, 2, 4], [3, 4, 1, 2]])
        weights = band_weights(ranks, hold=2, keep=3)
        np.testing.assert_array_equal(weights, [[.5,.5,0,0], [.5,.5,0,0], [.5,0,.5,0]])
        np.testing.assert_array_equal(band_weights(ranks, 2, 2), (ranks <= 2)/2)

    def test_step_down_adjustment(self):
        np.testing.assert_allclose(holm([.02,.001,.021]), [.04,.003,.04])
