"""Tests for the primary paired comparison."""
import unittest

import numpy as np
import pandas as pd

from analysis.growth import cagr, paired_growth


class GrowthTests(unittest.TestCase):
    def test_compounding(self):
        self.assertAlmostEqual(cagr(np.tile([0.1, -0.1], 6)), 0.99**6 - 1)

    def test_identical_paths_cancel_on_every_draw(self):
        path = np.tile([0.09, -0.06, 0.005], 10)
        frame = pd.DataFrame({"boosting_net10": path, "momentum_net10": path})
        result = paired_growth(frame, 6)
        for key in ("difference_pp", "lower_pp", "upper_pp"):
            self.assertEqual(result[key], 0)

    def test_gap_is_boosting_minus_momentum_in_points(self):
        frame = pd.DataFrame({"boosting_net10": [0.] * 12, "momentum_net10": [0.01] * 12})
        result = paired_growth(frame, 6)
        self.assertAlmostEqual(result["difference_pp"], 100 * (1 - 1.01**12))
