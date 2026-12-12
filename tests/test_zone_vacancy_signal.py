import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_zone_vacancy_signal import feature_history, calibrated_threshold


class ZoneVacancySignalTests(unittest.TestCase):
    def test_future_prediction_and_observation_cannot_change_past_features(self):
        obs = np.zeros((60, 5))
        obs[:, 2] = .5
        predictions = np.full((60, 2), 295.)
        b = np.full((60, 2), .35)
        args = ([0, 1], 2, (3, 4), 295., 5., 0., 125.)
        before, _ = feature_history(obs, predictions, b, *args)
        predictions[29:] += 50.
        b[29:] *= 3.
        obs[31:] = 200.
        after, _ = feature_history(obs, predictions, b, *args)
        np.testing.assert_array_equal(before[:31], after[:31])
        self.assertFalse(np.array_equal(before[31], after[31]))

    def test_probability_ties_do_not_create_fake_safe_coverage(self):
        y = np.r_[np.ones(100), np.zeros(100)]
        probability = np.full(200, .8)
        self.assertGreater(calibrated_threshold(y, probability), 1.)


if __name__ == '__main__':
    unittest.main()
