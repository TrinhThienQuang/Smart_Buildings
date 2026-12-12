import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_zone_vacancy_mlp import augment_and_guard, loss_gradient


class ZoneVacancyMLPTests(unittest.TestCase):
    def test_analytic_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(1729)
        widths = [3, 4, 2, 1]
        parameters = rng.normal(0., .2, sum((n+1)*m for n, m in zip(widths[:-1], widths[1:])))
        x, y = rng.normal(size=(9, 3)), rng.integers(0, 2, size=9).astype(float)
        _, analytic = loss_gradient(parameters, x, y, widths, .001)
        numeric = np.empty_like(parameters)
        for i in range(len(parameters)):
            step = np.zeros_like(parameters); step[i] = 1e-5
            numeric[i] = (loss_gradient(parameters+step, x, y, widths, .001)[0]
                          -loss_gradient(parameters-step, x, y, widths, .001)[0])/2e-5
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-8)

    def test_spatial_features_and_arrival_guard_use_no_future(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(15, 4, 15))
        count = np.full(15, 2.); count[5:] = 3.
        before, allowed = augment_and_guard(x, count)
        np.testing.assert_array_equal(np.flatnonzero(~allowed), [5, 6, 7])
        np.testing.assert_allclose(np.median(before[:, :, 15:], axis=1), 0., atol=1e-15)
        x[8:] += 100.; count[8:] = 900.
        after, other_allowed = augment_and_guard(x, count)
        np.testing.assert_array_equal(before[:8], after[:8])
        np.testing.assert_array_equal(allowed[:8], other_allowed[:8])


if __name__ == '__main__':
    unittest.main()
