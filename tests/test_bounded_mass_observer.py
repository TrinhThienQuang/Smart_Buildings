import unittest
import numpy as np
from scipy.optimize import lsq_linear
from smart_buildings.learning.bounded_mass_observer import BoundedMassObserver


class BoundedMassFitTests(unittest.TestCase):
    def test_coordinate_fit_matches_independent_bounded_solver(self):
        rng = np.random.default_rng(284)
        x = rng.normal(size=(400, 6))
        x[:, 1] = .8 * x[:, 0] + .2 * x[:, 1]
        y = x @ np.array([-.4, .6, 1.2, .3, -.2, .1]) + rng.normal(0., .03, 400)
        lo, hi = np.zeros(6), np.ones(6)
        expected = lsq_linear(x, y, bounds=(lo, hi), tol=1e-12).x
        actual = BoundedMassObserver.solve_box((x.T @ x)[None], (x.T @ y)[None],
                                                np.full((1, 6), .5), lo, hi, sweeps=1000)[0]
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0.)

    def test_every_warm_started_sweep_reduces_quadratic_objective(self):
        rng = np.random.default_rng(190)
        x = rng.normal(size=(3, 30, 6))
        gram = np.einsum('nki,nkj->nij', x, x) + np.eye(6)[None]
        rhs = rng.normal(size=(3, 6)) * 10.
        theta = np.full((3, 6), .5)
        def loss(v):
            return .5 * np.einsum('ni,nij,nj->n', v, gram, v) - np.sum(v * rhs, axis=1)
        before = loss(theta)
        after = BoundedMassObserver.solve_box(gram, rhs, theta, np.zeros(6), np.ones(6), sweeps=1)
        self.assertTrue((loss(after) <= before + 1e-12).all())


if __name__ == '__main__':
    unittest.main()
