import unittest
import numpy as np

from smart_buildings.learning.exchange_thermal_observer import ExchangeThermalObserver


class ExchangeObserverTests(unittest.TestCase):
    def test_implicit_solution_satisfies_original_energy_response_equation(self):
        rng = np.random.default_rng(82)
        n = 50
        params = np.column_stack([rng.uniform(.1, .9, n), rng.uniform(.03, .8, n),
                                  rng.uniform(0., .03, n), rng.uniform(0., .04, n), rng.uniform(-.03, .03, n)])
        temperature, delta = rng.uniform(280., 305., n), rng.uniform(-.3, .3, n)
        previous_q, g = rng.uniform(-10000., 10000., n), rng.uniform(0., 1500., n)
        supply, coil, outside = rng.uniform(280., 305., n), rng.uniform(0., 12000., n), rng.uniform(255., 315., n)
        end = ExchangeThermalObserver.transition(params, temperature, delta, previous_q, g, supply, coil, outside)
        q = coil + g * (supply - end)
        a, b, d, e, c = params.T
        rhs = a * delta + b * (q - previous_q) / 1000. + d * q / 1000. + e * (outside - end) + c
        # Solving and substituting temperatures near300K incurs a few ULPs.
        np.testing.assert_allclose(end - temperature, rhs, rtol=0., atol=1e-12)

    def test_effective_gain_used_by_allocator_matches_full_transition(self):
        params = np.array([[.6, .3, .012, .015, .01]])
        temperature, delta, last_q = np.array([294.]), np.array([-.05]), np.array([1800.])
        g, supply, coil, outside = np.array([120.]), np.array([285.]), np.array([2400.]), np.array([270.])
        zero = np.zeros(1)
        free = ExchangeThermalObserver.transition(params, temperature, delta, last_q, zero, zero, zero, outside)
        effective = (params[:, 1] + params[:, 2]) / (1. + params[:, 3]) / 1000.
        inverse = (free + effective * (coil + g * supply)) / (1. + effective * g)
        direct = ExchangeThermalObserver.transition(params, temperature, delta, last_q, g, supply, coil, outside)
        np.testing.assert_allclose(inverse, direct, rtol=0., atol=1e-13)


if __name__ == '__main__':
    unittest.main()
