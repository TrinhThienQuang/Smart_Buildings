import unittest
import numpy as np
from smart_buildings.learning.mass_thermal_observer import MassThermalObserver


class MassObserverTests(unittest.TestCase):
    def test_implicit_temperature_obeys_energy_response_and_inverse_allocator(self):
        p = np.array([[.02, .3, .35, .4, .1, .01]])
        t, m, g, supply, coil, oat = (np.array([x]) for x in [294., 292., 120., 285., 2400., 280.])
        end = MassThermalObserver.transition(p, t, m, g, supply, coil, oat, 1., .8)
        ae, am, b, gs, gp, drift = p.T
        expected = ae * (oat - end) + am * (m - end) + b * (coil + g * (supply - end)) / 1000. + gs + gp * .8 + drift
        np.testing.assert_allclose(end - t, expected, atol=1e-12, rtol=0.)
        z = np.zeros(1)
        free = MassThermalObserver.transition(p, t, m, z, z, z, oat, 1., .8)
        effective = b / (1. + ae + am) / 1000.
        inverse = (free + effective * (coil + g * supply)) / (1. + effective * g)
        np.testing.assert_allclose(end, inverse, atol=1e-12, rtol=0.)

    def test_passive_state_stays_inside_initial_and_boundary_temperatures(self):
        p = np.array([[.02, .3, .35, 0., 0., 0.]])
        t, m, oat, zero = np.array([290.]), np.array([290.]), np.array([300.]), np.zeros(1)
        for _ in range(300):
            end = MassThermalObserver.transition(p, t, m, zero, zero, zero, oat, 0., 0.)
            self.assertTrue(float(t[0]) <= float(end[0]) <= 300.)
            m += MassThermalObserver.mass_rate * (end - m)
            t = end
        self.assertGreater(float(t[0]), 290.)


if __name__ == '__main__':
    unittest.main()
