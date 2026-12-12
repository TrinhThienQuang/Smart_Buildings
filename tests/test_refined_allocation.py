import unittest
import numpy as np

from smart_buildings.learning.refined_allocation_policy import RefinedAllocationPolicy
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from smart_buildings.smart_control.simulator.air_handler import AirHandler
from test_adaptive_plant_policy import _make_meta, _make_obs


def physical_cost(policy, result, now, free, lower, upper, tw, oat):
    if result is None:
        return policy._cost(free, lower, upper)
    setpoint, pressure, recirc, damper, valve, pred = result
    flow = 2. * np.sqrt(pressure / 2000.) * damper
    ahu = AirHandler(recirculation=recirc, supply_air_temperature_setpoint=setpoint,
                     fan_static_pressure=pressure, fan_efficiency=.9, max_air_flow_rate=20.)
    ahu.add_demand(float(flow.sum()))
    ret = float(np.dot(flow, now) / flow.sum())
    electricity = (ahu.compute_intake_fan_energy_rate() + ahu.compute_exhaust_fan_energy_rate()
                   + abs(ahu.compute_cooling_electrical_energy_rate(ret, oat)))
    ts = ahu.get_supply_air_temp(ret, oat)
    heat = 125.4 * np.sqrt(20.) * max(tw - ts, 0.) * valve.sum()
    return policy._cost(pred, lower, upper, electricity, heat)


class RefinedAllocationTests(unittest.TestCase):
    def test_explicit_legacy_mode_is_action_exact(self):
        parent = VacancyAwareThermalPolicy(_make_meta(), None)
        candidate = RefinedAllocationPolicy(_make_meta(), None, supply_step_k=None,
                                             analytic_knees=False, cooling_cop=3.)
        for i in range(24):
            obs = _make_obs(t1_k=291. + i * .35, t2_k=296. - i * .1, oat_k=280. + i)
            a, b = parent.get_action(obs), candidate.get_action(obs)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_refinement_does_not_lose_a_legacy_candidate_at_same_cop(self):
        coarse = RefinedAllocationPolicy(_make_meta(), None, supply_step_k=None,
                                         analytic_knees=False, cooling_cop=3.5)
        fine = RefinedAllocationPolicy(_make_meta(), None)
        rng = np.random.default_rng(123)
        for _ in range(40):
            now = rng.uniform(293., 299., 2)
            free = now + rng.uniform(-.5, .8, 2)
            lower, upper = np.full(2, 294.1), np.full(2, 296.9)
            tw, oat = 310., float(rng.uniform(275., 315.))
            args = (fine.ahu_controllers[0], fine.groups[0], now, free, lower, upper, tw, oat)
            a, b = coarse._allocate(*args), fine._allocate(*args)
            self.assertLessEqual(physical_cost(fine, b, now, free, lower, upper, tw, oat),
                                 physical_cost(coarse, a, now, free, lower, upper, tw, oat) + 1e-9)
            if b is not None:
                self.assertTrue(np.all((b[3] >= 0.) & (b[3] <= 1.)))
                self.assertTrue(np.all((b[4] >= 0.) & (b[4] <= 1. + 1e-12)))


if __name__ == '__main__':
    unittest.main()
