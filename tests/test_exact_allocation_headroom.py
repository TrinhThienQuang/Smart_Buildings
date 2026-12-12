import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from probe_exact_allocation_headroom import oracle_command
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from test_adaptive_plant_policy import _make_meta, _make_obs


class ExactAllocationCommandTests(unittest.TestCase):
    def test_original_state_and_gains_reproduce_final_action_without_mutation(self):
        p = AlignedBandPolicy(_make_meta(), None, pump_reset=True)
        allocator = p._allocate
        captured = []
        def capture(ctrl, inds, now, free, lower, upper, tw, oat):
            captured.append((ctrl, inds, lower.copy(), upper.copy(), tw, oat))
            return allocator(ctrl, inds, now, free, lower, upper, tw, oat)
        p._allocate = capture
        for step in range(24):
            captured.clear()
            obs = _make_obs(t1_k=285.+step*.25, t2_k=298.-step*.1, oat_k=250.+step)
            action = p.get_action(obs)
            allocations = list(captured)
            theta = p.theta.copy()
            saved_history = [{k: v.copy() for k, v in a.items()} for a, _ in p.history]
            counterfactual = oracle_command(p, action, allocations,
                                           p.diagnostic['now'], p.diagnostic['free'], p.theta[:, 1]/1000.)
            for k in action:
                np.testing.assert_array_equal(action[k], counterfactual[k])
            np.testing.assert_array_equal(theta, p.theta)
            for saved, (actual, _) in zip(saved_history, p.history):
                for k in saved: np.testing.assert_array_equal(saved[k], actual[k])


if __name__ == '__main__':
    unittest.main()
