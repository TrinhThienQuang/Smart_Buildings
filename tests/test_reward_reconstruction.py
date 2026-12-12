import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from assess_predictive_trials import assert_reward_reconstruction
from smart_buildings.smart_control.proto.smart_control_reward_pb2 import RewardResponse


class RewardReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.weights = np.array([.6, .2, .2])
        rng = np.random.default_rng(927)
        rows = []
        for components in rng.lognormal(-2., 2., size=(400, 3)):
            response = RewardResponse(
                normalized_productivity_regret=-components[0],
                normalized_energy_cost=components[1],
                normalized_carbon_emission=components[2],
                agent_reward_value=-float(components@self.weights))
            rows.append([response.agent_reward_value, -response.normalized_productivity_regret,
                         response.normalized_energy_cost, response.normalized_carbon_emission])
        self.reward = np.asarray(rows)

    def test_independently_serialized_fields_satisfy_ulp_bound(self):
        assert_reward_reconstruction(self.reward, self.weights)

    def test_changed_serialized_total_is_rejected(self):
        altered = self.reward.copy()
        altered[10, 0] = np.float32(altered[10, 0]-.001)
        with self.assertRaises(AssertionError):
            assert_reward_reconstruction(altered, self.weights)

    def test_nonserialized_fractional_ulp_tampering_is_rejected(self):
        altered = self.reward.copy()
        altered[10, 0] += 1e-12
        with self.assertRaises(AssertionError):
            assert_reward_reconstruction(altered, self.weights)


if __name__ == '__main__':
    unittest.main()
