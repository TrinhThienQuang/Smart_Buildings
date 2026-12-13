"""Unit tests for pure-NumPy Boosting zone encoder, compiled forest, policy, and notebooks."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from smart_buildings.learning.zone_baseline import ZoneFeatureEncoder
from smart_buildings.learning.zone_boosting import (
    BoostingModel,
    FEATURE_NAMES_V1,
    FEATURE_SETS,
    ZoneBoostingFeatureEncoder,
    fit_boosting_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_metadata() -> dict:
    zones = ['VAV_1', 'VAV_2', 'VAV_3']
    field_names = []
    for z in zones:
        field_names.extend([
            f'{z}_zone_air_temperature_sensor',
            f'{z}_zone_air_heating_temperature_setpoint_sensor',
            f'{z}_zone_air_cooling_temperature_setpoint_sensor',
            f'{z}_supply_air_damper_percentage_command',
            f'{z}_reheat_valve_percentage_command',
            f'{z}_supply_air_flowrate_setpoint',
        ])
    for ahu in ('1', '2'):
        field_names.extend([
            f'ahs_{ahu}_outside_air_temperature_sensor',
            f'ahs_{ahu}_supply_air_temperature_sensor',
            f'ahs_{ahu}_supervisor_run_command',
        ])
    field_names.extend([
        'comfort_mode_now',
        'comfort_mode_soon',
        'num_occupants',
        'hod_sin_000',
        'hod_cos_000',
        'dow_sin_000',
        'dow_cos_000',
    ])
    return {
        'observation_field_names': field_names,
        'n_continuous_action': 10,
        'n_discrete_action': 3,
        'zone_action_indices': {
            'VAV_1': {
                'supply_air_damper_percentage_command': 0,
                'reheat_valve_percentage_command': 1,
            },
            'VAV_2': {
                'supply_air_damper_percentage_command': 2,
                'reheat_valve_percentage_command': 3,
            },
            'VAV_3': {
                'supply_air_damper_percentage_command': 4,
                'reheat_valve_percentage_command': 5,
            },
        },
        'ahu_zone_assignments': {
            '1': ['room_1', 'room_2'],
            '2': ['room_3'],
        },
        'observation_normalization_metadata': {
            'zone_air_temperature_sensor': {'sample_mean': 295.0, 'sample_std': 5.0},
            'outside_air_temperature_sensor': {'sample_mean': 290.0, 'sample_std': 10.0},
            'supply_air_temperature_sensor': {'sample_mean': 293.0, 'sample_std': 4.0},
        },
    }


def _make_synthetic_obs(metadata: dict, n_steps: int = 4) -> np.ndarray:
    names = metadata['observation_field_names']
    lookup = {n: i for i, n in enumerate(names)}
    obs = np.zeros((n_steps, len(names)), dtype=np.float64)
    # VAV_1: 290 K (below low=293 by 3 K), VAV_2: 300 K (above high=297 by 3 K), VAV_3: 295 K (in band)
    temps_k = {'VAV_1': 290.0, 'VAV_2': 300.0, 'VAV_3': 295.0}
    for z, tk in temps_k.items():
        obs[:, lookup[f'{z}_zone_air_temperature_sensor']] = (tk - 295.0) / 5.0
        obs[:, lookup[f'{z}_zone_air_heating_temperature_setpoint_sensor']] = 293.0
        obs[:, lookup[f'{z}_zone_air_cooling_temperature_setpoint_sensor']] = 297.0
        obs[:, lookup[f'{z}_supply_air_damper_percentage_command']] = 0.2
        obs[:, lookup[f'{z}_reheat_valve_percentage_command']] = -0.5
        obs[:, lookup[f'{z}_supply_air_flowrate_setpoint']] = 0.1
    for ahu in ('1', '2'):
        obs[:, lookup[f'ahs_{ahu}_outside_air_temperature_sensor']] = 0.5
        obs[:, lookup[f'ahs_{ahu}_supply_air_temperature_sensor']] = -0.25
        obs[:, lookup[f'ahs_{ahu}_supervisor_run_command']] = 1.0
    obs[:, lookup['comfort_mode_now']] = 1.0
    obs[:, lookup['hod_cos_000']] = 1.0
    obs[:, lookup['dow_cos_000']] = 1.0
    return obs


class ZoneBoostingTests(unittest.TestCase):
    def test_v1_encoder_matches_ridge_baseline_exactly(self) -> None:
        meta = _make_synthetic_metadata()
        obs = _make_synthetic_obs(meta, n_steps=5)
        ridge_enc = ZoneFeatureEncoder(meta)
        boost_enc = ZoneBoostingFeatureEncoder(meta, feature_version='zone-v1')
        np.testing.assert_array_equal(boost_enc.transform(obs), ridge_enc.transform(obs))

    def test_v2_ahu_encoder_computes_exact_group_context(self) -> None:
        meta = _make_synthetic_metadata()
        obs = _make_synthetic_obs(meta, n_steps=2)
        enc = ZoneBoostingFeatureEncoder(meta, feature_version='zone-v2-ahu')
        feats = enc.transform(obs)
        self.assertEqual(feats.shape, (2, 3, 21))
        # AHU 1 has VAV_1 (below=3, above=0, signed=+3) and VAV_2 (below=0, above=3, signed=-3)
        for z_idx in (0, 1):
            np.testing.assert_allclose(feats[:, z_idx, 18], 3.0)  # ahu_max_below_heating
            np.testing.assert_allclose(feats[:, z_idx, 19], 3.0)  # ahu_max_above_cooling
            np.testing.assert_allclose(feats[:, z_idx, 20], 0.0)  # ahu_mean_error
        # AHU 2 has VAV_3 only (in band: all zeros)
        np.testing.assert_allclose(feats[:, 2, 18:21], 0.0)

    def test_compiled_hgb_fit_save_load_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(size=(500, len(FEATURE_NAMES_V1))).astype(np.float32)
        y0 = np.clip(0.5 * np.tanh(x[:, 3] - x[:, 4]), -1.0, 1.0)
        y1 = np.clip(-0.4 * np.tanh(x[:, 0]) + 0.2 * x[:, 8], -1.0, 1.0)
        y = np.column_stack([y0, y1]).astype(np.float32)

        model, info = fit_boosting_model(
            x,
            y,
            feature_version='zone-v1',
            backend='hist_gbm',
            max_iter=20,
            max_leaf_nodes=15,
            max_depth=5,
            min_samples_leaf=10,
            random_state=42,
        )
        self.assertLess(info['compiled_max_abs_diff'], 1e-4)
        pred_before = model.predict(x)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'zone_boosting.npz'
            model.save(path)
            restored = BoostingModel.load(path)
            np.testing.assert_array_equal(restored.predict(x), pred_before)
            self.assertEqual(restored.feature_version, 'zone-v1')
            self.assertEqual(list(restored.feature_names), list(FEATURE_SETS['zone-v1']))

    def test_generated_notebooks_are_valid_json(self) -> None:
        for nb_name in ('07_train_boosting.ipynb', '08_submission_boosting.ipynb'):
            path = REPO_ROOT / 'notebooks' / 'boosting' / nb_name
            self.assertTrue(path.is_file(), f'Missing generated notebook: {path}')
            nb = json.loads(path.read_text(encoding='utf-8'))
            self.assertIn('cells', nb)
            self.assertGreater(len(nb['cells']), 0)


if __name__ == '__main__':
    unittest.main()
