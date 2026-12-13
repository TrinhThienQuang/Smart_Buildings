"""Unit tests for the simplified 3-knob Contextual + Pure-NumPy Tree Boosting pipeline."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from smart_buildings.learning.adaptive_contextual import (
    AdaptivePlantConfig,
    AdaptivePlantPolicy,
    CompiledTreeModel,
    ContextualAdaptivePolicy,
    ContextualZoneFeatureEncoder,
    DEFAULT_OCCUPANCY_NORM_CONST,
    DEFAULT_TRAIN_PANEL,
    HOLDOUT_10_SCENARIOS,
    SimpleContextConfig,
    assert_no_holdout_leakage,
    compute_reward_sample_weights,
    decode_occupant_count,
    evaluate_development_gate,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_fake_metadata() -> dict:
    zones = ["VAV_1", "VAV_2", "VAV_3"]
    fields = [
        "hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
        "comfort_mode_now", "comfort_mode_soon", "num_occupants",
        "ahs_ahu_1_outside_air_temperature_sensor", "ahs_ahu_1_supply_air_temperature_sensor", "ahs_ahu_1_supervisor_run_command",
        "ahs_ahu_2_outside_air_temperature_sensor", "ahs_ahu_2_supply_air_temperature_sensor", "ahs_ahu_2_supervisor_run_command",
    ]
    for z in zones:
        fields.extend([
            f"{z}_zone_air_temperature_sensor",
            f"{z}_zone_air_heating_temperature_setpoint_sensor",
            f"{z}_zone_air_cooling_temperature_setpoint_sensor",
            f"{z}_supply_air_damper_percentage_command",
            f"{z}_reheat_valve_percentage_command",
            f"{z}_supply_air_flowrate_setpoint",
        ])
    return {
        "comfort_temp_window": (294.15, 296.15),
        "eco_temp_window": (288.15, 302.15),
        "morning_start_hour": 7,
        "evening_start_hour": 19,
        "n_discrete_action": 3,
        "n_continuous_action": 14,
        "temp_indices": [0, 3],
        "pressure_indices": [1, 4, 7],
        "recirculation_indices": [2, 5],
        "water_indices": [6],
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": 8, "reheat_valve_percentage_command": 9},
            "VAV_2": {"supply_air_damper_percentage_command": 10, "reheat_valve_percentage_command": 11},
            "VAV_3": {"supply_air_damper_percentage_command": 12, "reheat_valve_percentage_command": 13},
        },
        "observation_field_names": fields,
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"], "ahu_2": ["room_3"]},
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
            "outside_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 10.0},
            "supply_air_temperature_sensor": {"sample_mean": 290.0, "sample_std": 5.0},
        },
    }


def _make_obs(
    meta: dict, *, zone_temps_k: tuple[float, float, float], oat_k: float,
    comfort_now: float = 1.0, comfort_soon: float = 1.0, occupants: float = 10.0,
) -> np.ndarray:
    idx = {n: i for i, n in enumerate(meta["observation_field_names"])}
    obs = np.zeros(len(idx), dtype=np.float64)
    obs[idx["hod_cos_000"]] = -1.0
    obs[idx["dow_sin_000"]] = 0.5
    obs[idx["dow_cos_000"]] = 0.5
    obs[idx["comfort_mode_now"]] = comfort_now
    obs[idx["comfort_mode_soon"]] = comfort_soon
    obs[idx["num_occupants"]] = (occupants - DEFAULT_OCCUPANCY_NORM_CONST) / (DEFAULT_OCCUPANCY_NORM_CONST + 1.0)
    for ahu in ("ahu_1", "ahu_2"):
        obs[idx[f"ahs_{ahu}_outside_air_temperature_sensor"]] = oat_k
        obs[idx[f"ahs_{ahu}_supply_air_temperature_sensor"]] = 292.0
        obs[idx[f"ahs_{ahu}_supervisor_run_command"]] = 1.0
    for z, tk in zip(("VAV_1", "VAV_2", "VAV_3"), zone_temps_k):
        obs[idx[f"{z}_zone_air_temperature_sensor"]] = (tk - 295.0) / 5.0
        obs[idx[f"{z}_zone_air_heating_temperature_setpoint_sensor"]] = 294.15
        obs[idx[f"{z}_zone_air_cooling_temperature_setpoint_sensor"]] = 296.15
        obs[idx[f"{z}_reheat_valve_percentage_command"]] = -1.0
        obs[idx[f"{z}_supply_air_flowrate_setpoint"]] = 0.5
    return obs


def _make_dummy_tree(mode: str = "residual", value: float = 0.7) -> CompiledTreeModel:
    f0 = {
        "base_score": 0.0, "max_depth": 1,
        "roots": np.array([0], dtype=np.int32),
        "feature_idx": np.array([0, 0, 0], dtype=np.int32),
        "threshold": np.array([22.0, 0.0, 0.0], dtype=np.float64),
        "left": np.array([1, 1, 2], dtype=np.int32),
        "right": np.array([2, 1, 2], dtype=np.int32),
        "value": np.array([0.0, value, -value], dtype=np.float64),
    }
    f1 = {
        "base_score": 0.0, "max_depth": 1,
        "roots": np.array([0], dtype=np.int32),
        "feature_idx": np.array([3, 0, 0], dtype=np.int32),
        "threshold": np.array([0.5, 0.0, 0.0], dtype=np.float64),
        "left": np.array([1, 1, 2], dtype=np.int32),
        "right": np.array([2, 1, 2], dtype=np.int32),
        "value": np.array([0.0, -value, value], dtype=np.float64),
    }
    return CompiledTreeModel(
        feature_version="zone-v3-ctx", forests=(f0, f1), mode=mode,
        target_scale=(0.20 if mode == "residual" else 1.0),
    )


class SimpleAdaptiveBoostingTests(unittest.TestCase):
    def test_neutral_matches_adaptive_plant_bit_for_bit(self) -> None:
        meta = _make_fake_metadata()
        base = AdaptivePlantConfig.team_v1()
        anchor = AdaptivePlantPolicy(meta, None, config=base)
        ctx = ContextualAdaptivePolicy(meta, None, base_config=base, contextual_config=SimpleContextConfig())
        for obs in (
            _make_obs(meta, zone_temps_k=(291.0, 293.0, 295.0), oat_k=255.0, comfort_now=0.0, comfort_soon=1.0, occupants=0.0),
            _make_obs(meta, zone_temps_k=(294.5, 295.0, 295.5), oat_k=260.0, comfort_now=1.0, comfort_soon=1.0, occupants=12.0),
            _make_obs(meta, zone_temps_k=(297.5, 298.0, 296.0), oat_k=315.0, comfort_now=1.0, comfort_soon=1.0, occupants=15.0),
        ):
            a1, a2 = anchor.get_action(obs), ctx.get_action(obs)
            np.testing.assert_array_equal(a1["continuous_action"], a2["continuous_action"])
            np.testing.assert_array_equal(a1["discrete_action"], a2["discrete_action"])

    def test_three_margin_knobs_work_as_expected(self) -> None:
        self.assertAlmostEqual(decode_occupant_count(-125.0 / 126.0), 0.0, places=6)
        self.assertAlmostEqual(decode_occupant_count((12.0 - 125.0) / 126.0), 12.0, places=5)

        meta = _make_fake_metadata()
        base = AdaptivePlantConfig.team_v1()
        presets = SimpleContextConfig.ablation_presets()

        # When unoccupied during comfort_now, occ_only drops margin to 0 so a 294.3K zone (inside [294.15, 296.15])
        # no longer triggers heating/reheat.
        obs_empty = _make_obs(meta, zone_temps_k=(294.3, 294.3, 294.3), oat_k=290.0, comfort_now=1.0, occupants=0.0)
        p_base = ContextualAdaptivePolicy(meta, None, base_config=base, contextual_config=presets["anchor_neutral"])
        p_occ = ContextualAdaptivePolicy(meta, None, base_config=base, contextual_config=presets["ctx_occ_only"])
        self.assertLess(p_occ.get_action(obs_empty)["continuous_action"][9], p_base.get_action(obs_empty)["continuous_action"][9])

        # In extreme heat (315 K), climate_only relaxes margin so a 295.8K zone needs less cooling damper.
        obs_hot = _make_obs(meta, zone_temps_k=(295.8, 295.8, 295.8), oat_k=315.0, comfort_now=1.0, occupants=10.0)
        p_base2 = ContextualAdaptivePolicy(meta, None, base_config=base, contextual_config=presets["anchor_neutral"])
        p_clim = ContextualAdaptivePolicy(meta, None, base_config=base, contextual_config=presets["ctx_climate_only"])
        self.assertLess(p_clim.get_action(obs_hot)["continuous_action"][8], p_base2.get_action(obs_hot)["continuous_action"][8])

    def test_causal_encoder_online_matches_batch(self) -> None:
        meta = _make_fake_metadata()
        seq = np.stack([
            _make_obs(meta, zone_temps_k=(293.0, 294.0, 295.0), oat_k=270.0, occupants=0.0),
            _make_obs(meta, zone_temps_k=(294.2, 294.5, 294.8), oat_k=272.0, occupants=8.0),
            _make_obs(meta, zone_temps_k=(295.0, 295.5, 296.0), oat_k=275.0, occupants=20.0),
        ])
        batch = ContextualZoneFeatureEncoder(meta, "zone-v3-ctx").transform_episode(seq)
        enc_step = ContextualZoneFeatureEncoder(meta, "zone-v3-ctx")
        online = np.stack([enc_step.transform_step(o) for o in seq])
        np.testing.assert_allclose(online, batch, atol=1e-12)
        self.assertEqual(batch.shape, (3, 3, 24))

    def test_compiled_tree_save_load_direct_and_residual(self) -> None:
        meta = _make_fake_metadata()
        obs = _make_obs(meta, zone_temps_k=(295.0, 296.0, 294.0), oat_k=290.0, occupants=10.0)
        base = AdaptivePlantConfig.team_v1()
        with tempfile.TemporaryDirectory() as tmp:
            # Residual mode
            m_res = _make_dummy_tree("residual", value=0.8)
            p_res = Path(tmp) / "res.npz"
            m_res.save(p_res)
            p0 = ContextualAdaptivePolicy(
                meta, None, base_config=base,
                contextual_config=SimpleContextConfig(boosting_mode="residual", residual_alpha=0.0),
                tree_model=p_res,
            )
            p1 = ContextualAdaptivePolicy(
                meta, None, base_config=base,
                contextual_config=SimpleContextConfig(boosting_mode="residual", residual_alpha=1.0, residual_max_delta=0.15),
                tree_model=p_res,
            )
            a0, a1 = p0.get_action(obs)["continuous_action"], p1.get_action(obs)["continuous_action"]
            np.testing.assert_array_equal(a0[:8], a1[:8])
            self.assertLessEqual(float(np.max(np.abs(a1[8:] - a0[8:]))), 0.15 + 1e-6)

            # Direct distillation mode
            m_dir = _make_dummy_tree("direct", value=0.5)
            p_dir = Path(tmp) / "dir.npz"
            m_dir.save(p_dir)
            p_direct = ContextualAdaptivePolicy(
                meta, None, base_config=base,
                contextual_config=SimpleContextConfig(boosting_mode="direct"),
                tree_model=p_dir,
            )
            ad = p_direct.get_action(obs)["continuous_action"]
            self.assertTrue(np.all(ad >= -1.0) and np.all(ad <= 1.0))
            self.assertEqual(p_direct.prediction_steps, 1)

    def test_leakage_guard_weights_and_gate(self) -> None:
        assert_no_holdout_leakage(DEFAULT_TRAIN_PANEL)
        with self.assertRaises(ValueError):
            assert_no_holdout_leakage(HOLDOUT_10_SCENARIOS)

        w = compute_reward_sample_weights(np.array([-0.01, -0.02, -0.50, -0.01]))
        self.assertGreater(w[0], w[2])

        ref = {f"s{i}": 0.020 for i in range(10)}
        good = {f"s{i}": 0.018 for i in range(10)}
        lucky = {f"s{i}": (0.001 if i == 0 else 0.021) for i in range(10)}
        self.assertTrue(evaluate_development_gate(good, ref)["passes_gate"])
        self.assertFalse(evaluate_development_gate(lucky, ref)["passes_gate"])

    def test_notebooks_syntax_and_zero_ml_imports_in_submission(self) -> None:
        for nb_path in (
            ROOT / "notebooks/boosting/13_train_adaptive_boosting.ipynb",
            ROOT / "notebooks/boosting/14_submission_adaptive_boosting.ipynb",
        ):
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]))

        nb14 = json.loads((ROOT / "notebooks/boosting/14_submission_adaptive_boosting.ipynb").read_text(encoding="utf-8"))
        imported: set[str] = set()
        for cell in nb14["cells"]:
            if cell["cell_type"] == "code":
                for node in ast.walk(ast.parse("".join(cell["source"]))):
                    if isinstance(node, ast.Import):
                        imported.update(a.name.split(".")[0] for a in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        imported.add(node.module.split(".")[0])
        self.assertNotIn("sklearn", imported)
        self.assertNotIn("lightgbm", imported)
        self.assertNotIn("torch", imported)

    def test_load_gated_margin_and_cold_gated_boosting(self) -> None:
        meta = _make_fake_metadata()
        base = AdaptivePlantConfig.team_v1()
        presets = SimpleContextConfig.ablation_presets()

        # 1. Load-gated margin stays identical to anchor when AHU load_ema is 0 (initial/mild load)
        obs_hot = _make_obs(meta, zone_temps_k=(295.8, 295.8, 295.8), oat_k=315.0, comfort_now=1.0, occupants=10.0)
        p_anchor = AdaptivePlantPolicy(meta, None, config=base)
        p_load = ContextualAdaptivePolicy(meta, None, base_config=base, contextual_config=presets["load_gated_margin"])
        np.testing.assert_array_equal(
            p_anchor.get_action(obs_hot)["continuous_action"],
            p_load.get_action(obs_hot)["continuous_action"],
        )
        # Once AHU is saturated (load_ema = 0.95), load_gated_margin relaxes margin and cuts damper vs anchor
        p_load._ahu_load_ema = [0.95, 0.95]
        a_anc2 = p_anchor.get_action(obs_hot)["continuous_action"]
        a_load2 = p_load.get_action(obs_hot)["continuous_action"]
        self.assertLess(a_load2[8], a_anc2[8])

        # 2. Cold-gated boosting does NOT alter actions in hot weather, but blends tree in deep-cold heating
        tree = _make_dummy_tree("direct", value=0.6)
        p_cold = ContextualAdaptivePolicy(
            meta, None, base_config=base, contextual_config=presets["cold_gated_boost_a1.0"], tree_model=tree
        )
        p_ref = AdaptivePlantPolicy(meta, None, config=base)
        np.testing.assert_array_equal(
            p_ref.get_action(obs_hot)["continuous_action"],
            p_cold.get_action(obs_hot)["continuous_action"],
        )

        # Deep cold (-18 C = 255 K) with strong heating demand over several steps activates cold_gated blend
        p_cold2 = ContextualAdaptivePolicy(
            meta, None, base_config=base, contextual_config=presets["cold_gated_boost_a1.0"], tree_model=tree
        )
        p_ref2 = AdaptivePlantPolicy(meta, None, config=base)
        obs_cold = _make_obs(meta, zone_temps_k=(290.0, 290.0, 290.0), oat_k=255.0, comfort_now=1.0, occupants=10.0)
        diff = 0.0
        for _ in range(5):
            a_r = p_ref2.get_action(obs_cold)["continuous_action"]
            a_c = p_cold2.get_action(obs_cold)["continuous_action"]
            diff = max(diff, float(np.max(np.abs(a_c[8:] - a_r[8:]))))
        self.assertGreater(diff, 0.05)


if __name__ == "__main__":
    unittest.main()
