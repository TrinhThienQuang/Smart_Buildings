"""Gen-3.5 / Ridge V6: Zero-Shot & On-Policy Residual-Load Ridge on `VacancyAwareThermalPolicy`.

Combines the frozen Gen-3.5 teacher `VacancyAwareThermalPolicy` (`0.01028` Public LB /
`0.007601` CV10, Trinh Thien Quang) with bounded Lipschitz 4-Way Regime
`ResidualLoadRidgeModel` (76–96 linear parameters ~10–12 KB, pure NumPy,
`Internet: Off`, `allow_pickle=False`).

Supports two complementary tracks targeting `< 0.010` (`0.009xx`) Public LB:
1. **Track A — Zero-Shot & Tuned Transfer (`09_eval_ridge_v6_vacancy.ipynb`)**:
   Transfers Phong's V5-B champion (`v5b_res_4way_s100_d075`, SHA `802f07b1...`,
   `0.01261` Public LB) directly onto `VacancyAwareThermalPolicy` with zero retraining,
   sweeping `residual_scale`, `vacancy_grace_steps`, and Ridge-enabled tighter
   `comfort_margin`, alongside pure no-Ridge ablations.
2. **Track B — On-Policy Collection & Retraining (`10_collect_v6_vacancy_rollouts.ipynb` +
   `10_train_eval_ridge_v6_onpolicy.ipynb`)**:
   Collects 20 training scenarios (`buildings 1, 2, 4, 5`, 0% holdout leakage) using
   bit-for-bit `InstrumentedVacancyTeacher` + exact 2-step `r_free` residuals under
   `v22`'s true 15K setback / 3-hour recovery / 350K water / vacancy dynamics, then
   trains on-policy 4-Way Residual-Load Ridge (`zone-v1`, `zone-v2-linear`, `zone-v1-tanh`).

By overriding `_update(temperature)` cleanly without mutating any of the 5 parent
economic/vacancy subclasses (`EconomicThermalPolicy` -> `NightBandThermalPolicy` ->
`RampedThermalPolicy` -> `StoredCoolingPolicy` -> `VacancyAwareThermalPolicy`),
`ResidualVacancyThermalPolicy` guarantees:
- Bit-for-bit action parity with `VacancyAwareThermalPolicy` at `residual_scale == 0.0`.
- Exact `vav_id` zone alignment between AHU-ordered policy zones and alphabetically
  ordered `ZoneFeatureEncoder.zones`.
- Full causal `self.history[-1]` sync after pump reset and demand-water updates.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

try:
    from smart_buildings.learning.rollout_dataset import (
        TRAIN_BUILDINGS,
        load_collection,
        temporal_indices,
    )
    from smart_buildings.learning.thermal_ridge import (
        DEFAULT_MIN_MODEL_UPDATES,
        HOLDOUT_10_SCENARIOS,
        HOLDOUT_SMOKE_2_SCENARIOS,
        RESIDUAL_CLIP_TARGET_K,
        RESIDUAL_MODEL_KIND,
        TRAIN_20_SCENARIOS,
        TRAIN_SMOKE_2_SCENARIOS,
        ResidualLoadRidgeModel,
        _extract_metrics,
        _load_episode_residuals,
        _regression_metrics,
        _save_rollout_files,
        sha256_file,
    )
    from smart_buildings.learning.vacancy_teacher import (
        VACANCY_ECONOMIC_OPTIONS,
        VACANCY_TEACHER_CONFIG,
        AdaptivePlantConfig,
        VacancyAwareThermalPolicy,
    )
    from smart_buildings.learning.zone_baseline import (
        FEATURE_SCHEMAS,
        FEATURE_VERSION,
        ZoneFeatureEncoder,
        compute_reward_weights,
    )
except ModuleNotFoundError:  # pragma: no cover - standalone Kaggle snapshot fallback
    from rollout_dataset import (  # type: ignore[no-redef]
        TRAIN_BUILDINGS,
        load_collection,
        temporal_indices,
    )
    from thermal_ridge import (  # type: ignore[no-redef]
        DEFAULT_MIN_MODEL_UPDATES,
        HOLDOUT_10_SCENARIOS,
        HOLDOUT_SMOKE_2_SCENARIOS,
        RESIDUAL_CLIP_TARGET_K,
        RESIDUAL_MODEL_KIND,
        TRAIN_20_SCENARIOS,
        TRAIN_SMOKE_2_SCENARIOS,
        ResidualLoadRidgeModel,
        _extract_metrics,
        _load_episode_residuals,
        _regression_metrics,
        _save_rollout_files,
        sha256_file,
    )
    from vacancy_teacher import (  # type: ignore[no-redef]
        VACANCY_ECONOMIC_OPTIONS,
        VACANCY_TEACHER_CONFIG,
        AdaptivePlantConfig,
        VacancyAwareThermalPolicy,
    )
    from zone_baseline import (  # type: ignore[no-redef]
        FEATURE_SCHEMAS,
        FEATURE_VERSION,
        ZoneFeatureEncoder,
        compute_reward_weights,
    )

VACANCY_TEACHER_POLICY_KEY = "vacancy_teacher"

DEFAULT_V5B_CHAMPION_SHA256 = (
    "802f07b1dc473f098cc6f480e64ab05412263ab0d6b3e7b175f4e649a2f5397e"
)

DEFAULT_V6_EVAL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "v22_vacancy_teacher",
        "use_model": False,
        "residual_scale": 0.0,
        "max_delta_k": None,
        "economic_overrides": {},
    },
    {
        "name": "v6_v22_res_s075",
        "use_model": True,
        "residual_scale": 0.75,
        "max_delta_k": 0.75,
        "economic_overrides": {},
    },
    {
        "name": "v6_v22_res_s100",
        "use_model": True,
        "residual_scale": 1.00,
        "max_delta_k": 0.75,
        "economic_overrides": {},
    },
    {
        "name": "v6_v22_res_s125",
        "use_model": True,
        "residual_scale": 1.25,
        "max_delta_k": 0.75,
        "economic_overrides": {},
    },
    {
        "name": "v6_v22_res_s100_g6",
        "use_model": True,
        "residual_scale": 1.00,
        "max_delta_k": 0.75,
        "economic_overrides": {"vacancy_grace_steps": 6},
    },
    {
        "name": "v6_v22_res_s100_m005_g6",
        "use_model": True,
        "residual_scale": 1.00,
        "max_delta_k": 0.75,
        "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
    },
    {
        "name": "v22_teacher_m005_g6",
        "use_model": False,
        "residual_scale": 0.0,
        "max_delta_k": None,
        "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
    },
    {
        "name": "v6_v22_res_s100_m005_g3",
        "use_model": True,
        "residual_scale": 1.00,
        "max_delta_k": 0.75,
        "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 3},
    },
)

DEFAULT_V6_ONPOLICY_TRAIN_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "v6op_4way_v1_s100_d075",
        "feature_version": "zone-v1",
        "regime_mode": "comfort_hc",
        "alpha": 50000.0,
        "max_delta_k": 0.75,
        "residual_scale": 1.00,
        "min_model_updates": DEFAULT_MIN_MODEL_UPDATES,
        "weight_mode": "none",
    },
    {
        "name": "v6op_4way_v1_s125_d100",
        "feature_version": "zone-v1",
        "regime_mode": "comfort_hc",
        "alpha": 50000.0,
        "max_delta_k": 1.00,
        "residual_scale": 1.25,
        "min_model_updates": DEFAULT_MIN_MODEL_UPDATES,
        "weight_mode": "none",
    },
    {
        "name": "v6op_4way_v2lin_s100_d075",
        "feature_version": "zone-v2-linear",
        "regime_mode": "comfort_hc",
        "alpha": 50000.0,
        "max_delta_k": 0.75,
        "residual_scale": 1.00,
        "min_model_updates": DEFAULT_MIN_MODEL_UPDATES,
        "weight_mode": "none",
    },
    {
        "name": "v6op_4way_v2lin_s125_d100",
        "feature_version": "zone-v2-linear",
        "regime_mode": "comfort_hc",
        "alpha": 50000.0,
        "max_delta_k": 1.00,
        "residual_scale": 1.25,
        "min_model_updates": DEFAULT_MIN_MODEL_UPDATES,
        "weight_mode": "none",
    },
    {
        "name": "v6op_4way_tanh_s100_d075",
        "feature_version": "zone-v1-tanh",
        "regime_mode": "comfort_hc",
        "alpha": 50000.0,
        "max_delta_k": 0.75,
        "residual_scale": 1.00,
        "min_model_updates": DEFAULT_MIN_MODEL_UPDATES,
        "weight_mode": "none",
    },
)


def resolve_vacancy_config(
    config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
) -> AdaptivePlantConfig:
    if config is None:
        return AdaptivePlantConfig(**VACANCY_TEACHER_CONFIG)
    if isinstance(config, AdaptivePlantConfig):
        return config
    if isinstance(config, (str, Path)):
        return AdaptivePlantConfig.from_json(config)
    return AdaptivePlantConfig(**dict(config))


def resolve_economic_options(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    opts = dict(VACANCY_ECONOMIC_OPTIONS)
    if overrides:
        unknown = sorted(set(overrides) - set(opts))
        if unknown:
            raise ValueError(f"Unknown VacancyAwareThermalPolicy economic options: {unknown}")
        opts.update(dict(overrides))
    return opts


def canonical_options_json(
    config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    economic_overrides: Mapping[str, Any] | None = None,
) -> str:
    payload = {
        "config": resolve_vacancy_config(config).to_dict(),
        "economic_options": resolve_economic_options(economic_overrides),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def canonical_options_sha256(
    config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    economic_overrides: Mapping[str, Any] | None = None,
) -> str:
    payload = {
        "config": resolve_vacancy_config(config).to_dict(),
        "economic_options": resolve_economic_options(economic_overrides),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class InstrumentedVacancyTeacher(VacancyAwareThermalPolicy):
    """Bit-for-bit identical wrapper around `VacancyAwareThermalPolicy` recording 2-step `r_free`."""

    name = VACANCY_TEACHER_POLICY_KEY

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
        economic_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        cfg = resolve_vacancy_config(config)
        opts = resolve_economic_options(economic_overrides)
        self._trace_temp_k: list[np.ndarray] = []
        self._trace_pred_t2_k: list[np.ndarray] = []
        self._trace_one_plus_bg: list[np.ndarray] = []
        self._trace_model_updates: list[int] = []
        self._step_pred: np.ndarray | None = None
        self._step_one_plus_bg: np.ndarray | None = None
        super().__init__(dict(building_meta_data), action_spec, config=cfg, **opts)
        self.policy_zone_ids = tuple(z["vav_id"] for z in self.zones)
        self.encoder_zone_ids = tuple(sorted(building_meta_data["zone_action_indices"]))
        policy_pos = {vav_id: idx for idx, vav_id in enumerate(self.policy_zone_ids)}
        missing = [v for v in self.encoder_zone_ids if v not in policy_pos]
        if missing:
            raise ValueError(f"Vacancy teacher missing zone mappings for {missing}")
        self._encoder_to_policy = np.array(
            [policy_pos[vav_id] for vav_id in self.encoder_zone_ids], dtype=int
        )

    def _init_trace_buffers(self) -> None:
        self._trace_temp_k = []
        self._trace_pred_t2_k = []
        self._trace_one_plus_bg = []
        self._trace_model_updates = []
        self._step_pred = None
        self._step_one_plus_bg = None

    def reset(self) -> None:
        super().reset()
        self._init_trace_buffers()

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        result = super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
        if self._step_pred is not None and self._step_one_plus_bg is not None:
            if result is None:
                self._step_pred[inds] = free
                self._step_one_plus_bg[inds] = 1.0
            else:
                _setpoint, pressure, _recirc, damper, _valve, pred = result
                b = self.theta[inds, 1] / 1000.0
                maximum = 2.0 * np.sqrt(pressure / 2000.0)
                flow = damper * maximum
                g = 1206.0 * flow
                self._step_pred[inds] = pred
                self._step_one_plus_bg[inds] = 1.0 + b * g
        return result

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        n = len(self.zones)
        self._step_pred = np.full(n, np.nan, dtype=np.float64)
        self._step_one_plus_bg = np.ones(n, dtype=np.float64)
        action = super().get_action(obs)
        obs_arr = np.asarray(obs, dtype=np.float64)
        temp_k = obs_arr[self.t_indices] * self._zone_std + self._zone_mean
        if np.isnan(self._step_pred).any():
            nan_mask = np.isnan(self._step_pred)
            self._step_pred[nan_mask] = self.diagnostic["free"][nan_mask]
        self._trace_temp_k.append(temp_k.copy())
        self._trace_pred_t2_k.append(self._step_pred.copy())
        self._trace_one_plus_bg.append(self._step_one_plus_bg.copy())
        self._trace_model_updates.append(int(self.model_updates))
        self._step_pred = None
        self._step_one_plus_bg = None
        return action

    def compute_thermal_residuals(
        self,
        *,
        min_model_updates: int = DEFAULT_MIN_MODEL_UPDATES,
        clip_target_k: float = RESIDUAL_CLIP_TARGET_K,
    ) -> dict[str, np.ndarray]:
        """Compute 2-step free-space residuals aligned to `ZoneFeatureEncoder.zones`."""
        n_enc = len(self.encoder_zone_ids)
        steps = len(self._trace_temp_k)
        if steps == 0:
            empty_f = np.empty((0, n_enc), dtype=np.float32)
            return {
                "zone_ids": np.array(self.encoder_zone_ids),
                "r_free_target": empty_f,
                "valid_mask": np.empty((0,), dtype=bool),
                "temp_k": empty_f.copy(),
                "pred_t2_k": empty_f.copy(),
                "one_plus_bg": empty_f.copy(),
                "model_updates": np.empty((0,), dtype=np.int32),
                "min_model_updates": np.array(int(min_model_updates), dtype=np.int32),
                "clip_target_k": np.array(float(clip_target_k), dtype=np.float32),
            }

        perm = self._encoder_to_policy
        temp_k = np.asarray(self._trace_temp_k, dtype=np.float64)[:, perm]
        pred_t2_k = np.asarray(self._trace_pred_t2_k, dtype=np.float64)[:, perm]
        one_plus_bg = np.asarray(self._trace_one_plus_bg, dtype=np.float64)[:, perm]
        model_updates = np.asarray(self._trace_model_updates, dtype=np.int32)

        r_free_target = np.zeros((steps, n_enc), dtype=np.float32)
        valid_mask = np.zeros(steps, dtype=bool)
        if steps > 2:
            raw_r = one_plus_bg[:-2] * (temp_k[2:] - pred_t2_k[:-2])
            finite_rows = np.isfinite(raw_r).all(axis=1)
            safe_raw = np.where(np.isfinite(raw_r), raw_r, 0.0)
            r_free_target[:-2] = np.clip(safe_raw, -clip_target_k, clip_target_k).astype(
                np.float32
            )
            valid_mask[:-2] = (model_updates[:-2] >= int(min_model_updates)) & finite_rows

        return {
            "zone_ids": np.array(self.encoder_zone_ids),
            "r_free_target": r_free_target,
            "valid_mask": valid_mask,
            "temp_k": temp_k.astype(np.float32),
            "pred_t2_k": pred_t2_k.astype(np.float32),
            "one_plus_bg": one_plus_bg.astype(np.float32),
            "model_updates": model_updates,
            "min_model_updates": np.array(int(min_model_updates), dtype=np.int32),
            "clip_target_k": np.array(float(clip_target_k), dtype=np.float32),
        }


def build_vacancy_teacher_policy_class(
    *,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    economic_overrides: Mapping[str, Any] | None = None,
    policy_name: str = "v22_vacancy_teacher",
) -> type:
    """Build exact frozen `VacancyAwareThermalPolicy` (with optional economic overrides)."""
    cfg = resolve_vacancy_config(teacher_config)
    opts = resolve_economic_options(economic_overrides)

    class FrozenVacancyTeacherPolicy(VacancyAwareThermalPolicy):
        name = policy_name
        last_instance = None

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None) -> None:
            super().__init__(dict(building_meta_data), action_spec, config=cfg, **opts)
            self.economic_options = dict(opts)
            self.prediction_steps = 0
            self.fallback_steps = 0
            self.action_calls = 0
            type(self).last_instance = self

        def reset(self) -> None:
            super().reset()
            self.prediction_steps = 0
            self.fallback_steps = 0
            self.action_calls = 0

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            self.action_calls += 1
            return super().get_action(obs)

    return FrozenVacancyTeacherPolicy


def build_residual_vacancy_policy_class(
    *,
    model_path: str | Path,
    expected_model_sha256: str | None = None,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    economic_overrides: Mapping[str, Any] | None = None,
    residual_scale_override: float | None = None,
    max_delta_k_override: float | None = None,
    policy_name: str = "v6_vacancy_residual_ridge",
) -> type:
    """Build `VacancyAwareThermalPolicy` enhanced with bounded Lipschitz `ResidualLoadRidgeModel`."""
    cfg = resolve_vacancy_config(teacher_config)
    opts = resolve_economic_options(economic_overrides)

    resolved_model_path = Path(model_path).resolve()
    model_sha = sha256_file(resolved_model_path)
    if expected_model_sha256 and model_sha != expected_model_sha256:
        raise ValueError(
            f"Model SHA-256 mismatch for {resolved_model_path}: "
            f"expected {expected_model_sha256}, got {model_sha}"
        )
    loaded_model = ResidualLoadRidgeModel.load(resolved_model_path)
    eff_scale = (
        float(loaded_model.residual_scale)
        if residual_scale_override is None
        else float(residual_scale_override)
    )
    eff_max_delta = (
        float(loaded_model.max_delta_k)
        if max_delta_k_override is None
        else float(max_delta_k_override)
    )
    if not np.isfinite(eff_scale) or eff_scale < 0:
        raise ValueError(f"Invalid residual_scale: {eff_scale!r}")
    if not np.isfinite(eff_max_delta) or eff_max_delta <= 0:
        raise ValueError(f"Invalid max_delta_k: {eff_max_delta!r}")

    class ResidualVacancyThermalPolicy(VacancyAwareThermalPolicy):
        name = policy_name
        last_instance = None

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None) -> None:
            self._current_obs: np.ndarray | None = None
            self.model = loaded_model
            self.model_path = resolved_model_path
            self.model_sha256 = model_sha
            self.residual_scale = eff_scale
            self.max_delta_k = eff_max_delta
            self.min_model_updates = int(loaded_model.min_model_updates)
            self.economic_options = dict(opts)
            self.encoder = ZoneFeatureEncoder(
                building_meta_data, feature_version=loaded_model.feature_version
            )
            super().__init__(dict(building_meta_data), action_spec, config=cfg, **opts)
            enc_pos = {vav_id: idx for idx, vav_id in enumerate(self.encoder.zones)}
            self._policy_to_encoder = np.array(
                [enc_pos.get(z["vav_id"], -1) for z in self.zones], dtype=int
            )
            self._mapped_mask = self._policy_to_encoder >= 0
            self.last_free_raw: np.ndarray | None = None
            self.last_free_corrected: np.ndarray | None = None
            self.prediction_steps = 0
            self.fallback_steps = 0
            self.action_calls = 0
            type(self).last_instance = self

        def reset(self) -> None:
            super().reset()
            self._current_obs = None
            self.last_free_raw = None
            self.last_free_corrected = None
            if getattr(self, "encoder", None) is not None:
                self.encoder.reset()
            self.prediction_steps = 0
            self.fallback_steps = 0
            self.action_calls = 0

        def _update(self, temperature: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            now, free = super()._update(temperature)
            self.last_free_raw = free.copy()
            free_for_alloc = free
            if self._current_obs is not None and self.encoder is not None:
                try:
                    features = self.encoder.transform_step(self._current_obs)
                    if self.residual_scale != 0.0 and self.model_updates >= self.min_model_updates:
                        r_hat_enc = self.model.predict(features)
                        if self.max_delta_k < self.model.max_delta_k:
                            r_hat_enc = np.clip(r_hat_enc, -self.max_delta_k, self.max_delta_k)
                        r_hat = np.zeros(len(self.zones), dtype=np.float64)
                        if np.any(self._mapped_mask):
                            r_hat[self._mapped_mask] = r_hat_enc[
                                self._policy_to_encoder[self._mapped_mask]
                            ]
                        free_for_alloc = np.clip(
                            free + self.residual_scale * r_hat,
                            temperature - 10.0,
                            temperature + 10.0,
                        )
                        self.prediction_steps += 1
                except (ValueError, FloatingPointError):
                    self.fallback_steps += 1
                    free_for_alloc = free
            self.last_free_corrected = free_for_alloc.copy()
            return now, free_for_alloc

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            self._current_obs = np.asarray(obs, dtype=float)
            self.action_calls += 1
            try:
                return super().get_action(obs)
            finally:
                self._current_obs = None

    return ResidualVacancyThermalPolicy


def _is_valid_collected_vacancy_episode(
    policy_dir: Path,
    *,
    expected_steps: int,
    expected_options_sha256: str,
) -> dict[str, Any] | None:
    required = (
        "rollout.npz",
        "rollout_metadata.json",
        "summary.json",
        "timeseries.csv",
        "thermal_residuals.npz",
    )
    if not all((policy_dir / name).is_file() for name in required):
        return None
    try:
        meta = json.loads((policy_dir / "rollout_metadata.json").read_text(encoding="utf-8"))
        summary = json.loads((policy_dir / "summary.json").read_text(encoding="utf-8"))
        if (
            meta.get("num_steps") != expected_steps
            or summary.get("total_steps") != expected_steps
            or meta.get("policy_key") != VACANCY_TEACHER_POLICY_KEY
        ):
            return None
        if meta.get("teacher_options_sha256") != expected_options_sha256:
            return None
        with np.load(policy_dir / "thermal_residuals.npz", allow_pickle=False) as res:
            valid_mask = res["valid_mask"]
            r_free = res["r_free_target"]
            if len(valid_mask) != expected_steps or r_free.shape[0] != expected_steps:
                return None
            valid_steps = int(valid_mask.sum())
            res_mae = float(np.mean(np.abs(r_free[valid_mask]))) if valid_steps else 0.0
            res_rmse = (
                float(np.sqrt(np.mean(np.square(r_free[valid_mask])))) if valid_steps else 0.0
            )
        metrics = _extract_metrics(summary, expected_steps)
        return {
            **metrics,
            "valid_residual_steps": valid_steps,
            "residual_mae_k": res_mae,
            "residual_rmse_k": res_rmse,
            "from_cache": True,
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _default_collect_vacancy_episode(
    *,
    comp_path: Path,
    out_path: Path,
    building: str,
    weather: str,
    steps: int,
    seed: int,
    teacher_config: AdaptivePlantConfig,
    economic_overrides: Mapping[str, Any],
    options_sha: str,
    min_model_updates: int,
    clip_target_k: float,
) -> dict[str, Any]:
    """Run one training episode of `VacancyAwareThermalPolicy` using official `evaluate.py` APIs."""
    from smart_buildings import evaluate as eval_mod

    scenario_dir = comp_path / "smart_buildings/training_scenarios" / building / weather
    gin_config_path = scenario_dir / "config.gin"
    if not gin_config_path.is_file():
        raise FileNotFoundError(f"Missing scenario config.gin at {scenario_dir}")

    random.seed(seed)
    np.random.seed(seed)

    env = eval_mod.load_hybrid_environment(gin_config_path)
    tracker = eval_mod.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    building_meta_data = eval_mod.create_building_meta_data(env, scenario_dir)
    action_spec = env.action_spec()
    policy = InstrumentedVacancyTeacher(
        building_meta_data,
        action_spec,
        config=teacher_config,
        economic_overrides=economic_overrides,
    )

    tracker.reset()
    obs = tracker.last_obs
    rollout_records: list[dict[str, Any]] = []
    step_times: list[float] = []

    for _ in range(steps):
        observation = np.asarray(obs).copy()
        raw_action = policy.get_action(obs)
        action = eval_mod.validate_action(raw_action, action_spec)
        continuous_action = action["continuous_action"].copy()
        discrete_action = action["discrete_action"].copy()

        t0 = time.time()
        obs, reward, terminated, truncated, _ = tracker.step(action)
        step_times.append(time.time() - t0)
        rollout_records.append(
            {
                "observation": observation,
                "continuous_action": continuous_action,
                "discrete_action": discrete_action,
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
        )
        if terminated or truncated:
            break

    if len(rollout_records) != steps:
        raise ValueError(
            f"Incomplete collected episode {building}/{weather}: {len(rollout_records)} != {steps}"
        )

    scenario_results_dir = out_path / building / weather
    policy_dir = scenario_results_dir / VACANCY_TEACHER_POLICY_KEY
    policy_dir.mkdir(parents=True, exist_ok=True)

    metadata_keys = (
        "observation_field_names",
        "n_discrete_action",
        "n_continuous_action",
        "temp_indices",
        "pressure_indices",
        "water_indices",
        "recirculation_indices",
        "zone_action_indices",
        "zone_temp_indices",
        "ahu_zone_assignments",
        "observation_normalization_metadata",
        "action_normalization_metadata",
    )
    action_fields: dict[str, list[dict[str, str]]] = {
        "continuous_actions": [],
        "discrete_actions": [],
    }
    for device, field in env._device_action_tuples:
        key = "discrete_actions" if "run_command" in field else "continuous_actions"
        action_fields[key].append({"device": str(device), "setpoint": str(field)})

    eval_sha = sha256_file(eval_mod.__file__)
    gin_sha = sha256_file(gin_config_path)
    metadata = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "building": building,
        "weather": weather,
        "episode_id": f"{building}/{weather}/{VACANCY_TEACHER_POLICY_KEY}",
        "policy_key": VACANCY_TEACHER_POLICY_KEY,
        "policy_name": VACANCY_TEACHER_POLICY_KEY,
        "requested_steps": steps,
        "stopped_by_step_limit": not (
            rollout_records[-1]["terminated"] or rollout_records[-1]["truncated"]
        ),
        "alignment": "observations[t] -> sent actions[t] -> rewards[t]",
        "action_semantics": "Validated normalized commands, before simulator actuator floors",
        "teacher_options_sha256": options_sha,
        "building_metadata": {key: building_meta_data[key] for key in metadata_keys},
        "action_fields": action_fields,
        "source": {
            "evaluate_sha256": eval_sha,
            "config_gin_sha256": gin_sha,
        },
    }
    _save_rollout_files(rollout_records, policy_dir, metadata)

    residuals = policy.compute_thermal_residuals(
        min_model_updates=min_model_updates, clip_target_k=clip_target_k
    )
    np.savez_compressed(policy_dir / "thermal_residuals.npz", **residuals)

    summary = eval_mod.save_data(tracker, scenario_results_dir, VACANCY_TEACHER_POLICY_KEY)
    summary.update(
        {
            "seconds_per_step": float(np.mean(step_times)) if step_times else 0.0,
            "n_discrete_action": building_meta_data["n_discrete_action"],
            "n_continuous_action": building_meta_data["n_continuous_action"],
            "num_zone_temp_features": len(building_meta_data["zone_temp_indices"]),
            "num_ahus": len(building_meta_data["ahu_zone_assignments"]),
            "teacher_options_sha256": options_sha,
        }
    )
    (policy_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    metrics = _extract_metrics(summary, steps)
    valid_mask = residuals["valid_mask"]
    r_free = residuals["r_free_target"]
    valid_steps = int(valid_mask.sum())
    res_mae = float(np.mean(np.abs(r_free[valid_mask]))) if valid_steps else 0.0
    res_rmse = float(np.sqrt(np.mean(np.square(r_free[valid_mask])))) if valid_steps else 0.0
    row = {
        "building": building,
        "weather": weather,
        "steps": steps,
        "seed": seed,
        **metrics,
        "valid_residual_steps": valid_steps,
        "residual_mae_k": res_mae,
        "residual_rmse_k": res_rmse,
        "from_cache": False,
    }
    print(
        f"[V6-COL] {building}/{weather:12s} | score={row['score']:.5f} "
        f"(C={row['comfort_regret']:.4f} E={row['energy_cost']:.4f} Cb={row['carbon_emission']:.4f}) | "
        f"r_free MAE={res_mae:.4f}K RMSE={res_rmse:.4f}K ({valid_steps}/{steps})",
        flush=True,
    )
    return row


_FORK_V6_COLLECT_CTX: dict[str, Any] = {}


def _fork_v6_collect_worker(task: tuple[str, str]) -> tuple[str, str, dict[str, Any]]:
    building, weather = task
    ctx = _FORK_V6_COLLECT_CTX
    row = ctx["episode_runner"](
        comp_path=ctx["comp_path"],
        out_path=ctx["out_path"],
        building=building,
        weather=weather,
        steps=ctx["steps"],
        seed=ctx["seed"],
        teacher_config=ctx["teacher_config"],
        economic_overrides=ctx["economic_overrides"],
        options_sha=ctx["options_sha"],
        min_model_updates=ctx["min_model_updates"],
        clip_target_k=ctx["clip_target_k"],
    )
    return building, weather, row


def collect_vacancy_rollouts(
    *,
    comp_dir: str | Path,
    output_dir: str | Path,
    scenarios: Sequence[Sequence[str]] = TRAIN_20_SCENARIOS,
    steps: int = 8640,
    seed: int = 42,
    resume: bool = True,
    num_workers: int = 1,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    economic_overrides: Mapping[str, Any] | None = None,
    teacher_source_text: str | None = None,
    min_model_updates: int = DEFAULT_MIN_MODEL_UPDATES,
    clip_target_k: float = RESIDUAL_CLIP_TARGET_K,
    episode_runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect Gen-3.5 `VacancyAwareThermalPolicy` train rollouts + 2-step `r_free` (zero holdout leakage)."""
    if int(num_workers) < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers!r}")
    comp_path = Path(comp_dir).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in scenarios:
        building, weather = str(entry[0]), str(entry[1])
        if building not in TRAIN_BUILDINGS:
            raise ValueError(
                f"Training rollout collection forbids non-train building {building!r}. "
                f"Allowed: {sorted(TRAIN_BUILDINGS)}"
            )
        pair = (building, weather)
        if pair in seen:
            raise ValueError(f"Duplicate training scenario: {pair}")
        seen.add(pair)
        pairs.append(pair)

    cfg = resolve_vacancy_config(teacher_config)
    econ_opts = resolve_economic_options(economic_overrides)
    options_sha = canonical_options_sha256(cfg, econ_opts)

    teacher_dir = out_path / "teacher"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    (teacher_dir / "best_config.json").write_text(
        json.dumps(cfg.to_dict(), sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    (teacher_dir / "economic_options.json").write_text(
        json.dumps(econ_opts, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    if teacher_source_text is not None:
        (teacher_dir / "vacancy_teacher.py").write_text(
            teacher_source_text, encoding="utf-8", newline="\n"
        )
    else:
        local_teacher = Path(__file__).with_name("vacancy_teacher.py")
        if local_teacher.is_file():
            (teacher_dir / "vacancy_teacher.py").write_text(
                local_teacher.read_text(encoding="utf-8"), encoding="utf-8", newline="\n"
            )

    use_default_runner = episode_runner is None
    runner = _default_collect_vacancy_episode if episode_runner is None else episode_runner

    rows_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    pending: list[tuple[str, str]] = []

    for building, weather in pairs:
        policy_dir = out_path / building / weather / VACANCY_TEACHER_POLICY_KEY
        if resume:
            cached = _is_valid_collected_vacancy_episode(
                policy_dir, expected_steps=steps, expected_options_sha256=options_sha
            )
            if cached is not None:
                row = {"building": building, "weather": weather, "steps": steps, "seed": seed, **cached}
                rows_by_pair[(building, weather)] = row
                print(
                    f"[CACHE ] {building}/{weather:12s} | score={row['score']:.5f} | "
                    f"r_free MAE={row['residual_mae_k']:.4f}K",
                    flush=True,
                )
                continue
        pending.append((building, weather))

    cwd = Path.cwd()
    try:
        if use_default_runner:
            os.chdir(comp_path)
        can_fork = (
            int(num_workers) > 1
            and len(pending) > 1
            and use_default_runner
            and "fork" in multiprocessing.get_all_start_methods()
        )
        if can_fork:
            workers = min(int(num_workers), len(pending), os.cpu_count() or int(num_workers))
            print(
                f"Collecting {len(pending)} V6 vacancy rollout episodes across {workers} CPU workers (fork)...",
                flush=True,
            )
            _FORK_V6_COLLECT_CTX.clear()
            _FORK_V6_COLLECT_CTX.update(
                {
                    "comp_path": comp_path,
                    "out_path": out_path,
                    "steps": steps,
                    "seed": seed,
                    "teacher_config": cfg,
                    "economic_overrides": econ_opts,
                    "options_sha": options_sha,
                    "min_model_updates": min_model_updates,
                    "clip_target_k": clip_target_k,
                    "episode_runner": runner,
                }
            )
            try:
                mp_ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                    futures = [pool.submit(_fork_v6_collect_worker, task) for task in pending]
                    for fut in as_completed(futures):
                        b, w, row = fut.result()
                        rows_by_pair[(b, w)] = row
            finally:
                _FORK_V6_COLLECT_CTX.clear()
        else:
            if int(num_workers) > 1 and len(pending) > 1 and use_default_runner:
                print(
                    "Note: fork start method unavailable on this OS; collecting sequentially.",
                    flush=True,
                )
            for building, weather in pending:
                row = runner(
                    comp_path=comp_path,
                    out_path=out_path,
                    building=building,
                    weather=weather,
                    steps=steps,
                    seed=seed,
                    teacher_config=cfg,
                    economic_overrides=econ_opts,
                    options_sha=options_sha,
                    min_model_updates=min_model_updates,
                    clip_target_k=clip_target_k,
                )
                rows_by_pair[(building, weather)] = row
    finally:
        os.chdir(cwd)

    rows = [rows_by_pair[pair] for pair in pairs]
    cols = [
        "building",
        "weather",
        "steps",
        "seed",
        "score",
        "mean_reward",
        "total_reward",
        "comfort_regret",
        "energy_cost",
        "carbon_emission",
        "valid_residual_steps",
        "residual_mae_k",
        "residual_rmse_k",
        "from_cache",
    ]
    with (out_path / "collection_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "policy_key": VACANCY_TEACHER_POLICY_KEY,
        "teacher_options_sha256": options_sha,
        "num_scenarios": len(rows),
        "steps": steps,
        "seed": seed,
        "mean_score": float(np.mean([r["score"] for r in rows])) if rows else 0.0,
        "mean_comfort_regret": float(np.mean([r["comfort_regret"] for r in rows])) if rows else 0.0,
        "mean_energy_cost": float(np.mean([r["energy_cost"] for r in rows])) if rows else 0.0,
        "mean_carbon_emission": float(np.mean([r["carbon_emission"] for r in rows])) if rows else 0.0,
        "mean_residual_mae_k": float(np.mean([r["residual_mae_k"] for r in rows])) if rows else 0.0,
        "mean_residual_rmse_k": float(np.mean([r["residual_rmse_k"] for r in rows])) if rows else 0.0,
        "episodes": rows,
    }
    (out_path / "collection_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def train_v6_onpolicy_ridge_suite(
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    specs: Sequence[Mapping[str, Any]] = DEFAULT_V6_ONPOLICY_TRAIN_SPECS,
    expected_steps: int = 8640,
    train_fraction: float = 0.8,
    purge_steps: int = 288,
    stride: int = 1,
) -> dict[str, Any]:
    """Train on-policy Gen-3.5 `ResidualLoadRidgeModel` candidates on `vacancy_teacher` rollouts."""
    if not specs:
        raise ValueError("No V6 on-policy training specs provided")
    root = Path(dataset_root).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    manifest, episodes = load_collection(
        root, expected_steps=expected_steps, expected_policy=VACANCY_TEACHER_POLICY_KEY
    )
    print(
        f"Loaded {len(episodes)} Gen-3.5 vacancy_teacher episodes from {root} "
        f"(steps={expected_steps}, purge={purge_steps}, stride={stride})",
        flush=True,
    )

    grouped: dict[str, list[dict[str, Any]]] = {}
    seen_names: set[str] = set()
    for raw_spec in specs:
        spec = dict(raw_spec)
        name = str(spec["name"])
        if name in seen_names:
            raise ValueError(f"Duplicate V6 training spec name: {name!r}")
        seen_names.add(name)
        feat_ver = str(spec.get("feature_version", FEATURE_VERSION))
        if feat_ver not in FEATURE_SCHEMAS:
            raise ValueError(f"Unsupported feature_version: {feat_ver!r}")
        grouped.setdefault(feat_ver, []).append(spec)

    results: list[dict[str, Any]] = []
    model_paths: dict[str, Path] = {}

    for feat_ver, group_specs in grouped.items():
        print(
            f"\nBuilding on-policy residual matrices for feature_version={feat_ver} "
            f"({len(group_specs)} candidates)...",
            flush=True,
        )
        x_fit_parts: list[np.ndarray] = []
        y_fit_parts: list[np.ndarray] = []
        r_fit_parts: list[np.ndarray] = []
        x_val_parts: list[np.ndarray] = []
        y_val_parts: list[np.ndarray] = []

        for ep in episodes:
            enc = ZoneFeatureEncoder(ep["metadata"]["building_metadata"], feature_version=feat_ver)
            feats = enc.transform(ep["observations"]).astype(np.float32, copy=False)
            n_zones = len(enc.zones)
            fit_idx, val_idx = temporal_indices(
                len(ep["rewards"]),
                train_fraction=train_fraction,
                purge_steps=purge_steps,
                stride=stride,
            )
            targets_full, valid_mask = _load_episode_residuals(root, ep, enc)
            fit_idx = fit_idx[valid_mask[fit_idx]]
            val_idx = val_idx[valid_mask[val_idx]]
            if len(fit_idx) == 0 or len(val_idx) == 0:
                raise ValueError(
                    f"No valid thermal residual steps in {ep['entry']['building']}/{ep['entry']['weather']}"
                )
            x_fit_parts.append(feats[fit_idx].reshape(-1, feats.shape[-1]))
            y_fit_parts.append(targets_full[fit_idx].reshape(-1, 1))
            r_fit_parts.append(np.repeat(ep["rewards"][fit_idx].astype(np.float64), n_zones))
            x_val_parts.append(feats[val_idx].reshape(-1, feats.shape[-1]))
            y_val_parts.append(targets_full[val_idx].reshape(-1, 1))

        x_fit = np.concatenate(x_fit_parts, axis=0)
        y_fit = np.concatenate(y_fit_parts, axis=0)
        r_fit = np.concatenate(r_fit_parts, axis=0)
        x_val = np.concatenate(x_val_parts, axis=0)
        y_val = np.concatenate(y_val_parts, axis=0)
        del x_fit_parts, y_fit_parts, r_fit_parts, x_val_parts, y_val_parts
        gc.collect()

        solved_cache: dict[tuple[Any, ...], ResidualLoadRidgeModel] = {}

        for spec in group_specs:
            name = str(spec["name"])
            alpha = float(spec.get("alpha", 50000.0))
            regime_mode = str(spec.get("regime_mode", "comfort_hc"))
            regime_threshold = spec.get("regime_threshold")
            max_delta_k = float(spec.get("max_delta_k", 0.75))
            residual_scale = float(spec.get("residual_scale", 1.0))
            min_upd = int(spec.get("min_model_updates", DEFAULT_MIN_MODEL_UPDATES))
            weight_mode = str(spec.get("weight_mode", "none"))
            weight_strength = float(spec.get("weight_strength", 3.0))
            weight_min = float(spec.get("weight_min", 0.05))
            sample_weight = (
                None
                if weight_mode == "none"
                else compute_reward_weights(
                    r_fit, mode=weight_mode, strength=weight_strength, min_weight=weight_min
                )
            )

            cache_key = (
                regime_mode,
                regime_threshold,
                alpha,
                weight_mode,
                weight_strength,
                weight_min,
            )
            base_model = solved_cache.get(cache_key)
            if base_model is None:
                base_model = ResidualLoadRidgeModel.fit(
                    x_fit,
                    y_fit,
                    alpha=alpha,
                    feature_version=feat_ver,
                    sample_weight=sample_weight,
                    regime_mode=regime_mode,
                    regime_threshold=regime_threshold,
                    max_delta_k=max_delta_k,
                    residual_scale=residual_scale,
                    min_model_updates=min_upd,
                )
                solved_cache[cache_key] = base_model
                model = base_model
            else:
                model = base_model.clone_with_inference_params(
                    max_delta_k=max_delta_k,
                    residual_scale=residual_scale,
                    min_model_updates=min_upd,
                )

            run_dir = out_path / name
            run_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = run_dir / "thermal_residual_ridge.npz"
            model.save(artifact_path)

            val_pred_raw = model.predict_raw(x_val)
            val_pred_clipped = model.predict(x_val)
            val_raw_metrics = _regression_metrics(y_val[:, 0], val_pred_raw)
            val_clip_metrics = _regression_metrics(y_val[:, 0], val_pred_clipped)
            model_sha = sha256_file(artifact_path)
            row = {
                "name": name,
                "kind": RESIDUAL_MODEL_KIND,
                "teacher_policy_key": VACANCY_TEACHER_POLICY_KEY,
                "feature_version": feat_ver,
                "regime_mode": regime_mode,
                "regime_threshold": model.regime_threshold,
                "regime_counts": list(model.regime_counts),
                "alpha": alpha,
                "max_delta_k": max_delta_k,
                "residual_scale": residual_scale,
                "min_model_updates": min_upd,
                "weight_mode": weight_mode,
                "fit_rows": int(len(x_fit)),
                "val_rows": int(len(x_val)),
                "val_mae": val_clip_metrics["mae"],
                "val_rmse": val_clip_metrics["rmse"],
                "val_r2": val_clip_metrics["r2"],
                "val_raw_mae": val_raw_metrics["mae"],
                "val_zero_baseline_mae": val_clip_metrics["zero_baseline_mae"],
                "val_mae_reduction_pct": val_clip_metrics["mae_reduction_pct"],
                "model_path": str(artifact_path),
                "model_sha256": model_sha,
            }
            print(
                f"[V6-TRN] {name:26s} ({feat_ver:14s} | {regime_mode:10s} | "
                f"a={alpha:g} s={residual_scale:.2f} d={max_delta_k:.2f}) | "
                f"Val MAE={row['val_mae']:.4f}K vs zero={row['val_zero_baseline_mae']:.4f}K "
                f"({row['val_mae_reduction_pct']:+.2f}%) R2={row['val_r2']:.4f} | sha={model_sha[:10]}",
                flush=True,
            )
            (run_dir / "metrics.json").write_text(
                json.dumps(row, indent=2) + "\n", encoding="utf-8"
            )
            results.append(row)
            model_paths[name] = artifact_path

        del x_fit, y_fit, r_fit, x_val, y_val, solved_cache
        gc.collect()

    summary_payload = {
        "dataset_root": str(root),
        "dataset_manifest": manifest,
        "train_fraction": train_fraction,
        "purge_steps": purge_steps,
        "stride": stride,
        "models": results,
    }
    (out_path / "training_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "summary": summary_payload,
        "models": results,
        "model_paths": model_paths,
    }


_FORK_V6_EVAL_CTX: dict[str, Any] = {}


def _run_single_v6_episode(
    *,
    comp_path: Path,
    out_path: Path,
    label: str,
    building: str,
    weather: str,
    steps: int,
    seed: int,
    policy_cls: type,
    meta: Mapping[str, Any],
    receipt_path: Path,
    evaluator: Callable[..., Mapping[str, Any]],
) -> dict[str, Any]:
    scenario_dir = comp_path / "smart_buildings/training_scenarios" / building / weather
    if not (scenario_dir / "config.gin").is_file():
        raise FileNotFoundError(f"Missing scenario config.gin at {scenario_dir}")

    random.seed(seed)
    np.random.seed(seed)
    ep_dir = out_path / "episodes" / label / building / weather
    summary = evaluator(ep_dir, scenario_dir, label, policy_cls, steps)
    if int(summary["total_steps"]) != steps:
        raise ValueError(
            f"Incomplete episode {building}/{weather}: {summary['total_steps']} != {steps}"
        )
    inst = getattr(policy_cls, "last_instance", None)
    metrics = _extract_metrics(summary, steps)
    row = {
        "policy": label,
        "feature_version": meta["feature_version"],
        "regime_mode": meta["regime_mode"],
        "residual_scale": meta["residual_scale"],
        "max_delta_k": meta["max_delta_k"],
        "vacancy_grace_steps": meta["vacancy_grace_steps"],
        "comfort_margin": meta["comfort_margin"],
        "building": building,
        "weather": weather,
        "steps": steps,
        "seed": seed,
        **metrics,
        "prediction_steps": int(inst.prediction_steps) if inst else 0,
        "fallback_steps": int(inst.fallback_steps) if inst else 0,
        "model_sha256": meta["model_sha256"],
        "options_sha256": meta["options_sha256"],
        "from_receipt": False,
    }
    tmp = receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    tmp.replace(receipt_path)
    print(
        f"[V6-EVL] {label:26s} | {building}/{weather:12s} | "
        f"score={row['score']:.6f} (C={row['comfort_regret']:.4f} "
        f"E={row['energy_cost']:.4f} Cb={row['carbon_emission']:.4f} fb={row['fallback_steps']})",
        flush=True,
    )
    return row


def _fork_v6_eval_worker(task: tuple[str, str, str, str]) -> tuple[str, str, str, dict[str, Any]]:
    label, building, weather, receipt_path_str = task
    ctx = _FORK_V6_EVAL_CTX
    row = _run_single_v6_episode(
        comp_path=ctx["comp_path"],
        out_path=ctx["out_path"],
        label=label,
        building=building,
        weather=weather,
        steps=ctx["steps"],
        seed=ctx["seed"],
        policy_cls=ctx["policy_classes"][label],
        meta=ctx["policy_meta"][label],
        receipt_path=Path(receipt_path_str),
        evaluator=ctx["evaluator"],
    )
    return label, building, weather, row


def run_v6_vacancy_evaluation(
    *,
    comp_dir: str | Path,
    model_path: str | Path | None = None,
    output_dir: str | Path,
    specs: Sequence[Mapping[str, Any]] = DEFAULT_V6_EVAL_SPECS,
    scenarios: Sequence[Sequence[str]] = HOLDOUT_10_SCENARIOS,
    steps: int = 8640,
    seed: int = 42,
    resume: bool = True,
    num_workers: int = 1,
    expected_model_sha256: str | None = None,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    evaluator: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate Gen-3.5 `VacancyAwareThermalPolicy` + Residual-Load Ridge specs on 10 holdouts.

    Each entry in `specs` may provide its own `model_path` (for comparing multiple on-policy
    models side-by-side) or fall back to the shared `model_path` argument (for Zero-Shot sweeps).
    """
    if not specs:
        raise ValueError("No specs provided for Gen-3.5 / V6 vacancy evaluation")
    if int(num_workers) < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers!r}")

    comp_path = Path(comp_dir).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[str, str]] = []
    for entry in scenarios:
        b, w = str(entry[0]), str(entry[1])
        if b not in {"building_train_7", "building_train_8"}:
            raise ValueError(f"Holdout evaluation forbids building {b!r}")
        pairs.append((b, w))

    cfg = resolve_vacancy_config(teacher_config)

    shared_model_path: Path | None = None
    shared_model_sha: str | None = None
    if model_path is not None:
        shared_model_path = Path(model_path).resolve()
        shared_model_sha = sha256_file(shared_model_path)
        if expected_model_sha256 and shared_model_sha != expected_model_sha256:
            raise ValueError(
                f"Model SHA-256 mismatch for {shared_model_path}: "
                f"expected {expected_model_sha256}, got {shared_model_sha}"
            )

    use_default_eval = evaluator is None
    if evaluator is None:
        from smart_buildings.evaluate import evaluate_policy_for_config

        evaluator = evaluate_policy_for_config

    policy_classes: dict[str, type] = {}
    policy_meta: dict[str, dict[str, Any]] = {}
    ordered_labels: list[str] = []
    results_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    pending_tasks: list[tuple[str, str, str, str]] = []

    cwd = Path.cwd()
    try:
        os.chdir(comp_path)
        for raw_spec in specs:
            spec = dict(raw_spec)
            label = str(spec["name"])
            if label in policy_classes:
                raise ValueError(f"Duplicate V6 evaluation spec name: {label!r}")
            ordered_labels.append(label)

            use_model = bool(spec.get("use_model", True))
            econ_overrides = dict(spec.get("economic_overrides") or {})
            eff_econ = resolve_economic_options(econ_overrides)
            opts_sha = canonical_options_sha256(cfg, eff_econ)

            if not use_model:
                m_sha = "vacancy_teacher_only"
                policy_cls = build_vacancy_teacher_policy_class(
                    teacher_config=cfg,
                    economic_overrides=econ_overrides,
                    policy_name=label,
                )
                meta = {
                    "use_model": False,
                    "is_default_teacher": not bool(econ_overrides),
                    "model_path": None,
                    "model_sha256": m_sha,
                    "options_sha256": opts_sha,
                    "feature_version": VACANCY_TEACHER_POLICY_KEY,
                    "regime_mode": "none",
                    "residual_scale": 0.0,
                    "max_delta_k": None,
                    "vacancy_grace_steps": int(eff_econ["vacancy_grace_steps"]),
                    "comfort_margin": float(eff_econ["comfort_margin"]),
                }
            else:
                spec_mp = spec.get("model_path", shared_model_path)
                if spec_mp is None:
                    raise ValueError(f"Spec {label!r} has use_model=True but no model_path")
                resolved_mp = Path(spec_mp).resolve()
                m_sha = sha256_file(resolved_mp)
                info = ResidualLoadRidgeModel.load(resolved_mp)
                scale_ov = spec.get("residual_scale")
                max_d_ov = spec.get("max_delta_k")
                eff_scale = float(info.residual_scale) if scale_ov is None else float(scale_ov)
                eff_max_d = float(info.max_delta_k) if max_d_ov is None else float(max_d_ov)
                policy_cls = build_residual_vacancy_policy_class(
                    model_path=resolved_mp,
                    teacher_config=cfg,
                    economic_overrides=econ_overrides,
                    residual_scale_override=eff_scale,
                    max_delta_k_override=eff_max_d,
                    policy_name=label,
                )
                meta = {
                    "use_model": True,
                    "is_default_teacher": False,
                    "model_path": str(resolved_mp),
                    "model_sha256": m_sha,
                    "options_sha256": opts_sha,
                    "feature_version": info.feature_version,
                    "regime_mode": info.regime_mode,
                    "residual_scale": eff_scale,
                    "max_delta_k": eff_max_d,
                    "vacancy_grace_steps": int(eff_econ["vacancy_grace_steps"]),
                    "comfort_margin": float(eff_econ["comfort_margin"]),
                }

            policy_classes[label] = policy_cls
            policy_meta[label] = meta

            receipt_key = f"{label}_{m_sha[:10]}_{opts_sha[:8]}_s{meta['residual_scale']:g}"
            receipt_dir = out_path / "receipts" / receipt_key
            receipt_dir.mkdir(parents=True, exist_ok=True)
            for building, weather in pairs:
                receipt_path = receipt_dir / f"{building}__{weather}__s{steps}__seed{seed}.json"
                if resume and receipt_path.is_file():
                    cached = json.loads(receipt_path.read_text(encoding="utf-8"))
                    if (
                        cached.get("model_sha256") == m_sha
                        and cached.get("options_sha256") == opts_sha
                        and cached.get("residual_scale") == meta["residual_scale"]
                        and cached.get("max_delta_k") == meta["max_delta_k"]
                        and cached.get("steps") == steps
                        and cached.get("seed") == seed
                    ):
                        row = dict(cached)
                        row["policy"] = label
                        row["from_receipt"] = True
                        results_by_key[(label, building, weather)] = row
                        print(
                            f"[CACHE ] {label:26s} | {building}/{weather:12s} | score={row['score']:.6f}",
                            flush=True,
                        )
                        continue
                pending_tasks.append((label, building, weather, str(receipt_path)))

        can_fork = (
            int(num_workers) > 1
            and len(pending_tasks) > 1
            and use_default_eval
            and "fork" in multiprocessing.get_all_start_methods()
        )
        if can_fork:
            workers = min(int(num_workers), len(pending_tasks), os.cpu_count() or int(num_workers))
            print(
                f"Evaluating {len(pending_tasks)} uncached V6 episodes across {workers} CPU workers (fork)...",
                flush=True,
            )
            _FORK_V6_EVAL_CTX.clear()
            _FORK_V6_EVAL_CTX.update(
                {
                    "comp_path": comp_path,
                    "out_path": out_path,
                    "steps": steps,
                    "seed": seed,
                    "policy_classes": policy_classes,
                    "policy_meta": policy_meta,
                    "evaluator": evaluator,
                }
            )
            try:
                mp_ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                    futures = [pool.submit(_fork_v6_eval_worker, t) for t in pending_tasks]
                    for fut in as_completed(futures):
                        lbl, bld, wth, row = fut.result()
                        results_by_key[(lbl, bld, wth)] = row
            finally:
                _FORK_V6_EVAL_CTX.clear()
        else:
            if int(num_workers) > 1 and len(pending_tasks) > 1 and use_default_eval:
                print(
                    "Note: fork start method unavailable on this OS; evaluating sequentially.",
                    flush=True,
                )
            for label, building, weather, receipt_path_str in pending_tasks:
                row = _run_single_v6_episode(
                    comp_path=comp_path,
                    out_path=out_path,
                    label=label,
                    building=building,
                    weather=weather,
                    steps=steps,
                    seed=seed,
                    policy_cls=policy_classes[label],
                    meta=policy_meta[label],
                    receipt_path=Path(receipt_path_str),
                    evaluator=evaluator,
                )
                results_by_key[(label, building, weather)] = row
    finally:
        os.chdir(cwd)

    rows = [
        results_by_key[(label, building, weather)]
        for label in ordered_labels
        for building, weather in pairs
    ]

    # Prefer the unmodified v22 baseline teacher as reference; fall back to any no-model spec.
    teacher_label = next(
        (lbl for lbl in ordered_labels if policy_meta[lbl]["is_default_teacher"]),
        next((lbl for lbl in ordered_labels if not policy_meta[lbl]["use_model"]), None),
    )
    teacher_scores: dict[tuple[str, str], float] = {}
    if teacher_label is not None:
        for building, weather in pairs:
            teacher_scores[(building, weather)] = results_by_key[
                (teacher_label, building, weather)
            ]["score"]
    teacher_mean = float(np.mean(list(teacher_scores.values()))) if teacher_scores else None

    summaries: list[dict[str, Any]] = []
    for label in ordered_labels:
        sub = [r for r in rows if r["policy"] == label]
        mean_score = float(np.mean([r["score"] for r in sub]))
        meta = policy_meta[label]
        wins = (
            sum(
                1
                for r in sub
                if r["score"] < teacher_scores[(r["building"], r["weather"])]
            )
            if teacher_scores
            else None
        )
        delta_pct = (
            ((mean_score - teacher_mean) / teacher_mean) * 100.0
            if teacher_mean is not None and teacher_mean > 0
            else None
        )
        summaries.append(
            {
                "policy": label,
                "feature_version": meta["feature_version"],
                "regime_mode": meta["regime_mode"],
                "residual_scale": meta["residual_scale"],
                "max_delta_k": meta["max_delta_k"],
                "vacancy_grace_steps": meta["vacancy_grace_steps"],
                "comfort_margin": meta["comfort_margin"],
                "num_scenarios": len(sub),
                "mean_score": mean_score,
                "delta_vs_teacher_pct": delta_pct,
                "wins_vs_teacher": wins,
                "mean_comfort_regret": float(np.mean([r["comfort_regret"] for r in sub])),
                "mean_energy_cost": float(np.mean([r["energy_cost"] for r in sub])),
                "mean_carbon_emission": float(np.mean([r["carbon_emission"] for r in sub])),
                "total_fallback_steps": int(sum(r["fallback_steps"] for r in sub)),
                "model_sha256": meta["model_sha256"],
            }
        )
    summaries.sort(key=lambda item: item["mean_score"])

    res_cols = [
        "policy",
        "feature_version",
        "regime_mode",
        "residual_scale",
        "max_delta_k",
        "vacancy_grace_steps",
        "comfort_margin",
        "building",
        "weather",
        "steps",
        "seed",
        "score",
        "mean_reward",
        "total_reward",
        "comfort_regret",
        "energy_cost",
        "carbon_emission",
        "prediction_steps",
        "fallback_steps",
        "model_sha256",
        "options_sha256",
        "from_receipt",
    ]
    with (out_path / "evaluation_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=res_cols)
        writer.writeheader()
        writer.writerows(rows)

    sum_cols = [
        "policy",
        "feature_version",
        "regime_mode",
        "residual_scale",
        "max_delta_k",
        "vacancy_grace_steps",
        "comfort_margin",
        "num_scenarios",
        "mean_score",
        "delta_vs_teacher_pct",
        "wins_vs_teacher",
        "mean_comfort_regret",
        "mean_energy_cost",
        "mean_carbon_emission",
        "total_fallback_steps",
        "model_sha256",
    ]
    with (out_path / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sum_cols)
        writer.writeheader()
        writer.writerows(summaries)

    report = {
        "model_path": str(shared_model_path) if shared_model_path else None,
        "model_sha256": shared_model_sha,
        "teacher_reference": teacher_label,
        "steps": steps,
        "seed": seed,
        "scenarios": [list(p) for p in pairs],
        "policies": policy_meta,
        "summaries": summaries,
        "results": rows,
    }
    (out_path / "evaluation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
