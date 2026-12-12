"""Thermal Boosting V6 (Gen-3.5): On-Policy Multi-Forest Residual GBDT on `VacancyAwareThermalPolicy`.

Architecture:
- Inherits the frozen Gen-3.5 `VacancyAwareThermalPolicy` (`0.01028` Public LB / `0.007601` CV10):
  `EconomicThermalPolicy -> NightBandThermalPolicy (15K setback, 350K demand_water) ->
   RampedThermalPolicy (3h recovery) -> StoredCoolingPolicy (2.5K night cooling) ->
   VacancyAwareThermalPolicy (sustained vacancy shutdown)`.
- Uses 33 strictly causal physical features (`zone-v6-vacancy`):
  - All 30 features of `zone-v4-thermal` with metadata-exact occupant decoding
    (`count = obs[idx] * sample_std + sample_mean`) matching `VacancyAwareThermalPolicy`.
  - +3 Gen-3.5 physical features: `boiler_water_temp_c` (`310K` vs `350K` demand water),
    `is_empty_building` (binary vacancy state), and `supply_minus_oat_k` (economizer/coil lift).
- Collects 20 on-policy training scenarios (`buildings 1, 2, 4, 5`, 0% holdout leakage) via
  bit-for-bit `InstrumentedVacancyTeacherV6` recording exact 2-step free-response residuals:
      `r_free(t) = (1 + b * g) * (T_actual(t + 2) - pred_t2(t))`
- Trains diverse 1-output GBDTs (`HistGBM L2`, `LightGBM L2`, `LightGBM Huber`) and compiles
  them into flat pure-NumPy forests (`CompiledResidualForestV4`, `allow_pickle=False`, ZERO
  `sklearn`/`lightgbm`/`torch`/`scipy` imports at inference).
- Injects bounded residual correction inside `_update(temperature)` before `_allocate()`,
  preserving bit-for-bit action parity with `VacancyAwareThermalPolicy` at `residual_scale == 0.0`.
- Optional mathematically superset 2D `Setpoint x Pressure Cap` allocator (`13 setpoints` superset
  of `v22`'s 6 setpoints x `(250, 500, 950, 2000) Pa` caps + chiller `COP = 3.5`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

try:
    from smart_buildings.learning.thermal_boosting_v4 import (
        DEFAULT_MAX_DELTA_K,
        DEFAULT_MIN_MODEL_UPDATES,
        FEATURE_NAMES_V4_THERMAL,
        V4_FEATURE_SETS,
        CompiledResidualForestV4,
        sha256_file,
    )
    from smart_buildings.learning.vacancy_teacher import (
        VACANCY_ECONOMIC_OPTIONS,
        VACANCY_TEACHER_CONFIG,
        AdaptivePlantConfig,
        VacancyAwareThermalPolicy,
    )
except ModuleNotFoundError:  # pragma: no cover - standalone Kaggle snapshot fallback
    from thermal_boosting_v4 import (  # type: ignore[no-redef]
        DEFAULT_MAX_DELTA_K,
        DEFAULT_MIN_MODEL_UPDATES,
        FEATURE_NAMES_V4_THERMAL,
        V4_FEATURE_SETS,
        CompiledResidualForestV4,
        sha256_file,
    )
    from vacancy_teacher import (  # type: ignore[no-redef]
        VACANCY_ECONOMIC_OPTIONS,
        VACANCY_TEACHER_CONFIG,
        AdaptivePlantConfig,
        VacancyAwareThermalPolicy,
    )

VACANCY_TEACHER_POLICY_KEY = "vacancy_teacher"
RESIDUAL_CLIP_TARGET_K = 4.0

FEATURE_VERSION_V6 = "zone-v6-vacancy"

FEATURE_NAMES_V6_VACANCY: tuple[str, ...] = FEATURE_NAMES_V4_THERMAL + (
    "boiler_water_temp_c",
    "is_empty_building",
    "supply_minus_oat_k",
)

# Register V6 feature schema with CompiledResidualForestV4 so save/load/validation work seamlessly.
V4_FEATURE_SETS[FEATURE_VERSION_V6] = FEATURE_NAMES_V6_VACANCY

# Strict superset of v22's (285, 288, 291, 294, 297, 305) K grid.
V6_FINE_SETPOINTS_K: tuple[float, ...] = (
    285.0,
    286.5,
    288.0,
    289.5,
    291.0,
    292.5,
    294.0,
    295.5,
    297.0,
    299.0,
    301.0,
    303.0,
    305.0,
)
V6_DEFAULT_PRESSURE_CAPS_PA: tuple[float, ...] = (250.0, 500.0, 950.0, 2000.0)


def resolve_vacancy_config(
    config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
) -> AdaptivePlantConfig:
    if config is None:
        return AdaptivePlantConfig(**VACANCY_TEACHER_CONFIG)
    if isinstance(config, AdaptivePlantConfig):
        return config
    if isinstance(config, (str, Path)):
        return AdaptivePlantConfig.from_json(config)
    return AdaptivePlantConfig(**{k: float(v) for k, v in dict(config).items()})


def resolve_economic_options(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    opts = dict(VACANCY_ECONOMIC_OPTIONS)
    if overrides:
        unknown = sorted(set(overrides) - set(opts))
        if unknown:
            raise ValueError(f"Unknown VacancyAwareThermalPolicy economic options: {unknown}")
        opts.update(dict(overrides))
    return opts


def canonical_v6_options_sha256(
    config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    economic_overrides: Mapping[str, Any] | None = None,
) -> str:
    payload = {
        "config": resolve_vacancy_config(config).to_dict(),
        "economic_options": resolve_economic_options(economic_overrides),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


VACANCY_OPTIONS_SHA256 = canonical_v6_options_sha256()


class ThermalZoneFeatureEncoderV6:
    """Strictly causal 33-feature zone encoder (`zone-v6-vacancy`) for Gen-3.5 Vacancy Boosting."""

    def __init__(
        self,
        metadata: Mapping[str, Any],
        feature_version: str = FEATURE_VERSION_V6,
    ) -> None:
        if feature_version != FEATURE_VERSION_V6:
            raise ValueError(
                f"ThermalZoneFeatureEncoderV6 supports only {FEATURE_VERSION_V6!r}, got {feature_version!r}"
            )
        self.feature_version = feature_version
        self.feature_names = FEATURE_NAMES_V6_VACANCY
        field_names = list(metadata["observation_field_names"])
        lookup = {name: i for i, name in enumerate(field_names)}
        self.width = len(field_names)
        self.zones = tuple(sorted(metadata["zone_action_indices"]))
        if not self.zones:
            raise ValueError("Building metadata contains no zones")

        ahu_of_zone: dict[str, str] = {}
        for ahu_id, rooms in metadata["ahu_zone_assignments"].items():
            for room in rooms:
                ahu_of_zone[room.replace("room_", "VAV_")] = ahu_id
        missing = [z for z in self.zones if z not in ahu_of_zone]
        if missing:
            raise ValueError(f"Zones missing AHU assignment: {missing}")

        self.ahu_ids = tuple(ahu_of_zone[z] for z in self.zones)
        self.ahu_groups: list[np.ndarray] = []
        for ahu_id in sorted(set(self.ahu_ids)):
            self.ahu_groups.append(
                np.array([i for i, a in enumerate(self.ahu_ids) if a == ahu_id], dtype=int)
            )

        try:
            self.zone_columns = np.array(
                [
                    [
                        lookup[f"{z}_{suffix}"]
                        for suffix in (
                            "zone_air_temperature_sensor",
                            "zone_air_heating_temperature_setpoint_sensor",
                            "zone_air_cooling_temperature_setpoint_sensor",
                            "supply_air_damper_percentage_command",
                            "reheat_valve_percentage_command",
                            "supply_air_flowrate_setpoint",
                        )
                    ]
                    for z in self.zones
                ],
                dtype=int,
            )
            self.ahu_columns = np.array(
                [
                    [
                        lookup[f"ahs_{ahu_of_zone[z]}_{suffix}"]
                        for suffix in (
                            "outside_air_temperature_sensor",
                            "supply_air_temperature_sensor",
                            "supervisor_run_command",
                        )
                    ]
                    for z in self.zones
                ],
                dtype=int,
            )
            self.global_columns = [
                lookup[f]
                for f in (
                    "comfort_mode_now",
                    "comfort_mode_soon",
                    "num_occupants",
                    "hod_sin_000",
                    "hod_cos_000",
                    "dow_sin_000",
                    "dow_cos_000",
                )
            ]
            self.num_occupants_col = lookup["num_occupants"]
        except KeyError as exc:
            raise ValueError(f"Missing sensor field in observation schema: {exc}") from exc

        self.tw_col = lookup.get("hws_supply_water_temperature_sensor")
        self.normalizers = metadata["observation_normalization_metadata"]
        occ_norm = self.normalizers.get("num_occupants", {})
        self._occ_mean = float(occ_norm.get("sample_mean", 0.0))
        self._occ_std = float(occ_norm.get("sample_std", 1.0))

        self._temp_history: deque[np.ndarray] = deque(maxlen=7)
        self._outside_history: deque[np.ndarray] = deque(maxlen=7)
        self._occ_history: deque[float] = deque(maxlen=7)

    def reset(self) -> None:
        self._temp_history.clear()
        self._outside_history.clear()
        self._occ_history.clear()

    def _native(self, values: np.ndarray, field: str) -> np.ndarray:
        norm = self.normalizers.get(field)
        return values if norm is None else values * norm["sample_std"] + norm["sample_mean"]

    def _physical_kelvin(self, values: np.ndarray, field: str) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        return arr if float(np.median(arr)) > 150.0 else self._native(arr, field)

    def _extract_instantaneous(
        self, obs: np.ndarray
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        if obs.ndim != 2 or obs.shape[1] != self.width or not np.isfinite(obs).all():
            raise ValueError("Invalid observation array shape or nonfinite entries")
        z = obs[:, self.zone_columns]
        a = obs[:, self.ahu_columns]
        temp = self._physical_kelvin(z[:, :, 0], "zone_air_temperature_sensor")
        low = self._physical_kelvin(z[:, :, 1], "zone_air_heating_temperature_setpoint_sensor")
        high = self._physical_kelvin(z[:, :, 2], "zone_air_cooling_temperature_setpoint_sensor")
        if np.any(high <= low):
            raise ValueError("Invalid zone temperature setpoint band (high <= low)")
        outside = self._physical_kelvin(a[:, :, 0], "outside_air_temperature_sensor")
        supply = self._physical_kelvin(a[:, :, 1], "supply_air_temperature_sensor")
        below = np.maximum(low - temp, 0.0)
        above = np.maximum(temp - high, 0.0)

        occ_raw = obs[:, self.num_occupants_col]
        occ_count = np.maximum(0.0, occ_raw * self._occ_std + self._occ_mean)
        est_occ_norm = np.clip(occ_count / 20.0, 0.0, 4.0)
        is_empty = (occ_count < 1e-8).astype(np.float64)

        if self.tw_col is not None:
            tw_k = self._physical_kelvin(obs[:, self.tw_col], "hws_supply_water_temperature_sensor")
            boiler_c = np.clip(tw_k - 273.15, 0.0, 110.0)
        else:
            boiler_c = np.full(len(obs), 310.0 - 273.15, dtype=np.float64)

        global_values = np.broadcast_to(
            obs[:, None, self.global_columns],
            (len(obs), len(self.zones), len(self.global_columns)),
        )
        base = np.concatenate(
            (
                np.stack(
                    (
                        temp - 273.15,
                        low - 273.15,
                        high - 273.15,
                        below,
                        above,
                        z[:, :, 3],
                        z[:, :, 4],
                        z[:, :, 5],
                        outside - 273.15,
                        supply - 273.15,
                        a[:, :, 2],
                    ),
                    axis=-1,
                ),
                global_values,
            ),
            axis=-1,
        )
        return base, temp, outside, supply, below, above, est_occ_norm, boiler_c, is_empty

    def transform_episode(self, observations: np.ndarray) -> np.ndarray:
        """Encode full episode `(T, obs_dim)` -> `(T, n_zones, 33)` strictly causally."""
        obs = np.asarray(observations, dtype=np.float64)
        base, temp, outside, supply, below, above, est_occ, boiler_c, is_empty = (
            self._extract_instantaneous(obs)
        )
        t_len, n_zones = temp.shape

        signed_err = below - above
        ahu_max_below = np.empty((t_len, n_zones), dtype=np.float64)
        ahu_max_above = np.empty((t_len, n_zones), dtype=np.float64)
        ahu_mean_err = np.empty((t_len, n_zones), dtype=np.float64)
        for grp in self.ahu_groups:
            ahu_max_below[:, grp] = below[:, grp].max(axis=1, keepdims=True)
            ahu_max_above[:, grp] = above[:, grp].max(axis=1, keepdims=True)
            ahu_mean_err[:, grp] = signed_err[:, grp].mean(axis=1, keepdims=True)

        delta_temp_1 = np.zeros((t_len, n_zones), dtype=np.float64)
        delta_occ_1 = np.zeros(t_len, dtype=np.float64)
        if t_len > 1:
            delta_temp_1[1:] = np.clip(temp[1:] - temp[:-1], -5.0, 5.0)
            delta_occ_1[1:] = est_occ[1:] - est_occ[:-1]

        delta_temp_6 = np.zeros((t_len, n_zones), dtype=np.float64)
        delta_out_6 = np.zeros((t_len, n_zones), dtype=np.float64)
        delta_occ_6 = np.zeros(t_len, dtype=np.float64)
        for step in range(1, t_len):
            prev = max(0, step - 6)
            delta_temp_6[step] = np.clip(temp[step] - temp[prev], -10.0, 10.0)
            delta_out_6[step] = np.clip(outside[step] - outside[prev], -15.0, 15.0)
            delta_occ_6[step] = est_occ[step] - est_occ[prev]

        est_occ_2d = np.broadcast_to(est_occ[:, None], (t_len, n_zones))
        delta_occ_1_2d = np.broadcast_to(delta_occ_1[:, None], (t_len, n_zones))
        delta_occ_6_2d = np.broadcast_to(delta_occ_6[:, None], (t_len, n_zones))
        boiler_c_2d = np.broadcast_to(boiler_c[:, None], (t_len, n_zones))
        is_empty_2d = np.broadcast_to(is_empty[:, None], (t_len, n_zones))
        supply_minus_oat = np.clip(supply - outside, -40.0, 40.0)

        extra = np.stack(
            (
                signed_err,
                np.clip(temp - supply, -30.0, 30.0),
                np.clip(outside - temp, -60.0, 40.0),
                ahu_max_below,
                ahu_max_above,
                ahu_mean_err,
                delta_temp_1,
                delta_temp_6,
                delta_out_6,
                est_occ_2d,
                delta_occ_1_2d,
                delta_occ_6_2d,
                boiler_c_2d,
                is_empty_2d,
                supply_minus_oat,
            ),
            axis=-1,
        )
        return np.concatenate((base, extra), axis=-1)

    def transform_step(self, obs_1d: np.ndarray) -> np.ndarray:
        """Stateful single-step encoder `(obs_dim,)` -> `(n_zones, 33)` matching `transform_episode`."""
        obs = np.asarray(obs_1d, dtype=np.float64)[None, :]
        base, temp, outside, supply, below, above, est_occ, boiler_c, is_empty = (
            self._extract_instantaneous(obs)
        )
        temp_row = temp[0]
        outside_row = outside[0]
        occ_val = float(est_occ[0])
        self._temp_history.append(temp_row.copy())
        self._outside_history.append(outside_row.copy())
        self._occ_history.append(occ_val)

        if len(self._temp_history) >= 2:
            delta_temp_1 = np.clip(temp_row - self._temp_history[-2], -5.0, 5.0)
            delta_occ_1 = occ_val - self._occ_history[-2]
        else:
            delta_temp_1 = np.zeros_like(temp_row)
            delta_occ_1 = 0.0

        delta_temp_6 = np.clip(temp_row - self._temp_history[0], -10.0, 10.0)
        delta_out_6 = np.clip(outside_row - self._outside_history[0], -15.0, 15.0)
        delta_occ_6 = occ_val - self._occ_history[0]

        signed_err = below[0] - above[0]
        ahu_max_below = np.empty_like(temp_row)
        ahu_max_above = np.empty_like(temp_row)
        ahu_mean_err = np.empty_like(temp_row)
        for grp in self.ahu_groups:
            ahu_max_below[grp] = below[0, grp].max()
            ahu_max_above[grp] = above[0, grp].max()
            ahu_mean_err[grp] = signed_err[grp].mean()

        n_zones = len(temp_row)
        extra = np.stack(
            (
                signed_err,
                np.clip(temp_row - supply[0], -30.0, 30.0),
                np.clip(outside_row - temp_row, -60.0, 40.0),
                ahu_max_below,
                ahu_max_above,
                ahu_mean_err,
                delta_temp_1,
                delta_temp_6,
                delta_out_6,
                np.full(n_zones, occ_val, dtype=np.float64),
                np.full(n_zones, delta_occ_1, dtype=np.float64),
                np.full(n_zones, delta_occ_6, dtype=np.float64),
                np.full(n_zones, float(boiler_c[0]), dtype=np.float64),
                np.full(n_zones, float(is_empty[0]), dtype=np.float64),
                np.clip(supply[0] - outside_row, -40.0, 40.0),
            ),
            axis=-1,
        )
        return np.concatenate((base[0], extra), axis=-1)


@dataclass(frozen=True)
class ThermalBoostingV6Config:
    """Inference & allocator options for Thermal Boosting V6 on `VacancyAwareThermalPolicy`."""

    residual_scale: float = 1.0
    max_delta_k: float = 0.75
    min_model_updates: int = DEFAULT_MIN_MODEL_UPDATES
    secondary_weight: float = 0.5
    vacancy_grace_steps: int = 12
    comfort_margin: float = 0.10
    use_upgraded_allocator: bool = False
    fine_setpoints: bool = True
    cooling_cop: float = 3.5
    pressure_caps_pa: tuple[float, ...] = V6_DEFAULT_PRESSURE_CAPS_PA

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pressure_caps_pa"] = list(self.pressure_caps_pa)
        return d


def build_thermal_boosting_v6_policy_class(
    *,
    model_path: str | Path | None = None,
    expected_model_sha256: str | None = None,
    secondary_model_path: str | Path | None = None,
    expected_secondary_sha256: str | None = None,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    economic_overrides: Mapping[str, Any] | None = None,
    v6_config: ThermalBoostingV6Config | Mapping[str, Any] | None = None,
    policy_name: str = "thermal_boosting_v6",
) -> type:
    """Create Gen-3.5 `VacancyAwareThermalPolicy` augmented with Pure-NumPy V6 Residual Boosting."""
    cfg = resolve_vacancy_config(teacher_config)
    if v6_config is None:
        v6_cfg = ThermalBoostingV6Config()
    elif isinstance(v6_config, ThermalBoostingV6Config):
        v6_cfg = v6_config
    else:
        raw = dict(v6_config)
        if "pressure_caps_pa" in raw and raw["pressure_caps_pa"] is not None:
            raw["pressure_caps_pa"] = tuple(float(p) for p in raw["pressure_caps_pa"])
        v6_cfg = ThermalBoostingV6Config(**raw)

    eff_econ_overrides = {
        "vacancy_grace_steps": int(v6_cfg.vacancy_grace_steps),
        "comfort_margin": float(v6_cfg.comfort_margin),
    }
    if economic_overrides:
        eff_econ_overrides.update(dict(economic_overrides))
    opts = resolve_economic_options(eff_econ_overrides)

    primary_model: CompiledResidualForestV4 | None = None
    secondary_model: CompiledResidualForestV4 | None = None
    primary_sha: str | None = None
    secondary_sha: str | None = None

    if model_path is not None:
        p_path = Path(model_path).resolve()
        primary_sha = sha256_file(p_path)
        if expected_model_sha256 and primary_sha != expected_model_sha256:
            raise ValueError(
                f"Primary model SHA-256 mismatch for {p_path}: "
                f"expected {expected_model_sha256}, got {primary_sha}"
            )
        primary_model = CompiledResidualForestV4.load(p_path)
        if primary_model.feature_version != FEATURE_VERSION_V6:
            raise ValueError(
                f"Expected V6 model feature_version {FEATURE_VERSION_V6!r}, got {primary_model.feature_version!r}"
            )

    if secondary_model_path is not None:
        s_path = Path(secondary_model_path).resolve()
        secondary_sha = sha256_file(s_path)
        if expected_secondary_sha256 and secondary_sha != expected_secondary_sha256:
            raise ValueError(
                f"Secondary model SHA-256 mismatch for {s_path}: "
                f"expected {expected_secondary_sha256}, got {secondary_sha}"
            )
        secondary_model = CompiledResidualForestV4.load(s_path)
        if secondary_model.feature_version != FEATURE_VERSION_V6:
            raise ValueError(
                f"Expected V6 secondary model feature_version {FEATURE_VERSION_V6!r}, "
                f"got {secondary_model.feature_version!r}"
            )

    if not np.isfinite(v6_cfg.residual_scale) or v6_cfg.residual_scale < 0.0:
        raise ValueError(f"Invalid residual_scale: {v6_cfg.residual_scale!r}")
    if not np.isfinite(v6_cfg.max_delta_k) or v6_cfg.max_delta_k <= 0.0:
        raise ValueError(f"Invalid max_delta_k: {v6_cfg.max_delta_k!r}")
    if not 0.0 <= float(v6_cfg.secondary_weight) <= 1.0:
        raise ValueError(f"Invalid secondary_weight: {v6_cfg.secondary_weight!r}")

    alloc_setpoints = np.array(
        V6_FINE_SETPOINTS_K if v6_cfg.fine_setpoints else (285.0, 288.0, 291.0, 294.0, 297.0, 305.0),
        dtype=np.float64,
    )
    caps_tuple = tuple(float(p) for p in v6_cfg.pressure_caps_pa) if v6_cfg.pressure_caps_pa else (2000.0,)
    grid_sp = np.repeat(alloc_setpoints, len(caps_tuple))
    grid_pcap = np.tile(np.array(caps_tuple, dtype=np.float64), len(alloc_setpoints))

    class ThermalBoostingV6Policy(VacancyAwareThermalPolicy):
        name = policy_name
        last_instance = None

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None) -> None:
            self._current_obs: np.ndarray | None = None
            self.v6_cfg = v6_cfg
            self.primary_model = primary_model
            self.secondary_model = secondary_model
            self.model_sha256 = primary_sha
            self.secondary_sha256 = secondary_sha
            self.economic_options = dict(opts)
            self.residual_scale = float(v6_cfg.residual_scale)
            self.max_delta_k = float(v6_cfg.max_delta_k)
            self.min_model_updates = int(v6_cfg.min_model_updates)
            self.secondary_weight = float(v6_cfg.secondary_weight)

            if primary_model is not None:
                self.encoder: ThermalZoneFeatureEncoderV6 | None = ThermalZoneFeatureEncoderV6(
                    building_meta_data, feature_version=FEATURE_VERSION_V6
                )
            else:
                self.encoder = None

            super().__init__(dict(building_meta_data), action_spec, config=cfg, **opts)

            if self.encoder is not None:
                enc_pos = {vav_id: idx for idx, vav_id in enumerate(self.encoder.zones)}
                self._policy_to_encoder = np.array(
                    [enc_pos.get(z["vav_id"], -1) for z in self.zones], dtype=int
                )
                self._mapped_mask = self._policy_to_encoder >= 0
            else:
                self._policy_to_encoder = np.empty(0, dtype=int)
                self._mapped_mask = np.empty(0, dtype=bool)

            self.action_calls = 0
            self.prediction_steps = 0
            self.tree_active_steps = 0
            self.fallback_steps = 0
            type(self).last_instance = self

        def reset(self) -> None:
            super().reset()
            self._current_obs = None
            if getattr(self, "encoder", None) is not None:
                self.encoder.reset()
            self.action_calls = 0
            self.prediction_steps = 0
            self.tree_active_steps = 0
            self.fallback_steps = 0

        def _update(self, temperature: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            now, free = super()._update(temperature)
            if (
                self.primary_model is not None
                and self.encoder is not None
                and self._current_obs is not None
            ):
                try:
                    features = self.encoder.transform_step(self._current_obs)
                    if self.residual_scale != 0.0 and self.model_updates >= self.min_model_updates:
                        r_raw = self.primary_model.predict_raw(features)
                        if self.secondary_model is not None and self.secondary_weight > 0.0:
                            r_sec = self.secondary_model.predict_raw(features)
                            w = self.secondary_weight
                            r_raw = (1.0 - w) * r_raw + w * r_sec
                        r_enc = np.clip(r_raw, -self.max_delta_k, self.max_delta_k)
                        r_hat = np.zeros(len(self.zones), dtype=np.float64)
                        if np.any(self._mapped_mask):
                            r_hat[self._mapped_mask] = r_enc[
                                self._policy_to_encoder[self._mapped_mask]
                            ]
                        free = np.clip(
                            free + self.residual_scale * r_hat,
                            temperature - 10.0,
                            temperature + 10.0,
                        )
                        self.prediction_steps += 1
                        self.tree_active_steps += 1
                except (ValueError, FloatingPointError):
                    self.fallback_steps += 1
            return now, free

        def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
            if not self.v6_cfg.use_upgraded_allocator:
                return super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)

            if self.heat_charge_k > 0 and oat < float(now.mean()) - 5.0:
                if np.any(free < lower):
                    lower = np.minimum(lower + self.heat_charge_k, upper - 0.1)

            b = self.theta[inds, 1] / 1000.0
            target = np.clip(free, lower, upper)
            request = (target - free) / b
            n_cand = len(grid_sp)
            n_zones = len(inds)
            flow = np.full((n_cand, n_zones), 0.0632455532, dtype=np.float64)
            recirc = np.full(n_cand, 0.7, dtype=np.float64)
            heat_gap = max(0.5, min(tw, 308.15) - float(np.max(lower)))
            heat_flow_base = np.maximum(request, 0.0) / (1206.0 * heat_gap)
            cool_req = np.maximum(-request, 0.0)

            for _ in range(2):
                flow_sum = np.maximum(flow.sum(axis=1), 1e-8)
                ret = (flow @ now) / flow_sum
                mixed = recirc * ret + (1.0 - recirc) * oat
                ts = np.minimum(grid_sp, mixed)
                mask = (oat < ret) & (oat <= grid_sp) & (grid_sp < 0.7 * ret + 0.3 * oat)
                if np.any(mask):
                    recirc[mask] = np.clip(
                        (grid_sp[mask] - oat) / np.maximum(ret[mask] - oat, 1e-8), 0.0, 0.7
                    )
                    mixed[mask] = recirc[mask] * ret[mask] + (1.0 - recirc[mask]) * oat
                    ts[mask] = np.minimum(grid_sp[mask], mixed[mask])

                water_max = 125.4 * np.sqrt(20.0) * np.maximum(tw - ts, 0.0)
                peak_flow = water_max / (1206.0 * np.maximum(min(tw, 308.15) - ts, 0.1))
                heat_flow = np.minimum(heat_flow_base[None, :], peak_flow[:, None])
                cool_gap = np.maximum(upper[None, :] - ts[:, None], 0.1)
                cool_flow = cool_req[None, :] / (1206.0 * cool_gap)
                wanted = np.maximum(heat_flow, cool_flow)
                max_wanted = wanted.max(axis=1) if n_zones > 0 else np.zeros(n_cand)
                raw_pressure = np.clip(2000.0 * (max_wanted / 2.0) ** 2, 200.0, 2000.0)
                pressure = np.minimum(raw_pressure, grid_pcap)
                maximum = 2.0 * np.sqrt(pressure / 2000.0)
                flow = np.clip(wanted, 0.1 * maximum[:, None], maximum[:, None])

            g = 1206.0 * flow
            coil = np.maximum(
                (lower - free)[None, :] / b[None, :] + g * (lower[None, :] - ts[:, None]),
                0.0,
            )
            coil_cap = np.minimum(
                125.4 * np.sqrt(20.0) * np.maximum(tw - ts, 0.0)[:, None],
                g * np.maximum(min(tw, 308.15) - ts, 0.0)[:, None],
            )
            coil = np.minimum(coil, coil_cap)
            pred = (free[None, :] + b[None, :] * (coil + g * ts[:, None])) / (1.0 + b[None, :] * g)
            fan = flow.sum(axis=1) * pressure * (2.0 - recirc) / 0.9
            cooling = np.maximum(mixed - ts, 0.0) * g.sum(axis=1) / float(self.v6_cfg.cooling_cop)
            deviation = np.maximum(lower[None, :] - pred, 0.0) + np.maximum(pred - upper[None, :], 0.0)
            costs = (
                (deviation + np.maximum(deviation - 5.0, 0.0) ** 2 / 5.0).sum(axis=1)
                + (fan + cooling) / 6000.0
                + coil.sum(axis=1) / 10000.0
            )
            off_cost = self._cost(free, lower, upper)
            best_idx = int(np.argmin(costs))
            if float(costs[best_idx]) >= off_cost:
                return None
            valve = coil[best_idx] / max(125.4 * np.sqrt(20.0) * max(tw - ts[best_idx], 0.0), 1e-8)
            return (
                float(grid_sp[best_idx]),
                float(pressure[best_idx]),
                float(recirc[best_idx]),
                flow[best_idx] / maximum[best_idx],
                valve,
                pred[best_idx],
            )

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            self.action_calls += 1
            self._current_obs = np.asarray(obs, dtype=float)
            try:
                return super().get_action(obs)
            finally:
                self._current_obs = None

    return ThermalBoostingV6Policy


# === Collection, Training & Validation Helpers (stripped from submission notebook 30) ===

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import gc
import multiprocessing
import os
import random
import time

try:
    from smart_buildings.learning.thermal_boosting_v4 import (
        HOLDOUT_10_SCENARIOS,
        _compile_lightgbm,
        _compile_sklearn_hgb,
        _extract_metrics,
        compute_residual_regression_metrics,
        evaluate_v4_gates,
        feature_split_counts,
        temporal_split_indices,
    )
except ModuleNotFoundError:  # pragma: no cover - standalone Kaggle snapshot fallback
    from thermal_boosting_v4 import (  # type: ignore[no-redef]
        HOLDOUT_10_SCENARIOS,
        _compile_lightgbm,
        _compile_sklearn_hgb,
        _extract_metrics,
        compute_residual_regression_metrics,
        evaluate_v4_gates,
        feature_split_counts,
        temporal_split_indices,
    )

TRAIN_20_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_1", "atlanta_2"),
    ("building_train_1", "denver_7"),
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "phoenix_5"),
    ("building_train_1", "singapore_8"),
    ("building_train_2", "atlanta_3"),
    ("building_train_2", "denver_8"),
    ("building_train_2", "fairbanks_2"),
    ("building_train_2", "phoenix_6"),
    ("building_train_2", "singapore_1"),
    ("building_train_4", "atlanta_5"),
    ("building_train_4", "denver_2"),
    ("building_train_4", "fairbanks_4"),
    ("building_train_4", "phoenix_8"),
    ("building_train_4", "singapore_3"),
    ("building_train_5", "atlanta_6"),
    ("building_train_5", "denver_3"),
    ("building_train_5", "fairbanks_5"),
    ("building_train_5", "phoenix_1"),
    ("building_train_5", "singapore_4"),
)


class InstrumentedVacancyTeacherV6(VacancyAwareThermalPolicy):
    """Bit-for-bit wrapper around `VacancyAwareThermalPolicy` recording 2-step `r_free` labels."""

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
            fallback_free = self.diagnostic["free"]
            self._step_pred = np.where(np.isnan(self._step_pred), fallback_free, self._step_pred)
        self._trace_temp_k.append(temp_k.copy())
        self._trace_pred_t2_k.append(self._step_pred.copy())
        self._trace_one_plus_bg.append(self._step_one_plus_bg.copy())
        self._trace_model_updates.append(int(self.model_updates))
        self._step_pred = None
        self._step_one_plus_bg = None
        return action

    def build_residual_trace(
        self,
        *,
        min_model_updates: int = DEFAULT_MIN_MODEL_UPDATES,
        clip_target_k: float = RESIDUAL_CLIP_TARGET_K,
    ) -> dict[str, np.ndarray]:
        """Compute exact 2-step free-response residual aligned with sorted encoder zones."""
        t_len = len(self._trace_temp_k)
        n_enc = len(self.encoder_zone_ids)
        if t_len == 0:
            raise ValueError("No steps recorded by InstrumentedVacancyTeacherV6")

        idx = self._encoder_to_policy
        temp_k = np.asarray(self._trace_temp_k, dtype=np.float64)[:, idx]
        pred_t2_k = np.asarray(self._trace_pred_t2_k, dtype=np.float64)[:, idx]
        one_plus_bg = np.asarray(self._trace_one_plus_bg, dtype=np.float64)[:, idx]
        model_updates = np.asarray(self._trace_model_updates, dtype=np.int32)

        r_free_target = np.zeros((t_len, n_enc), dtype=np.float32)
        valid_mask = np.zeros(t_len, dtype=bool)
        if t_len > 2:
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


def _collect_single_v6_scenario(
    *,
    comp_path: Path,
    out_path: Path,
    building: str,
    weather: str,
    steps: int,
    seed: int,
    options_sha: str,
    episode_runner: Callable[
        [Path, int, int],
        tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, float]],
    ]
    | None = None,
) -> dict[str, Any]:
    ep_dir = out_path / "rollouts" / VACANCY_TEACHER_POLICY_KEY / building / weather
    ep_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = ep_dir / "receipt.json"
    obs_path = ep_dir / "observations.npy"
    res_path = ep_dir / "residuals.npz"
    meta_path = ep_dir / "building_metadata.json"

    if receipt_path.is_file() and obs_path.is_file() and res_path.is_file() and meta_path.is_file():
        cached = json.loads(receipt_path.read_text(encoding="utf-8"))
        if int(cached.get("steps", -1)) == steps and cached.get("options_sha256") == options_sha:
            cached["from_receipt"] = True
            print(f"[SKIP ] {building}/{weather} (cached)", flush=True)
            return cached

    scenario_dir = comp_path / "smart_buildings/training_scenarios" / building / weather
    gin_config_path = scenario_dir / "config.gin"
    if not gin_config_path.is_file():
        raise FileNotFoundError(f"Missing scenario config.gin at {scenario_dir}")

    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)

    if episode_runner is not None:
        metadata, observations, rewards, trace, metrics = episode_runner(scenario_dir, steps, seed)
    else:
        from smart_buildings import evaluate as eval_mod

        env = eval_mod.load_hybrid_environment(gin_config_path)
        tracker = eval_mod.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0

        metadata = dict(eval_mod.create_building_meta_data(env, scenario_dir))
        action_spec = env.action_spec()
        policy = InstrumentedVacancyTeacherV6(metadata, action_spec)

        tracker.reset()
        obs = tracker.last_obs
        obs_list: list[np.ndarray] = []
        rewards = np.empty(steps, dtype=np.float32)

        for step in range(steps):
            obs_arr = np.asarray(obs, dtype=np.float32)
            obs_list.append(obs_arr.copy())
            raw_action = policy.get_action(obs_arr)
            action = eval_mod.validate_action(raw_action, action_spec)
            obs, reward, terminated, truncated, _ = tracker.step(action)
            rewards[step] = float(reward)
            if terminated or truncated:
                if step + 1 != steps:
                    raise RuntimeError(f"Episode ended early at step {step + 1}/{steps}")
                break

        observations = np.asarray(obs_list, dtype=np.float32)
        trace = policy.build_residual_trace()
        total_reward = float(rewards.sum())
        summary_dict: dict[str, Any] = {"total_reward": total_reward}
        if hasattr(tracker, "get_summary"):
            try:
                summary_dict = dict(tracker.get_summary())
            except Exception:
                summary_dict = {"total_reward": total_reward}
        metrics = _extract_metrics(summary_dict, steps)

    valid = trace["valid_mask"]
    r_valid = trace["r_free_target"][valid]

    np.save(obs_path, observations)
    np.save(ep_dir / "rewards.npy", rewards)
    np.savez_compressed(res_path, **trace)

    metadata_keys = (
        "comfort_temp_window",
        "eco_temp_window",
        "morning_start_hour",
        "evening_start_hour",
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

    def _json_safe(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, dict):
            return {str(k): _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_safe(v) for v in obj]
        return obj

    slim_meta = {k: _json_safe(metadata[k]) for k in metadata_keys if k in metadata}
    meta_path.write_text(json.dumps(slim_meta, indent=2) + "\n", encoding="utf-8")

    row = {
        "building": building,
        "weather": weather,
        "steps": int(steps),
        "seed": int(seed),
        "n_zones": int(len(trace["zone_ids"])),
        "valid_steps": int(valid.sum()),
        "total_reward": float(metrics["total_reward"]),
        "score": float(metrics["score"]),
        "comfort_regret": float(metrics["comfort_regret"]),
        "energy_cost": float(metrics["energy_cost"]),
        "carbon_emission": float(metrics["carbon_emission"]),
        "r_free_mae_k": float(np.mean(np.abs(r_valid))) if len(r_valid) else 0.0,
        "r_free_rmse_k": float(np.sqrt(np.mean(np.square(r_valid)))) if len(r_valid) else 0.0,
        "options_sha256": options_sha,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "from_receipt": False,
    }
    tmp = receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    tmp.replace(receipt_path)
    print(
        f"[DONE ] {building}/{weather:11s} | score={row['score']:.6f} "
        f"r_mae={row['r_free_mae_k']:.5f}K r_rmse={row['r_free_rmse_k']:.5f}K "
        f"valid={row['valid_steps']}/{steps} ({row['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return row


_COLLECT_CTX: dict[str, Any] = {}


def _collect_worker(task: tuple[str, str]) -> dict[str, Any]:
    building, weather = task
    ctx = _COLLECT_CTX
    return _collect_single_v6_scenario(
        comp_path=ctx["comp_path"],
        out_path=ctx["out_path"],
        building=building,
        weather=weather,
        steps=ctx["steps"],
        seed=ctx["seed"],
        options_sha=ctx["options_sha"],
        episode_runner=ctx["episode_runner"],
    )


def collect_v6_vacancy_rollouts(
    comp_dir: str | Path,
    out_dir: str | Path,
    *,
    scenarios: Sequence[tuple[str, str]] = TRAIN_20_SCENARIOS,
    steps: int = 8640,
    seed: int = 42,
    max_workers: int = 4,
    episode_runner: Callable[
        [Path, int, int],
        tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, float]],
    ]
    | None = None,
) -> dict[str, Any]:
    """Collect on-policy Gen-3.5 `VacancyAwareThermalPolicy` rollouts across training scenarios."""
    comp_path = Path(comp_dir).resolve()
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    forbidden = [f"{b}/{w}" for b, w in scenarios if b in {"building_train_7", "building_train_8"}]
    if forbidden:
        raise ValueError(f"Refusing to collect holdout scenarios for training: {forbidden}")

    options_sha = canonical_v6_options_sha256()
    tasks = list(scenarios)
    workers = max(1, min(int(max_workers), len(tasks)))
    use_fork = (
        workers > 1
        and episode_runner is None
        and hasattr(os, "fork")
        and "fork" in multiprocessing.get_all_start_methods()
    )

    rows: list[dict[str, Any]] = []
    prev_cwd = Path.cwd()
    try:
        if episode_runner is None:
            os.chdir(comp_path)
        if use_fork:
            _COLLECT_CTX.clear()
            _COLLECT_CTX.update({
                "comp_path": comp_path,
                "out_path": out_path,
                "steps": int(steps),
                "seed": int(seed),
                "options_sha": options_sha,
                "episode_runner": None,
            })
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                futs = [ex.submit(_collect_worker, t) for t in tasks]
                for f in as_completed(futs):
                    rows.append(f.result())
        else:
            for b, w in tasks:
                rows.append(
                    _collect_single_v6_scenario(
                        comp_path=comp_path,
                        out_path=out_path,
                        building=b,
                        weather=w,
                        steps=int(steps),
                        seed=int(seed),
                        options_sha=options_sha,
                        episode_runner=episode_runner,
                    )
                )
    finally:
        os.chdir(prev_cwd)

    rows.sort(key=lambda r: (r["building"], r["weather"]))
    csv_path = out_path / "collection_summary.csv"
    fieldnames = [
        "building",
        "weather",
        "steps",
        "seed",
        "n_zones",
        "valid_steps",
        "total_reward",
        "score",
        "comfort_regret",
        "energy_cost",
        "carbon_emission",
        "r_free_mae_k",
        "r_free_rmse_k",
        "options_sha256",
        "elapsed_sec",
        "from_receipt",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "schema_version": 1,
        "policy": VACANCY_TEACHER_POLICY_KEY,
        "options_sha256": options_sha,
        "scenario_count": len(rows),
        "steps_per_episode": int(steps),
        "seed": int(seed),
        "mean_score": float(np.mean([r["score"] for r in rows])),
        "mean_r_free_mae_k": float(np.mean([r["r_free_mae_k"] for r in rows])),
        "mean_r_free_rmse_k": float(np.mean([r["r_free_rmse_k"] for r in rows])),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "scenarios": rows,
    }
    (out_path / "collection_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def iter_v6_vacancy_rollouts(
    rollout_root: str | Path,
    *,
    expected_steps: int = 8640,
    expected_options_sha256: str | None = VACANCY_OPTIONS_SHA256,
    require_all_20: bool = True,
) -> Iterator[dict[str, Any]]:
    """Stream on-policy Gen-3.5 vacancy rollout episodes with strict leakage & integrity checks."""
    root = Path(rollout_root).resolve()
    candidates = [
        root / "rollouts" / VACANCY_TEACHER_POLICY_KEY,
        root / VACANCY_TEACHER_POLICY_KEY,
        root,
    ]
    base_dir = next((c for c in candidates if (c / "building_train_1").is_dir()), None)
    if base_dir is None:
        raise FileNotFoundError(
            f"Could not find {VACANCY_TEACHER_POLICY_KEY} rollout folders under {root}"
        )

    found: list[tuple[str, str, Path]] = []
    for b_dir in sorted(p for p in base_dir.iterdir() if p.is_dir()):
        if b_dir.name in {"building_train_7", "building_train_8"}:
            raise ValueError(f"Holdout leakage detected in rollout directory: {b_dir}")
        for w_dir in sorted(p for p in b_dir.iterdir() if p.is_dir()):
            if (w_dir / "observations.npy").is_file() and (w_dir / "residuals.npz").is_file():
                found.append((b_dir.name, w_dir.name, w_dir))

    if require_all_20:
        found_pairs = {(b, w) for b, w, _ in found}
        missing = sorted(set(TRAIN_20_SCENARIOS) - found_pairs)
        if missing:
            raise ValueError(f"Missing {len(missing)}/20 training vacancy scenarios: {missing[:5]}")

    for building, weather, folder in found:
        if expected_options_sha256 and (folder / "receipt.json").is_file():
            rec = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
            got_sha = rec.get("options_sha256")
            if got_sha and got_sha != expected_options_sha256:
                raise ValueError(
                    f"Options SHA mismatch in {folder}: expected {expected_options_sha256}, got {got_sha}"
                )
        bm = json.loads((folder / "building_metadata.json").read_text(encoding="utf-8"))
        obs = np.load(folder / "observations.npy", allow_pickle=False)
        with np.load(folder / "residuals.npz", allow_pickle=False) as z:
            r_free_target = np.asarray(z["r_free_target"], dtype=np.float32).copy()
            valid_mask = np.asarray(z["valid_mask"], dtype=bool).copy()
            zone_ids = tuple(z["zone_ids"].tolist())

        expected_zones = tuple(sorted(bm["zone_action_indices"]))
        if zone_ids != expected_zones:
            raise ValueError(f"Zone alignment mismatch in {folder}: {zone_ids[:3]} != {expected_zones[:3]}")
        if len(obs) != expected_steps or len(r_free_target) != expected_steps:
            raise ValueError(
                f"Unexpected length in {folder}: obs={len(obs)}, r={len(r_free_target)}, expected={expected_steps}"
            )
        yield {
            "building": building,
            "weather": weather,
            "steps": expected_steps,
            "metadata": bm,
            "observations": obs,
            "r_free_target": r_free_target,
            "valid_mask": valid_mask,
        }


def build_v6_residual_dataset_from_rollouts(
    rollout_root: str | Path,
    *,
    expected_steps: int = 8640,
    expected_options_sha256: str | None = VACANCY_OPTIONS_SHA256,
    require_all_20: bool = True,
    train_fraction: float = 0.8,
    purge_steps: int = 288,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Stream Gen-3.5 vacancy rollouts into flat `(x_fit, y_fit, x_val, y_val)` float32 arrays."""
    x_fit_parts: list[np.ndarray] = []
    y_fit_parts: list[np.ndarray] = []
    x_val_parts: list[np.ndarray] = []
    y_val_parts: list[np.ndarray] = []
    episode_logs: list[dict[str, Any]] = []
    n_feat = len(FEATURE_NAMES_V6_VACANCY)

    for ep in iter_v6_vacancy_rollouts(
        rollout_root,
        expected_steps=expected_steps,
        expected_options_sha256=expected_options_sha256,
        require_all_20=require_all_20,
    ):
        enc = ThermalZoneFeatureEncoderV6(ep["metadata"], feature_version=FEATURE_VERSION_V6)
        feats = enc.transform_episode(ep["observations"]).astype(np.float32, copy=False)
        r_free = ep["r_free_target"]
        valid_mask = ep["valid_mask"]
        fit_idx, val_idx = temporal_split_indices(
            len(feats), train_fraction=train_fraction, purge_steps=purge_steps, stride=stride
        )
        fit_idx = fit_idx[valid_mask[fit_idx]]
        val_idx = val_idx[valid_mask[val_idx]]
        if len(fit_idx) == 0 or len(val_idx) == 0:
            raise ValueError(f"No valid residual rows in {ep['building']}/{ep['weather']}")

        xf = feats[fit_idx].reshape(-1, n_feat)
        yf = r_free[fit_idx].reshape(-1)
        xv = feats[val_idx].reshape(-1, n_feat)
        yv = r_free[val_idx].reshape(-1)

        x_fit_parts.append(xf)
        y_fit_parts.append(yf)
        x_val_parts.append(xv)
        y_val_parts.append(yv)
        episode_logs.append({
            "building": ep["building"],
            "weather": ep["weather"],
            "n_zones": int(feats.shape[1]),
            "valid_steps": int(valid_mask.sum()),
            "fit_rows": int(len(xf)),
            "val_rows": int(len(xv)),
            "val_zero_mae_k": float(np.mean(np.abs(yv))),
        })
        del ep, feats, r_free, valid_mask

    x_fit = np.concatenate(x_fit_parts, axis=0)
    y_fit = np.concatenate(y_fit_parts, axis=0)
    x_val = np.concatenate(x_val_parts, axis=0)
    y_val = np.concatenate(y_val_parts, axis=0)
    del x_fit_parts, y_fit_parts, x_val_parts, y_val_parts
    gc.collect()
    return x_fit, y_fit, x_val, y_val, episode_logs


def fit_v6_residual_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray | None = None,
    y_valid: np.ndarray | None = None,
    *,
    backend: str = "lightgbm",
    objective: str = "regression",
    huber_alpha: float = 0.15,
    max_iter: int = 400,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 63,
    max_depth: int = 8,
    min_samples_leaf: int = 200,
    l2_regularization: float = 20.0,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    max_delta_k: float = DEFAULT_MAX_DELTA_K,
    min_model_updates: int = DEFAULT_MIN_MODEL_UPDATES,
    random_state: int = 42,
) -> tuple[CompiledResidualForestV4, dict[str, Any]]:
    """Train 1-output Gen-3.5 Residual GBDT (`zone-v6-vacancy`, 33 features) & compile to NumPy."""
    fnames = FEATURE_NAMES_V6_VACANCY
    x_arr = np.asarray(x_train, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.float32).ravel()
    if x_arr.ndim != 2 or x_arr.shape[1] != len(fnames) or len(y_arr) != len(x_arr):
        raise ValueError("Invalid training arrays for fit_v6_residual_model")
    if not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all():
        raise ValueError("Nonfinite training arrays for fit_v6_residual_model")

    if backend == "lightgbm":
        import lightgbm as lgb

        lgb_kwargs: dict[str, Any] = {
            "objective": objective,
            "n_estimators": max_iter,
            "learning_rate": learning_rate,
            "num_leaves": max_leaf_nodes,
            "max_depth": max_depth,
            "min_child_samples": min_samples_leaf,
            "reg_lambda": l2_regularization,
            "subsample": subsample,
            "subsample_freq": 1,
            "colsample_bytree": colsample_bytree,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        if objective == "huber":
            lgb_kwargs["alpha"] = float(huber_alpha)
        estimator = lgb.LGBMRegressor(**lgb_kwargs)
        estimator.fit(x_arr, y_arr)
        forest = _compile_lightgbm(estimator, len(fnames))
    elif backend == "hist_gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor

        estimator = HistGradientBoostingRegressor(
            loss=objective,
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            early_stopping=False,
            random_state=random_state,
        )
        estimator.fit(x_arr, y_arr)
        forest = _compile_sklearn_hgb(estimator, len(fnames))
    else:
        raise ValueError(f"Unsupported backend {backend!r}")

    model = CompiledResidualForestV4(
        feature_version=FEATURE_VERSION_V6,
        forest=forest,
        backend=backend,
        objective=objective,
        max_delta_k=max_delta_k,
        min_model_updates=min_model_updates,
    )

    probe = x_arr[: min(2048, len(x_arr))]
    ref = np.asarray(estimator.predict(probe), dtype=np.float64).ravel()
    comp = model.predict_raw(probe.astype(np.float64))
    max_diff = float(np.max(np.abs(comp - ref)))
    if not np.allclose(comp, ref, rtol=1e-4, atol=1e-4):
        raise RuntimeError(
            f"Compiled V6 forest diverged from {backend}/{objective} (max_abs_diff={max_diff:.6g})"
        )

    metrics: dict[str, Any] = {}
    if x_valid is not None and y_valid is not None and len(x_valid) > 0:
        yv = np.asarray(y_valid, dtype=np.float64).ravel()
        pred_raw = model.predict_raw(x_valid)
        pred_clip = np.clip(pred_raw, -model.max_delta_k, model.max_delta_k)
        raw_m = compute_residual_regression_metrics(yv, pred_raw)
        clip_m = compute_residual_regression_metrics(yv, pred_clip)
        metrics = {
            "val_mae": clip_m["mae"],
            "val_rmse": clip_m["rmse"],
            "val_r2": clip_m["r2"],
            "val_raw_mae": raw_m["mae"],
            "val_raw_rmse": raw_m["rmse"],
            "val_raw_r2": raw_m["r2"],
            "val_zero_baseline_mae": clip_m["zero_baseline_mae"],
            "val_zero_baseline_rmse": clip_m["zero_baseline_rmse"],
            "val_mae_reduction_pct": clip_m["mae_reduction_pct"],
        }

    info = {
        **model.summary(),
        "hyperparameters": {
            "backend": backend,
            "objective": objective,
            "huber_alpha": float(huber_alpha) if objective == "huber" else None,
            "max_iter": max_iter,
            "learning_rate": learning_rate,
            "max_leaf_nodes": max_leaf_nodes,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "l2_regularization": l2_regularization,
            "subsample": subsample if backend == "lightgbm" else None,
            "colsample_bytree": colsample_bytree if backend == "lightgbm" else None,
            "max_delta_k": float(max_delta_k),
            "min_model_updates": int(min_model_updates),
        },
        "compiled_max_abs_diff": max_diff,
        "residual_metrics": metrics,
        "split_counts": feature_split_counts(forest, fnames),
    }
    return model, info


_EVAL_V6_CTX: dict[str, Any] = {}


def _run_v6_eval_episode(
    *,
    comp_path: Path,
    out_path: Path,
    label: str,
    building: str,
    weather: str,
    steps: int,
    seed: int,
    policy_cls: type,
    v6_cfg: ThermalBoostingV6Config,
    primary_sha: str,
    secondary_sha: str,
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
        raise ValueError(f"Incomplete episode {building}/{weather}: {summary['total_steps']} != {steps}")
    inst = policy_cls.last_instance
    metrics = _extract_metrics(summary, steps)
    row = {
        "policy": label,
        "residual_scale": float(v6_cfg.residual_scale),
        "max_delta_k": float(v6_cfg.max_delta_k),
        "vacancy_grace_steps": int(v6_cfg.vacancy_grace_steps),
        "comfort_margin": float(v6_cfg.comfort_margin),
        "use_upgraded_allocator": bool(v6_cfg.use_upgraded_allocator),
        "scenario": f"{building}/{weather}",
        "building": building,
        "weather": weather,
        "steps": steps,
        "seed": seed,
        **metrics,
        "action_calls": int(inst.action_calls) if inst else 0,
        "prediction_steps": int(inst.prediction_steps) if inst else 0,
        "tree_active_steps": int(inst.tree_active_steps) if inst else 0,
        "fallback_steps": int(inst.fallback_steps) if inst else 0,
        "model_sha256": primary_sha,
        "secondary_sha256": secondary_sha,
        "from_receipt": False,
    }
    tmp = receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    tmp.replace(receipt_path)
    print(
        f"[DONE ] {label:24s} | {building}/{weather:11s} | score={row['score']:.6f} "
        f"(C={row['comfort_regret']:.4f} E={row['energy_cost']:.4f} Cb={row['carbon_emission']:.4f} "
        f"active={row['tree_active_steps']}/{steps} fb={row['fallback_steps']})",
        flush=True,
    )
    return row


def _eval_v6_worker(task: tuple[str, str, str, str]) -> dict[str, Any]:
    label, building, weather, receipt_str = task
    ctx = _EVAL_V6_CTX
    return _run_v6_eval_episode(
        comp_path=ctx["comp_path"],
        out_path=ctx["out_path"],
        label=label,
        building=building,
        weather=weather,
        steps=ctx["steps"],
        seed=ctx["seed"],
        policy_cls=ctx["policy_classes"][label],
        v6_cfg=ctx["policy_cfgs"][label],
        primary_sha=ctx["policy_shas"][label][0],
        secondary_sha=ctx["policy_shas"][label][1],
        receipt_path=Path(receipt_str),
        evaluator=ctx["evaluator"],
    )


def run_v6_holdout_validation(
    comp_dir: str | Path,
    out_dir: str | Path,
    candidate_specs: Sequence[Mapping[str, Any]],
    *,
    evaluator: Callable[..., Mapping[str, Any]],
    scenarios: Sequence[tuple[str, str]] = HOLDOUT_10_SCENARIOS,
    steps: int = 8640,
    seed: int = 42,
    reference_label: str = "v22_vacancy_teacher",
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run paired Holdout 10 evaluation for Gen-3.5 Thermal Boosting V6 candidates."""
    comp_path = Path(comp_dir).resolve()
    out_path = Path(out_dir).resolve()
    receipts_dir = out_path / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    policy_classes: dict[str, type] = {}
    policy_cfgs: dict[str, ThermalBoostingV6Config] = {}
    policy_shas: dict[str, tuple[str, str]] = {}
    policy_meta: dict[str, dict[str, Any]] = {}

    for spec in candidate_specs:
        label = str(spec["label"])
        m_path = spec.get("model_path")
        s_path = spec.get("secondary_model_path")
        raw_cfg = spec.get("v6_config", {})
        v6_cfg = (
            raw_cfg
            if isinstance(raw_cfg, ThermalBoostingV6Config)
            else ThermalBoostingV6Config(**{
                k: (tuple(v) if k == "pressure_caps_pa" and v is not None else v)
                for k, v in dict(raw_cfg).items()
            })
        )
        p_sha = sha256_file(m_path) if m_path is not None else ""
        s_sha = sha256_file(s_path) if s_path is not None else ""
        cls = build_thermal_boosting_v6_policy_class(
            model_path=m_path,
            secondary_model_path=s_path,
            v6_config=v6_cfg,
            policy_name=label,
        )
        policy_classes[label] = cls
        policy_cfgs[label] = v6_cfg
        policy_shas[label] = (p_sha, s_sha)
        policy_meta[label] = {
            "model_path": str(m_path) if m_path is not None else None,
            "secondary_model_path": str(s_path) if s_path is not None else None,
            "model_sha256": p_sha,
            "secondary_sha256": s_sha,
            "v6_config": v6_cfg.to_dict(),
        }

    if reference_label not in policy_classes:
        raise ValueError(f"Reference policy {reference_label!r} not in candidate_specs")

    rows: list[dict[str, Any]] = []
    pending: list[tuple[str, str, str, str]] = []
    for label in policy_classes:
        p_sha, s_sha = policy_shas[label]
        for b, w in scenarios:
            r_path = receipts_dir / f"{label}__{b}__{w}.json"
            if r_path.is_file():
                cached = json.loads(r_path.read_text(encoding="utf-8"))
                if (
                    int(cached.get("steps", -1)) == steps
                    and cached.get("model_sha256", "") == p_sha
                    and cached.get("secondary_sha256", "") == s_sha
                ):
                    cached["from_receipt"] = True
                    rows.append(cached)
                    continue
            pending.append((label, b, w, str(r_path)))

    workers = max(1, min(int(max_workers), len(pending))) if pending else 1
    use_fork = workers > 1 and hasattr(os, "fork") and "fork" in multiprocessing.get_all_start_methods()

    prev_cwd = Path.cwd()
    try:
        if pending and (comp_path / "smart_buildings").is_dir():
            os.chdir(comp_path)
        if use_fork and pending:
            _EVAL_V6_CTX.clear()
            _EVAL_V6_CTX.update({
                "comp_path": comp_path,
                "out_path": out_path,
                "steps": int(steps),
                "seed": int(seed),
                "policy_classes": policy_classes,
                "policy_cfgs": policy_cfgs,
                "policy_shas": policy_shas,
                "evaluator": evaluator,
            })
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                futs = [ex.submit(_eval_v6_worker, t) for t in pending]
                for f in as_completed(futs):
                    rows.append(f.result())
        else:
            for label, b, w, r_str in pending:
                rows.append(
                    _run_v6_eval_episode(
                        comp_path=comp_path,
                        out_path=out_path,
                        label=label,
                        building=b,
                        weather=w,
                        steps=int(steps),
                        seed=int(seed),
                        policy_cls=policy_classes[label],
                        v6_cfg=policy_cfgs[label],
                        primary_sha=policy_shas[label][0],
                        secondary_sha=policy_shas[label][1],
                        receipt_path=Path(r_str),
                        evaluator=evaluator,
                    )
                )
    finally:
        os.chdir(prev_cwd)

    rows.sort(key=lambda r: (r["policy"], r["scenario"]))
    by_policy: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_policy.setdefault(r["policy"], {})[r["scenario"]] = r

    ref_scores = {sc: r["score"] for sc, r in by_policy[reference_label].items()}
    summaries: list[dict[str, Any]] = []
    comparisons: dict[str, dict[str, Any]] = {}

    for label in policy_classes:
        p_rows = list(by_policy[label].values())
        cand_scores = {r["scenario"]: r["score"] for r in p_rows}
        if label != reference_label:
            gate = evaluate_v4_gates(cand_scores, ref_scores)
            comparisons[label] = gate
        else:
            gate = {
                "wins": 0,
                "worst_relative_regression": 0.0,
                "worst_leave_one_out_mean_delta": 0.0,
                "passes_improvement_gate": False,
            }
        summaries.append({
            "policy": label,
            "mean_score": float(np.mean([r["score"] for r in p_rows])),
            "mean_comfort_regret": float(np.mean([r["comfort_regret"] for r in p_rows])),
            "mean_energy_cost": float(np.mean([r["energy_cost"] for r in p_rows])),
            "mean_carbon_emission": float(np.mean([r["carbon_emission"] for r in p_rows])),
            "wins_vs_ref": int(gate["wins"]),
            "worst_rel_regression": float(gate["worst_relative_regression"]),
            "worst_loo_delta": float(gate["worst_leave_one_out_mean_delta"]),
            "passes_improvement_gate": bool(gate["passes_improvement_gate"]),
            "mean_tree_active_steps": float(np.mean([r["tree_active_steps"] for r in p_rows])),
            "total_fallback_steps": int(sum(r["fallback_steps"] for r in p_rows)),
            "model_sha256": policy_shas[label][0],
            "secondary_sha256": policy_shas[label][1],
        })

    summaries.sort(key=lambda s: s["mean_score"])
    report = {
        "schema_version": 1,
        "status": "complete_holdout_10",
        "steps_per_episode": int(steps),
        "seed": int(seed),
        "reference_policy": reference_label,
        "vacancy_options_sha256": VACANCY_OPTIONS_SHA256,
        "policies": policy_meta,
        "summaries": summaries,
        "comparisons": comparisons,
    }

    (out_path / "holdout10_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if rows:
        with (out_path / "holdout10_per_scenario.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    if summaries:
        with (out_path / "holdout10_summary.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)
    return report
