"""Simple, interpretable Contextual Margin (3 knobs) + Pure-NumPy Tree Boosting on AdaptivePlantPolicy.

Built to be easy to understand, explain, and defend in a Machine Learning course report:

1. Anchor (`AdaptivePlantPolicy`, Public LB 0.02128 / Holdout 10 0.01984):
   Embedded verbatim with `TEAM_ADAPTIVE_V1_CONFIG` (or loaded from `best_config.json`).
   When neutral defaults are used, output matches `AdaptivePlantPolicy` bit-for-bit.
2. Three interpretable contextual margin adjustments (`SimpleContextConfig`):
   - `occ_empty_margin_scale`: lowers `comfort_margin_k` when `num_occupants == 0`
     (decoded via `count = obs * 126 + 125`), avoiding wasted energy when empty.
   - `cold_margin_delta_k`: relaxes `comfort_margin_k` in severe cold (e.g. Fairbanks)
     to cut boiler Carbon cost.
   - `hot_margin_delta_k`: relaxes `comfort_margin_k` in extreme heat (e.g. Phoenix)
     to cut chiller Energy cost.
3. Pure-NumPy Gradient Boosted Trees (`CompiledTreeModel` + `zone-v3-ctx`, 24 features):
   Adds 3 causal physical features (`dT`, `oat - zone_T`, decoded `num_occupants`) to
   `zone-v2-ahu` and supports both:
   - `"direct"` distillation (zone damper/reheat predicted directly by trees — clean
     comparison against V1 Boosting trained on `pid_water`), and
   - `"residual"` bounded correction (`adaptive_zone + alpha * delta_trees`, capped at
     `±residual_max_delta` so `alpha = 0` preserves the anchor).

Pure NumPy + Python stdlib in the inference section (safe for Kaggle Internet=Off).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

ECON_K_PER_PA = 0.00322
SUPPLY_AIR_MIN_K = 285.0
SUPPLY_AIR_MAX_K = 305.0
MIN_STATIC_PRESSURE_PA = 200.0
STATIC_PRESSURE_MAX_PA = 2000.0
DEFAULT_OCCUPANCY_NORM_CONST = 125.0

TARGET_FIELDS = (
    "supply_air_damper_percentage_command",
    "reheat_valve_percentage_command",
)

FEATURE_NAMES_V1 = (
    "zone_temperature_c",
    "heating_setpoint_c",
    "cooling_setpoint_c",
    "below_heating_k",
    "above_cooling_k",
    "damper_position_signal",
    "reheat_position_signal",
    "airflow_setpoint",
    "outdoor_temperature_c",
    "supply_temperature_c",
    "ahu_run_signal",
    "comfort_now",
    "comfort_soon",
    "occupancy_signal",
    "hod_sin",
    "hod_cos",
    "dow_sin",
    "dow_cos",
)

FEATURE_NAMES_V2_AHU_EXTRA = (
    "ahu_max_below_heating",
    "ahu_max_above_cooling",
    "ahu_mean_error",
)

FEATURE_NAMES_V3_CTX_EXTRA = (
    "zone_temp_delta_k",
    "oat_minus_zone_k",
    "est_occupants_norm",
)

CONTEXTUAL_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "zone-v1": FEATURE_NAMES_V1,
    "zone-v2-ahu": FEATURE_NAMES_V1 + FEATURE_NAMES_V2_AHU_EXTRA,
    "zone-v3-ctx": FEATURE_NAMES_V1 + FEATURE_NAMES_V2_AHU_EXTRA + FEATURE_NAMES_V3_CTX_EXTRA,
}

# Verified `best_config.json` from `exp-quang-adaptive-plant-opt` (Public LB 0.02128).
TEAM_ADAPTIVE_V1_CONFIG: dict[str, float] = {
    "preheat_blend": 0.676479234925745,
    "precool_blend": 0.23012289397698413,
    "comfort_margin_k": 0.7948352171209445,
    "end_coast_k": 0.013922858175435267,
    "worst_weight": 0.2739829638978969,
    "kp_heat": 0.3217397223272784,
    "kp_cool": 0.1,
    "ki": 0.031521902594947464,
    "kd": 0.1773847228047171,
    "integral_limit": 8.0,
    "u_ema_alpha": 0.5357138149364563,
    "max_du_per_step": 0.4962128882984523,
    "ahu_on_deadband_k": 0.0,
    "eco_ahu_on_deadband_k": 0.3376308822060592,
    "cool_pressure_gain": 0.9065669969740959,
    "cool_pressure_ema_alpha": 0.3197550174184901,
    "heat_pressure_base": 0.029355434856171723,
    "heat_pressure_gain": 0.01351976929938456,
    "heat_pressure_thresh_k": 1.2683921559627822,
    "econ_margin": 1.145688138509245,
    "zone_damper_cool_k": 1.7971636558296025,
    "zone_damper_heat_k": 3.273415849192112,
    "heat_damper_thresh_k": 0.40834554790213395,
    "reheat_full_k": 1.8528931555287074,
    "reheat_bias_k": 0.17515488202204355,
    "water_reset_full_k": 2.6255807149917416,
    "water_effort_weight": 1.1996970711584274,
    "water_effort_quantile": 0.25,
}


@dataclass(frozen=True)
class AdaptivePlantConfig:
    """Base 28-parameter team anchor config (compatible with `best_config.json`)."""

    preheat_blend: float = 0.70
    precool_blend: float = 0.50
    comfort_margin_k: float = 0.30
    end_coast_k: float = 0.00
    worst_weight: float = 0.45
    kp_heat: float = 0.35
    kp_cool: float = 0.30
    ki: float = 0.015
    kd: float = 0.15
    integral_limit: float = 8.0
    u_ema_alpha: float = 0.45
    max_du_per_step: float = 0.25
    ahu_on_deadband_k: float = 0.05
    eco_ahu_on_deadband_k: float = 0.25
    cool_pressure_gain: float = 0.85
    cool_pressure_ema_alpha: float = 0.40
    heat_pressure_base: float = 0.05
    heat_pressure_gain: float = 0.15
    heat_pressure_thresh_k: float = 2.0
    econ_margin: float = 1.0
    zone_damper_cool_k: float = 2.2
    zone_damper_heat_k: float = 3.0
    heat_damper_thresh_k: float = 1.5
    reheat_full_k: float = 1.8
    reheat_bias_k: float = 0.20
    water_reset_full_k: float = 3.5
    water_effort_weight: float = 0.80
    water_effort_quantile: float = 0.25

    @classmethod
    def team_v1(cls) -> "AdaptivePlantConfig":
        return cls(**TEAM_ADAPTIVE_V1_CONFIG)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "AdaptivePlantConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = asdict(cls())
        return cls(**{k: float(v) for k, v in data.items() if k in valid})


@dataclass(frozen=True)
class SimpleContextConfig:
    """Interpretable contextual margin + Regime-Gated Pure-NumPy Tree Boosting config.

    Defaults are strictly NEUTRAL so `SimpleContextConfig()` matches `AdaptivePlantPolicy`
    bit-for-bit.
    """

    # Contextual margin knobs targeting the 57.9% Energy+Carbon loss of 0.02128:
    occ_empty_margin_scale: float = 1.0  # 0.0 drops comfort margin when num_occupants == 0
    cold_margin_delta_k: float = 0.0     # negative relaxes margin in severe cold (oat < mean_T - 10K)
    hot_margin_delta_k: float = 0.0      # negative relaxes margin in extreme heat (oat > mean_T + 4K)
    load_gate_threshold: float = 0.0     # 0.0 = always apply; >0 (e.g. 0.50) only relax when AHU load_ema > threshold

    # Pure-NumPy Boosting integration at zone level:
    # - "none": no tree model applied
    # - "direct": tree model directly outputs zone (damper, reheat) [Distillation]
    # - "residual": adaptive_zone + clip(residual_alpha * delta_trees, ±residual_max_delta)
    # - "cold_gated": smoothly blend distilled tree output into zone actions ONLY during deep-cold heating
    boosting_mode: str = "none"
    residual_alpha: float = 0.0
    residual_max_delta: float = 0.20
    cold_boost_alpha: float = 0.0        # blend weight in [0, 1] for boosting_mode="cold_gated"

    def is_neutral(self) -> bool:
        return (
            self.occ_empty_margin_scale == 1.0
            and self.cold_margin_delta_k == 0.0
            and self.hot_margin_delta_k == 0.0
            and self.load_gate_threshold == 0.0
            and (
                self.boosting_mode == "none"
                or (self.boosting_mode == "residual" and self.residual_alpha == 0.0)
                or (self.boosting_mode == "cold_gated" and self.cold_boost_alpha == 0.0)
            )
        )

    @classmethod
    def ablation_presets(cls) -> dict[str, "SimpleContextConfig"]:
        """Clean, interpretable 1-variable ablation presets for the course report."""
        return {
            "anchor_neutral": cls(),
            "ctx_occ_only": cls(occ_empty_margin_scale=0.0),
            "ctx_climate_only": cls(cold_margin_delta_k=-0.25, hot_margin_delta_k=-0.35),
            "ctx_occ_climate": cls(
                occ_empty_margin_scale=0.0,
                cold_margin_delta_k=-0.25,
                hot_margin_delta_k=-0.35,
            ),
            "load_gated_margin": cls(
                cold_margin_delta_k=-0.35,
                hot_margin_delta_k=-0.45,
                load_gate_threshold=0.50,
            ),
            "cold_gated_boost_a0.5": cls(
                boosting_mode="cold_gated",
                cold_boost_alpha=0.50,
            ),
            "cold_gated_boost_a1.0": cls(
                boosting_mode="cold_gated",
                cold_boost_alpha=1.00,
            ),
            "load_margin_plus_cold_boost": cls(
                cold_margin_delta_k=-0.35,
                hot_margin_delta_k=-0.45,
                load_gate_threshold=0.50,
                boosting_mode="cold_gated",
                cold_boost_alpha=1.00,
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "SimpleContextConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = asdict(cls())
        kwargs: dict[str, Any] = {}
        for k, v in data.items():
            if k in valid:
                kwargs[k] = str(v) if k == "boosting_mode" else float(v)
        return cls(**kwargs)


def decode_occupant_count(occ_signal: float, norm_const: float = DEFAULT_OCCUPANCY_NORM_CONST) -> float:
    """Decode raw occupant count from `num_occupants = (count - 125) / 126`."""
    if not np.isfinite(occ_signal):
        return 0.0
    return float(max(0.0, occ_signal * (norm_const + 1.0) + norm_const))


def _eval_flat_forest(x: np.ndarray, forest: dict[str, Any]) -> np.ndarray:
    """Evaluate a compiled flat tree forest in pure NumPy (leaf self-loop traversal)."""
    n_samples = len(x)
    out = np.full(n_samples, float(forest["base_score"]), dtype=np.float64)
    roots = forest["roots"]
    if len(roots) == 0:
        return out
    feat_idx = forest["feature_idx"]
    thresh = forest["threshold"]
    left = forest["left"]
    right = forest["right"]
    val = forest["value"]
    nodes = np.broadcast_to(roots[None, :], (n_samples, len(roots))).copy()
    row_idx = np.arange(n_samples)[:, None]
    for _ in range(int(forest["max_depth"])):
        go_left = x[row_idx, feat_idx[nodes]] <= thresh[nodes]
        nodes = np.where(go_left, left[nodes], right[nodes])
    out += val[nodes].sum(axis=1)
    return out


class CompiledTreeModel:
    """Pure-NumPy two-output boosted forest (`allow_pickle=False`) for direct or residual inference."""

    def __init__(
        self,
        feature_version: str,
        forests: tuple[dict[str, Any], dict[str, Any]],
        backend: str = "hist_gbm",
        mode: str = "direct",
        target_scale: float = 1.0,
    ) -> None:
        if feature_version not in CONTEXTUAL_FEATURE_SETS:
            raise ValueError(f"Unknown feature_version {feature_version!r}")
        if mode not in ("direct", "residual"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'direct' or 'residual'")
        if len(forests) != 2:
            raise ValueError("Expected 2 forests (damper, reheat)")
        self.feature_version = feature_version
        self.feature_names = CONTEXTUAL_FEATURE_SETS[feature_version]
        self.forests = forests
        self.backend = str(backend)
        self.mode = mode
        self.target_scale = float(target_scale)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict clipped values in [-1, 1] for shape `(N, n_features)`."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.feature_names) or not np.isfinite(arr).all():
            raise ValueError("Invalid feature matrix for CompiledTreeModel")
        preds = np.column_stack([
            _eval_flat_forest(arr, self.forests[0]),
            _eval_flat_forest(arr, self.forests[1]),
        ])
        if not np.isfinite(preds).all():
            raise ValueError("Nonfinite prediction from CompiledTreeModel")
        return np.clip(preds, -1.0, 1.0)

    def predict_delta(self, x: np.ndarray, alpha: float = 1.0, max_delta: float = 0.20) -> np.ndarray:
        """Predict bounded residual correction `clip(alpha * target_scale * pred, -cap, cap)`."""
        return np.clip(float(alpha) * self.target_scale * self.predict(x), -float(max_delta), float(max_delta))

    def summary(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "mode": self.mode,
            "feature_version": self.feature_version,
            "n_features": len(self.feature_names),
            "target_scale": self.target_scale,
            "damper_trees": int(len(self.forests[0]["roots"])),
            "reheat_trees": int(len(self.forests[1]["roots"])),
            "damper_max_depth": int(self.forests[0]["max_depth"]),
            "reheat_max_depth": int(self.forests[1]["max_depth"]),
        }

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "backend": np.array(self.backend),
            "mode": np.array(self.mode),
            "feature_version": np.array(self.feature_version),
            "feature_names": np.array(self.feature_names),
            "target_fields": np.array(TARGET_FIELDS),
            "target_scale": np.array(self.target_scale, dtype=np.float64),
        }
        for i, forest in enumerate(self.forests):
            payload[f"t{i}_base_score"] = np.array(float(forest["base_score"]), dtype=np.float64)
            payload[f"t{i}_max_depth"] = np.array(int(forest["max_depth"]), dtype=np.int32)
            payload[f"t{i}_roots"] = np.asarray(forest["roots"], dtype=np.int32)
            payload[f"t{i}_feature_idx"] = np.asarray(forest["feature_idx"], dtype=np.int32)
            payload[f"t{i}_threshold"] = np.asarray(forest["threshold"], dtype=np.float64)
            payload[f"t{i}_left"] = np.asarray(forest["left"], dtype=np.int32)
            payload[f"t{i}_right"] = np.asarray(forest["right"], dtype=np.int32)
            payload[f"t{i}_value"] = np.asarray(forest["value"], dtype=np.float64)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "CompiledTreeModel":
        with np.load(path, allow_pickle=False) as data:
            feature_version = str(data["feature_version"].item())
            expected_names = CONTEXTUAL_FEATURE_SETS.get(feature_version)
            if expected_names is None or tuple(data["feature_names"].tolist()) != expected_names:
                raise ValueError(f"Feature schema mismatch in {path}")
            if tuple(data["target_fields"].tolist()) != TARGET_FIELDS:
                raise ValueError(f"Target schema mismatch in {path}")
            forests = []
            for i in range(2):
                forests.append({
                    "base_score": float(data[f"t{i}_base_score"].item()),
                    "max_depth": int(data[f"t{i}_max_depth"].item()),
                    "roots": np.asarray(data[f"t{i}_roots"], dtype=np.int32),
                    "feature_idx": np.asarray(data[f"t{i}_feature_idx"], dtype=np.int32),
                    "threshold": np.asarray(data[f"t{i}_threshold"], dtype=np.float64),
                    "left": np.asarray(data[f"t{i}_left"], dtype=np.int32),
                    "right": np.asarray(data[f"t{i}_right"], dtype=np.int32),
                    "value": np.asarray(data[f"t{i}_value"], dtype=np.float64),
                })
            return cls(
                feature_version=feature_version,
                forests=(forests[0], forests[1]),
                backend=str(data["backend"].item()) if "backend" in data else "hist_gbm",
                mode=str(data["mode"].item()) if "mode" in data else "direct",
                target_scale=float(data["target_scale"].item()) if "target_scale" in data else 1.0,
            )


class ContextualZoneFeatureEncoder:
    """Causal per-zone feature encoder (`zone-v1`, `zone-v2-ahu`, `zone-v3-ctx`)."""

    def __init__(self, metadata: dict[str, Any], feature_version: str = "zone-v3-ctx") -> None:
        if feature_version not in CONTEXTUAL_FEATURE_SETS:
            raise ValueError(f"Unknown feature_version {feature_version!r}")
        self.feature_version = feature_version
        self.feature_names = CONTEXTUAL_FEATURE_SETS[feature_version]
        names = list(metadata["observation_field_names"])
        self.width = len(names)
        lookup = {name: i for i, name in enumerate(names)}
        self.zones = tuple(sorted(metadata["zone_action_indices"]))
        self.action_indices = np.array(
            [[metadata["zone_action_indices"][z][f] for f in TARGET_FIELDS] for z in self.zones],
            dtype=int,
        )
        parents: dict[str, str] = {}
        for ahu, rooms in metadata["ahu_zone_assignments"].items():
            for room in rooms:
                parents[room.replace("room_", "VAV_")] = ahu
        ahu_to_idx: dict[str, list[int]] = {}
        for z_idx, zone in enumerate(self.zones):
            ahu_to_idx.setdefault(parents[zone], []).append(z_idx)
        self.ahu_groups = tuple(np.asarray(idxs, dtype=int) for idxs in ahu_to_idx.values())

        self.zone_columns = np.array(
            [
                [
                    lookup[f"{z}_{field}"]
                    for field in (
                        "zone_air_temperature_sensor",
                        "zone_air_heating_temperature_setpoint_sensor",
                        "zone_air_cooling_temperature_setpoint_sensor",
                        *TARGET_FIELDS,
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
                    lookup[f"ahs_{parents[z]}_{field}"]
                    for field in (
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
        self.normalizers = metadata["observation_normalization_metadata"]
        self._prev_zone_temp_k: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_zone_temp_k = None

    def _native(self, values: np.ndarray, field: str) -> np.ndarray:
        norm = self.normalizers.get(field)
        return values if norm is None else values * norm["sample_std"] + norm["sample_mean"]

    def _physical_kelvin(self, values: np.ndarray, field: str) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        return arr if np.median(arr) > 150.0 else self._native(arr, field)

    def transform_episode(self, observations: np.ndarray) -> np.ndarray:
        """Encode `(T, obs_dim)` -> `(T, n_zones, n_features)` strictly causally."""
        obs = np.asarray(observations, dtype=np.float64)
        if obs.ndim != 2 or obs.shape[1] != self.width or not np.isfinite(obs).all():
            raise ValueError("Invalid observation array")
        z = obs[:, self.zone_columns]
        a = obs[:, self.ahu_columns]
        temp = self._native(z[:, :, 0], "zone_air_temperature_sensor")
        low = self._native(z[:, :, 1], "zone_air_heating_temperature_setpoint_sensor")
        high = self._native(z[:, :, 2], "zone_air_cooling_temperature_setpoint_sensor")
        outside_compat = self._native(a[:, :, 0], "outside_air_temperature_sensor")
        supply_compat = self._native(a[:, :, 1], "supply_air_temperature_sensor")

        below_heating = np.maximum(low - temp, 0.0)
        above_cooling = np.maximum(temp - high, 0.0)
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
                        below_heating,
                        above_cooling,
                        z[:, :, 3],
                        z[:, :, 4],
                        z[:, :, 5],
                        outside_compat - 273.15,
                        supply_compat - 273.15,
                        a[:, :, 2],
                    ),
                    axis=-1,
                ),
                global_values,
            ),
            axis=-1,
        )
        if self.feature_version == "zone-v1":
            return base

        signed_err = below_heating - above_cooling
        ahu_max_below = np.empty_like(below_heating)
        ahu_max_above = np.empty_like(above_cooling)
        ahu_mean_err = np.empty_like(signed_err)
        for idxs in self.ahu_groups:
            ahu_max_below[:, idxs] = below_heating[:, idxs].max(axis=1, keepdims=True)
            ahu_max_above[:, idxs] = above_cooling[:, idxs].max(axis=1, keepdims=True)
            ahu_mean_err[:, idxs] = signed_err[:, idxs].mean(axis=1, keepdims=True)
        v2 = np.concatenate(
            (base, np.stack((ahu_max_below, ahu_max_above, ahu_mean_err), axis=-1)),
            axis=-1,
        )
        if self.feature_version == "zone-v2-ahu":
            return v2

        dtemp = np.zeros_like(temp)
        if len(temp) > 1:
            dtemp[1:] = np.clip(temp[1:] - temp[:-1], -3.0, 3.0)
        oat_k = self._physical_kelvin(a[:, :, 0], "outside_air_temperature_sensor")
        oat_minus_zone = np.clip(oat_k - temp, -60.0, 40.0)
        occ_sig = obs[:, self.global_columns[2]]
        raw_occ = np.maximum(0.0, occ_sig * (DEFAULT_OCCUPANCY_NORM_CONST + 1.0) + DEFAULT_OCCUPANCY_NORM_CONST)
        occ_norm = np.broadcast_to(np.clip(raw_occ / 20.0, 0.0, 2.0)[:, None], temp.shape)
        return np.concatenate((v2, np.stack((dtemp, oat_minus_zone, occ_norm), axis=-1)), axis=-1)

    def transform_step(self, obs_1d: np.ndarray) -> np.ndarray:
        """Encode one online observation `(obs_dim,)` -> `(n_zones, n_features)`."""
        obs = np.asarray(obs_1d, dtype=np.float64)[None, :]
        feats = self.transform_episode(obs)[0]
        if self.feature_version == "zone-v3-ctx":
            z_temp_k = self._native(obs[:, self.zone_columns[:, 0]], "zone_air_temperature_sensor")[0]
            if self._prev_zone_temp_k is not None:
                feats[:, -3] = np.clip(z_temp_k - self._prev_zone_temp_k, -3.0, 3.0)
            self._prev_zone_temp_k = z_temp_k.copy()
        return feats


class AdaptivePlantPolicy:
    """Exact team anchor controller (`exp-quang-submit-adaptive`, Public LB 0.02128)."""

    name = "adaptive_plant"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        config: AdaptivePlantConfig | dict[str, Any] | str | Path | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        if isinstance(config, (str, Path)):
            self.cfg = AdaptivePlantConfig.from_json(config)
        elif isinstance(config, dict):
            self.cfg = AdaptivePlantConfig(**config)
        elif isinstance(config, AdaptivePlantConfig):
            self.cfg = config
        else:
            self.cfg = AdaptivePlantConfig.team_v1()

        self.comfort_temp_window = building_meta_data["comfort_temp_window"]
        self.eco_temp_window = building_meta_data["eco_temp_window"]
        self.morning_start_hour = building_meta_data["morning_start_hour"]
        self.evening_start_hour = building_meta_data["evening_start_hour"]
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.field_names = list(building_meta_data["observation_field_names"])
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]

        z_norm = building_meta_data["observation_normalization_metadata"]["zone_air_temperature_sensor"]
        self._zone_mean = float(z_norm["sample_mean"])
        self._zone_std = float(z_norm["sample_std"])

        self._name_to_idx = {name: i for i, name in enumerate(self.field_names)}
        self.hod_sin_idx = self._name_to_idx["hod_sin_000"]
        self.hod_cos_idx = self._name_to_idx["hod_cos_000"]
        self.dow_sin_idx = self._name_to_idx["dow_sin_000"]
        self.dow_cos_idx = self._name_to_idx["dow_cos_000"]
        self.comfort_now_idx = self._name_to_idx.get("comfort_mode_now")
        self.comfort_soon_idx = self._name_to_idx.get("comfort_mode_soon")
        self.num_occupants_idx = self._name_to_idx.get("num_occupants")

        self._build_ahu_mapping()
        self.reset()

    @staticmethod
    def _numeric_suffix(name: str) -> int:
        match = re.search(r"(\d+)", name)
        return int(match.group(1)) if match else 0

    def _build_ahu_mapping(self) -> None:
        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=self._numeric_suffix)
        self.n_ahu = min(len(self.temp_indices), len(ahu_ids))
        self.ahu_controllers: list[dict[str, Any]] = []
        for i, ahu_id in enumerate(ahu_ids[: self.n_ahu]):
            zones: list[dict[str, Any]] = []
            for room in self.ahu_zone_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                t_idx = self._name_to_idx.get(f"{vav_id}_zone_air_temperature_sensor")
                if t_idx is None:
                    continue
                act_map = self.zone_action_indices.get(vav_id, {})
                zones.append({
                    "vav_id": vav_id,
                    "temp_idx": t_idx,
                    "lo_idx": self._name_to_idx.get(f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"),
                    "hi_idx": self._name_to_idx.get(f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"),
                    "damper_idx": act_map.get("supply_air_damper_percentage_command"),
                    "reheat_idx": act_map.get("reheat_valve_percentage_command"),
                })
            self.ahu_controllers.append({
                "ahu_id": ahu_id,
                "temp_idx": self.temp_indices[i],
                "pressure_idx": self.pressure_indices[i] if i < len(self.pressure_indices) else None,
                "recirc_idx": self.recirculation_indices[i] if i < len(self.recirculation_indices) else None,
                "oat_idx": self._name_to_idx.get(f"ahs_{ahu_id}_outside_air_temperature_sensor"),
                "run_discrete_idx": i,
                "zones": zones,
            })
        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        self.water_discrete_idx = self.n_discrete - 1

    def reset(self) -> None:
        self._ahu_state = [
            {"integral": 0.0, "prev_error": 0.0, "u_smooth": 0.0, "p_smooth": 0.0, "active": False}
            for _ in range(self.n_ahu)
        ]

    def _denormalize_zone_temp(self, val: float) -> float:
        return float(val) * self._zone_std + self._zone_mean

    @staticmethod
    def _cyclic_to_index(sin_v: float, cos_v: float, period: int) -> int:
        angle = np.arctan2(sin_v, cos_v)
        if angle < 0:
            angle += 2 * np.pi
        return int(np.floor(period * angle / (2 * np.pi)))

    def _effective_schedule_band(self, obs: np.ndarray) -> tuple[float, float, bool, bool]:
        if self.comfort_now_idx is not None:
            comfort_now = float(obs[self.comfort_now_idx]) > 0.5
        else:
            hour = self._cyclic_to_index(obs[self.hod_sin_idx], obs[self.hod_cos_idx], 24)
            day = self._cyclic_to_index(obs[self.dow_sin_idx], obs[self.dow_cos_idx], 7)
            comfort_now = day < 5 and self.morning_start_hour <= hour < self.evening_start_hour
        comfort_soon = float(obs[self.comfort_soon_idx]) > 0.5 if self.comfort_soon_idx is not None else comfort_now

        c_lo, c_hi = float(self.comfort_temp_window[0]), float(self.comfort_temp_window[1])
        e_lo, e_hi = float(self.eco_temp_window[0]), float(self.eco_temp_window[1])
        if comfort_now:
            lo, hi = c_lo, c_hi
            if not comfort_soon and self.cfg.end_coast_k > 0.0:
                lo = max(e_lo, lo - self.cfg.end_coast_k)
                hi = min(e_hi, hi + self.cfg.end_coast_k)
        elif comfort_soon:
            lo = e_lo + self.cfg.preheat_blend * max(0.0, c_lo - e_lo)
            hi = e_hi - self.cfg.precool_blend * max(0.0, e_hi - c_hi)
        else:
            lo, hi = e_lo, e_hi
        return lo, hi, comfort_now, comfort_soon

    @staticmethod
    def _zone_sensor_band(obs: np.ndarray, zone: dict[str, Any], lo: float, hi: float) -> tuple[float, float]:
        lo_idx, hi_idx = zone["lo_idx"], zone["hi_idx"]
        z_lo = float(obs[lo_idx]) if lo_idx is not None else lo
        z_hi = float(obs[hi_idx]) if hi_idx is not None else hi
        if not np.isfinite(z_lo) or not np.isfinite(z_hi) or z_hi <= z_lo:
            return lo, hi
        return z_lo, z_hi

    def _effective_zone_band(
        self,
        obs: np.ndarray,
        zone: dict[str, Any],
        sched_lo: float,
        sched_hi: float,
        comfort_now: bool,
        comfort_soon: bool,
        comfort_margin_k: float | None = None,
    ) -> tuple[float, float]:
        z_lo, z_hi = self._zone_sensor_band(obs, zone, sched_lo, sched_hi)
        if not comfort_now and comfort_soon:
            z_lo = max(z_lo, sched_lo)
            z_hi = min(z_hi, sched_hi)
        if comfort_now or comfort_soon:
            raw_margin = self.cfg.comfort_margin_k if comfort_margin_k is None else max(0.0, comfort_margin_k)
            margin = min(raw_margin, max(0.0, 0.25 * (z_hi - z_lo)))
            z_lo += margin
            z_hi -= margin
        return z_lo, z_hi

    @staticmethod
    def _deadband_error(temp_k: float, lo_k: float, hi_k: float) -> float:
        if temp_k < lo_k:
            return lo_k - temp_k
        if temp_k > hi_k:
            return hi_k - temp_k
        return 0.0

    def _economizer_recirc(self, mean_zone_k: float, oat_k: float | None, u: float, p_norm: float) -> float:
        if u >= 0.0 or oat_k is None or not np.isfinite(oat_k) or oat_k >= mean_zone_k:
            return 1.0
        p_pa = MIN_STATIC_PRESSURE_PA + 0.5 * (p_norm + 1.0) * (STATIC_PRESSURE_MAX_PA - MIN_STATIC_PRESSURE_PA)
        if mean_zone_k - oat_k < self.cfg.econ_margin * ECON_K_PER_PA * p_pa:
            return 1.0
        target_k = SUPPLY_AIR_MIN_K + 0.5 * (u + 1.0) * (SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K)
        if target_k >= mean_zone_k:
            return 1.0
        if target_k <= oat_k:
            return -1.0
        recirc = 1.0 - (mean_zone_k - target_k) / (mean_zone_k - oat_k)
        return float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))

    def _compute_ahu_margin(
        self,
        obs: np.ndarray,
        mean_t: float,
        oat_k: float | None,
        comfort_now: bool,
        ahu_idx: int = 0,
    ) -> float:
        """Hook overridden by `ContextualAdaptivePolicy` (base class keeps fixed `comfort_margin_k`)."""
        return self.cfg.comfort_margin_k

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs = np.asarray(obs, dtype=np.float64)
        sched_lo, sched_hi, comfort_now, comfort_soon = self._effective_schedule_band(obs)

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for idx in self.recirculation_indices:
            continuous[idx] = 1.0

        any_heating = False
        any_reheat = False
        heating_efforts: list[float] = []
        all_shortfalls: list[float] = []

        for i, ctrl in enumerate(self.ahu_controllers):
            zones = ctrl["zones"]
            if not zones:
                continue

            zone_temps = [self._denormalize_zone_temp(obs[z["temp_idx"]]) for z in zones]
            mean_t = float(np.mean(zone_temps))
            oat_k = float(obs[ctrl["oat_idx"]]) if ctrl["oat_idx"] is not None else None
            eff_margin = self._compute_ahu_margin(obs, mean_t, oat_k, comfort_now, ahu_idx=i)

            heat_errs: list[float] = []
            cool_errs: list[float] = []
            reheat_demands: list[float] = []

            for z, t_k in zip(zones, zone_temps):
                z_lo, z_hi = self._effective_zone_band(
                    obs, z, sched_lo, sched_hi, comfort_now, comfort_soon, comfort_margin_k=eff_margin
                )
                err = self._deadband_error(t_k, z_lo, z_hi)
                heat_errs.append(max(0.0, err))
                cool_errs.append(max(0.0, -err))
                all_shortfalls.append(max(0.0, z_lo - t_k))

                if err < 0.0:
                    damper = min(1.0, (-err) / max(0.1, self.cfg.zone_damper_cool_k))
                elif err > 0.0:
                    damper = float(np.clip(
                        (err - self.cfg.heat_damper_thresh_k) / max(0.2, self.cfg.zone_damper_heat_k),
                        0.0, 1.0,
                    ))
                else:
                    damper = 0.0

                reheat_err = (
                    max(0.0, (z_lo + self.cfg.reheat_bias_k) - t_k)
                    if (err > 0.0 or comfort_now or comfort_soon)
                    else 0.0
                )
                reheat = float(np.clip(reheat_err / max(0.1, self.cfg.reheat_full_k), 0.0, 1.0)) if err > -0.1 else 0.0
                reheat_demands.append(reheat)

                if z["damper_idx"] is not None:
                    continuous[z["damper_idx"]] = np.float32(2.0 * damper - 1.0)
                if z["reheat_idx"] is not None:
                    continuous[z["reheat_idx"]] = np.float32(2.0 * reheat - 1.0)

            w = self.cfg.worst_weight
            agg_heat = (1.0 - w) * float(np.mean(heat_errs)) + w * float(np.max(heat_errs))
            agg_cool = (1.0 - w) * float(np.mean(cool_errs)) + w * float(np.max(cool_errs))
            ahu_err = agg_heat if agg_heat >= agg_cool else -agg_cool

            deadband = self.cfg.ahu_on_deadband_k if (comfort_now or comfort_soon) else self.cfg.eco_ahu_on_deadband_k
            st = self._ahu_state[i]

            if abs(ahu_err) <= deadband:
                st["integral"] *= 0.5
                st["prev_error"] = 0.0
                st["u_smooth"] *= 0.5
                st["p_smooth"] = 0.0
                st["active"] = False
                continuous[ctrl["temp_idx"]] = -1.0
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = -1.0
                if ctrl["recirc_idx"] is not None:
                    continuous[ctrl["recirc_idx"]] = 1.0
                discrete[ctrl["run_discrete_idx"]] = 0
                continue

            st["active"] = True
            st["integral"] = float(np.clip(st["integral"] + ahu_err, -self.cfg.integral_limit, self.cfg.integral_limit))
            deriv = ahu_err - st["prev_error"]
            st["prev_error"] = ahu_err

            kp = self.cfg.kp_heat if ahu_err > 0.0 else self.cfg.kp_cool
            u_raw = float(np.clip(kp * ahu_err + self.cfg.ki * st["integral"] + self.cfg.kd * deriv, -1.0, 1.0))

            du = float(np.clip(u_raw - st["u_smooth"], -self.cfg.max_du_per_step, self.cfg.max_du_per_step))
            u_target = st["u_smooth"] + du
            u = float(np.clip((1.0 - self.cfg.u_ema_alpha) * st["u_smooth"] + self.cfg.u_ema_alpha * u_target, -1.0, 1.0))
            st["u_smooth"] = u

            cold_ambient = oat_k is not None and np.isfinite(oat_k) and oat_k < mean_t - 1.0
            if u >= 0.0 and cold_ambient:
                p_frac = float(np.clip(
                    self.cfg.heat_pressure_base
                    + self.cfg.heat_pressure_gain * max(0.0, agg_heat - self.cfg.heat_pressure_thresh_k),
                    0.0, 1.0,
                ))
            else:
                p_frac = float(np.clip(abs(u) * self.cfg.cool_pressure_gain, 0.0, 1.0))

            p_frac = float(np.clip(
                (1.0 - self.cfg.cool_pressure_ema_alpha) * st["p_smooth"] + self.cfg.cool_pressure_ema_alpha * p_frac,
                0.0, 1.0,
            ))
            st["p_smooth"] = p_frac
            p_norm = float(2.0 * p_frac - 1.0)

            continuous[ctrl["temp_idx"]] = np.float32(u)
            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = np.float32(p_norm)
            discrete[ctrl["run_discrete_idx"]] = 1

            if ctrl["recirc_idx"] is not None:
                continuous[ctrl["recirc_idx"]] = np.float32(self._economizer_recirc(mean_t, oat_k, u, p_norm))

            if ahu_err > 0.0:
                any_heating = True
                heating_efforts.append(max(0.0, u))
            if any(r > 0.01 for r in reheat_demands):
                any_reheat = True

        need_water = any_heating or any_reheat
        if self.water_temp_idx is not None:
            if need_water:
                mean_sf = float(np.mean(all_shortfalls)) if all_shortfalls else 0.0
                demand = mean_sf / max(0.5, self.cfg.water_reset_full_k)
                sat = (
                    self.cfg.water_effort_weight
                    * float(np.quantile(heating_efforts, self.cfg.water_effort_quantile))
                    if heating_efforts
                    else 0.0
                )
                continuous[self.water_temp_idx] = np.float32(2.0 * float(np.clip(max(demand, sat), 0.0, 1.0)) - 1.0)
            else:
                continuous[self.water_temp_idx] = -1.0

        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = np.float32(1.0 if need_water else -1.0)
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = 1 if need_water else 0

        return {"continuous_action": continuous, "discrete_action": discrete}


class ContextualAdaptivePolicy(AdaptivePlantPolicy):
    """AdaptivePlantPolicy + 3 simple contextual margin knobs + Pure-NumPy Tree Boosting."""

    name = "contextual_adaptive_boosting"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        base_config: AdaptivePlantConfig | dict[str, Any] | str | Path | None = None,
        contextual_config: SimpleContextConfig | dict[str, Any] | str | Path | None = None,
        tree_model: CompiledTreeModel | str | Path | None = None,
    ) -> None:
        if isinstance(contextual_config, (str, Path)):
            self.ctx = SimpleContextConfig.from_json(contextual_config)
        elif isinstance(contextual_config, dict):
            self.ctx = SimpleContextConfig(**contextual_config)
        elif isinstance(contextual_config, SimpleContextConfig):
            self.ctx = contextual_config
        else:
            self.ctx = SimpleContextConfig()

        if isinstance(tree_model, (str, Path)):
            self.tree_model: CompiledTreeModel | None = CompiledTreeModel.load(tree_model)
        else:
            self.tree_model = tree_model

        self.feature_encoder = (
            ContextualZoneFeatureEncoder(building_meta_data, feature_version=self.tree_model.feature_version)
            if self.tree_model is not None
            else None
        )
        self.prediction_steps = 0
        self.fallback_steps = 0
        super().__init__(building_meta_data, action_spec, config=base_config)

    def reset(self) -> None:
        super().reset()
        self._ahu_load_ema = [0.0 for _ in range(self.n_ahu)]
        self.prediction_steps = 0
        self.fallback_steps = 0
        if getattr(self, "feature_encoder", None) is not None:
            self.feature_encoder.reset()

    def _compute_ahu_margin(
        self,
        obs: np.ndarray,
        mean_t: float,
        oat_k: float | None,
        comfort_now: bool,
        ahu_idx: int = 0,
    ) -> float:
        """Apply contextual margin knobs, optionally gated by per-AHU thermal saturation `load_ema`."""
        margin = self.cfg.comfort_margin_k
        if oat_k is not None and np.isfinite(oat_k):
            delta = oat_k - mean_t
            cold_s = float(np.clip((-delta - 10.0) / 12.0, 0.0, 1.0))
            hot_s = float(np.clip((delta - 4.0) / 8.0, 0.0, 1.0))
            load_scale = 1.0
            if self.ctx.load_gate_threshold > 0.0:
                load = self._ahu_load_ema[ahu_idx] if ahu_idx < len(self._ahu_load_ema) else 0.0
                load_scale = float(np.clip((load - self.ctx.load_gate_threshold) / max(0.1, 1.0 - self.ctx.load_gate_threshold), 0.0, 1.0))
            margin += load_scale * (cold_s * self.ctx.cold_margin_delta_k + hot_s * self.ctx.hot_margin_delta_k)

        if comfort_now and self.num_occupants_idx is not None:
            if decode_occupant_count(float(obs[self.num_occupants_idx])) < 0.5:
                margin *= self.ctx.occ_empty_margin_scale
        return float(np.clip(margin, 0.0, 1.0))

    def _zone_cold_heat_gates(self, obs: np.ndarray) -> np.ndarray:
        """Per-zone smooth gate in [0, 1] active ONLY under deep-cold heating (e.g. Fairbanks stress)."""
        assert self.feature_encoder is not None
        zone_to_gate: dict[str, float] = {}
        for i, ctrl in enumerate(self.ahu_controllers):
            zones = ctrl["zones"]
            if not zones:
                continue
            mean_t = float(np.mean([self._denormalize_zone_temp(obs[z["temp_idx"]]) for z in zones]))
            oat_k = float(obs[ctrl["oat_idx"]]) if ctrl["oat_idx"] is not None else None
            if oat_k is None or not np.isfinite(oat_k):
                gate = 0.0
            else:
                cold_deep = float(np.clip(((mean_t - oat_k) - 18.0) / 12.0, 0.0, 1.0))
                u_heat = max(0.0, float(self._ahu_state[i]["u_smooth"]))
                heat_load = float(np.clip((u_heat - 0.30) / 0.40, 0.0, 1.0))
                gate = cold_deep * heat_load
            for z in zones:
                zone_to_gate[z["vav_id"]] = gate
        return np.array([zone_to_gate.get(z, 0.0) for z in self.feature_encoder.zones], dtype=np.float64)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        action = super().get_action(obs)
        # Update slow per-AHU load EMA (~100 min window at 5-min steps) after plant control step.
        for i in range(self.n_ahu):
            u_mag = abs(float(self._ahu_state[i]["u_smooth"])) if self._ahu_state[i]["active"] else 0.0
            self._ahu_load_ema[i] = 0.95 * self._ahu_load_ema[i] + 0.05 * u_mag

        if self.tree_model is None or self.feature_encoder is None or self.ctx.boosting_mode == "none":
            return action
        if self.ctx.boosting_mode == "residual" and self.ctx.residual_alpha == 0.0:
            return action
        if self.ctx.boosting_mode == "cold_gated" and self.ctx.cold_boost_alpha == 0.0:
            return action

        continuous = action["continuous_action"].copy()
        try:
            feats = self.feature_encoder.transform_step(obs)
            idx = self.feature_encoder.action_indices
            if self.ctx.boosting_mode == "direct":
                continuous[idx] = self.tree_model.predict(feats).astype(np.float32)
            elif self.ctx.boosting_mode == "residual":
                delta = self.tree_model.predict_delta(
                    feats,
                    alpha=self.ctx.residual_alpha,
                    max_delta=self.ctx.residual_max_delta,
                )
                continuous[idx] = np.clip(continuous[idx] + delta.astype(np.float32), -1.0, 1.0)
            elif self.ctx.boosting_mode == "cold_gated":
                gates = self._zone_cold_heat_gates(np.asarray(obs, dtype=np.float64))
                blend = np.clip(self.ctx.cold_boost_alpha * gates, 0.0, 1.0)[:, None]
                if np.any(blend > 0.0):
                    tree_pred = self.tree_model.predict(feats)
                    base_zone = continuous[idx].astype(np.float64)
                    continuous[idx] = np.clip((1.0 - blend) * base_zone + blend * tree_pred, -1.0, 1.0).astype(np.float32)
            else:
                raise ValueError(f"Unknown boosting_mode: {self.ctx.boosting_mode}")
            self.prediction_steps += 1
        except (ValueError, FloatingPointError):
            self.fallback_steps += 1

        return {"continuous_action": np.clip(continuous, -1.0, 1.0), "discrete_action": action["discrete_action"]}


# === Training & Validation Helpers (stripped from submission notebook 14) ===

FORBIDDEN_TRAIN_BUILDINGS = frozenset({"building_train_7", "building_train_8"})

DEFAULT_TRAIN_PANEL: tuple[tuple[str, str], ...] = (
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "phoenix_5"),
    ("building_train_2", "phoenix_6"),
    ("building_train_2", "singapore_1"),
    ("building_train_4", "fairbanks_4"),
    ("building_train_4", "denver_2"),
    ("building_train_5", "atlanta_6"),
    ("building_train_5", "singapore_4"),
)

HOLDOUT_10_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_7", "atlanta_8"),
    ("building_train_7", "denver_5"),
    ("building_train_7", "fairbanks_7"),
    ("building_train_7", "phoenix_3"),
    ("building_train_7", "singapore_6"),
    ("building_train_8", "atlanta_1"),
    ("building_train_8", "denver_6"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_8", "phoenix_4"),
    ("building_train_8", "singapore_7"),
)


def assert_no_holdout_leakage(scenarios: list[tuple[str, str]] | tuple[tuple[str, str], ...]) -> None:
    leaked = [pair for pair in scenarios if pair[0] in FORBIDDEN_TRAIN_BUILDINGS]
    if leaked:
        raise ValueError(f"Holdout leakage detected in training scenarios: {leaked}")


def compute_reward_sample_weights(
    step_rewards: np.ndarray,
    *,
    temperature: float = 0.05,
    min_weight: float = 0.20,
    max_weight: float = 3.0,
) -> np.ndarray:
    """Weight low-regret timesteps higher (`exp((r - median) / temperature)`), mean = 1."""
    rewards = np.asarray(step_rewards, dtype=np.float64)
    if rewards.ndim != 1 or len(rewards) == 0 or not np.isfinite(rewards).all():
        raise ValueError("Invalid step_rewards array")
    centered = rewards - float(np.median(rewards))
    raw = np.exp(np.clip(centered / float(temperature), -10.0, 10.0))
    return np.clip(raw / max(float(np.mean(raw)), 1e-12), min_weight, max_weight).astype(np.float32)


def _compile_sklearn_hgb(estimator: Any, n_features: int) -> dict[str, Any]:
    base_score = float(np.asarray(estimator._baseline_prediction, dtype=np.float64).ravel()[0])
    roots, feat_parts, thresh_parts, left_parts, right_parts, val_parts = [], [], [], [], [], []
    offset = 0
    max_depth = 0
    for iter_preds in estimator._predictors:
        nodes = iter_preds[0].nodes
        n_nodes = len(nodes)
        roots.append(offset)
        is_leaf = nodes["is_leaf"].astype(bool)
        global_ids = np.arange(n_nodes, dtype=np.int32) + offset
        feat = np.where(is_leaf, 0, nodes["feature_idx"].astype(np.int32))
        thresh = np.where(is_leaf, 0.0, nodes["num_threshold"].astype(np.float64))
        left = np.where(is_leaf, global_ids, nodes["left"].astype(np.int32) + offset)
        right = np.where(is_leaf, global_ids, nodes["right"].astype(np.int32) + offset)
        val = np.where(is_leaf, nodes["value"].astype(np.float64), 0.0)
        if "depth" in nodes.dtype.names and n_nodes > 0:
            depth = int(nodes["depth"].max())
        else:
            depths = np.zeros(n_nodes, dtype=np.int32)
            stack = [0]
            while stack:
                u = stack.pop()
                if not is_leaf[u]:
                    l_c, r_c = int(nodes["left"][u]), int(nodes["right"][u])
                    depths[l_c] = depths[r_c] = depths[u] + 1
                    stack.extend((l_c, r_c))
            depth = int(depths.max()) if n_nodes > 0 else 0
        max_depth = max(max_depth, depth)
        if n_nodes > 0 and (feat.min() < 0 or feat.max() >= n_features):
            raise ValueError("Compiled feature_idx out of bounds")
        feat_parts.append(feat)
        thresh_parts.append(thresh)
        left_parts.append(left)
        right_parts.append(right)
        val_parts.append(val)
        offset += n_nodes
    return {
        "base_score": base_score,
        "max_depth": max_depth,
        "roots": np.asarray(roots, dtype=np.int32),
        "feature_idx": np.concatenate(feat_parts) if offset else np.empty(0, dtype=np.int32),
        "threshold": np.concatenate(thresh_parts) if offset else np.empty(0, dtype=np.float64),
        "left": np.concatenate(left_parts) if offset else np.empty(0, dtype=np.int32),
        "right": np.concatenate(right_parts) if offset else np.empty(0, dtype=np.int32),
        "value": np.concatenate(val_parts) if offset else np.empty(0, dtype=np.float64),
    }


def _compile_lightgbm(estimator: Any, n_features: int) -> dict[str, Any]:
    dump = estimator.booster_.dump_model()
    roots, feat_list, thresh_list, left_list, right_list, val_list = [], [], [], [], [], []
    max_depth = 0

    def _add(node: dict[str, Any], depth: int) -> int:
        nonlocal max_depth
        max_depth = max(max_depth, depth)
        idx = len(val_list)
        feat_list.append(0)
        thresh_list.append(0.0)
        left_list.append(idx)
        right_list.append(idx)
        val_list.append(0.0)
        if "leaf_value" in node:
            val_list[idx] = float(node["leaf_value"])
            return idx
        f_idx = int(node["split_feature"])
        if not 0 <= f_idx < n_features:
            raise ValueError(f"LightGBM split_feature out of bounds: {f_idx}")
        feat_list[idx] = f_idx
        thresh_list[idx] = float(node["threshold"])
        left_list[idx] = _add(node["left_child"], depth + 1)
        right_list[idx] = _add(node["right_child"], depth + 1)
        return idx

    for info in dump.get("tree_info", []):
        roots.append(_add(info["tree_structure"], 0))
    return {
        "base_score": 0.0,
        "max_depth": max_depth,
        "roots": np.asarray(roots, dtype=np.int32),
        "feature_idx": np.asarray(feat_list, dtype=np.int32),
        "threshold": np.asarray(thresh_list, dtype=np.float64),
        "left": np.asarray(left_list, dtype=np.int32),
        "right": np.asarray(right_list, dtype=np.int32),
        "value": np.asarray(val_list, dtype=np.float64),
    }


def feature_split_counts(forest: dict[str, Any], feature_names: tuple[str, ...]) -> dict[str, int]:
    """Count internal tree splits per feature (for interpretability charts in the report)."""
    n_nodes = len(forest["value"])
    if n_nodes == 0:
        return {name: 0 for name in feature_names}
    ids = np.arange(n_nodes, dtype=np.int32)
    is_internal = (forest["left"] != ids) | (forest["right"] != ids)
    counts = np.bincount(forest["feature_idx"][is_internal], minlength=len(feature_names))
    return {name: int(counts[i]) for i, name in enumerate(feature_names)}


def fit_tree_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    feature_version: str = "zone-v3-ctx",
    backend: str = "hist_gbm",
    mode: str = "direct",
    target_scale: float = 1.0,
    max_iter: int = 120,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 15,
    max_depth: int = 4,
    min_samples_leaf: int = 500,
    l2_regularization: float = 20.0,
    random_state: int = 42,
) -> tuple[CompiledTreeModel, dict[str, Any]]:
    """Train regularized shallow 2-output GBDT (`hist_gbm` or `lightgbm`) and compile to pure NumPy."""
    fnames = CONTEXTUAL_FEATURE_SETS[feature_version]
    x_arr = np.asarray(x_train, dtype=np.float32)
    y_arr = np.clip(np.asarray(y_train, dtype=np.float32), -1.0, 1.0)
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)

    estimators, forests = [], []
    if backend == "hist_gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor

        for t_idx in range(2):
            est = HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=learning_rate,
                max_iter=max_iter,
                max_leaf_nodes=max_leaf_nodes,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                l2_regularization=l2_regularization,
                early_stopping=False,
                random_state=random_state + t_idx,
            )
            est.fit(x_arr, y_arr[:, t_idx], sample_weight=sw)
            estimators.append(est)
            forests.append(_compile_sklearn_hgb(est, len(fnames)))
    elif backend == "lightgbm":
        import lightgbm as lgb

        for t_idx in range(2):
            est = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=max_iter,
                learning_rate=learning_rate,
                num_leaves=max_leaf_nodes,
                max_depth=max_depth,
                min_child_samples=min_samples_leaf,
                reg_lambda=l2_regularization,
                random_state=random_state + t_idx,
                n_jobs=-1,
                verbose=-1,
            )
            est.fit(x_arr, y_arr[:, t_idx], sample_weight=sw)
            estimators.append(est)
            forests.append(_compile_lightgbm(est, len(fnames)))
    else:
        raise ValueError(f"Unsupported backend {backend!r}")

    model = CompiledTreeModel(
        feature_version=feature_version,
        forests=(forests[0], forests[1]),
        backend=backend,
        mode=mode,
        target_scale=target_scale,
    )
    probe = x_arr[: min(1024, len(x_arr))]
    ref = np.column_stack([np.clip(e.predict(probe), -1.0, 1.0) for e in estimators])
    comp = model.predict(probe.astype(np.float64))
    max_diff = float(np.max(np.abs(comp - ref)))
    if not np.allclose(comp, ref, rtol=1e-4, atol=1e-4):
        raise RuntimeError(f"Compiled forest diverged (max_abs_diff={max_diff:.6g})")
    info = {
        **model.summary(),
        "compiled_max_abs_diff": max_diff,
        "split_counts": {TARGET_FIELDS[i]: feature_split_counts(forests[i], fnames) for i in range(2)},
    }
    return model, info


def evaluate_development_gate(
    candidate_scores: dict[str, float],
    reference_scores: dict[str, float],
    *,
    min_relative_improvement: float = 0.01,
    min_wins: int = 7,
    max_relative_regression: float = 0.08,
) -> dict[str, Any]:
    """Paired holdout gate comparing candidate against reference (`AdaptivePlantPolicy` 0.01984)."""
    keys = sorted(set(candidate_scores) & set(reference_scores))
    if not keys:
        raise ValueError("No overlapping scenarios")
    cand = np.array([candidate_scores[k] for k in keys], dtype=np.float64)
    ref = np.array([reference_scores[k] for k in keys], dtype=np.float64)
    deltas = cand - ref
    rel_deltas = deltas / np.maximum(ref, 1e-12)
    mean_cand, mean_ref = float(np.mean(cand)), float(np.mean(ref))
    rel_imp = (mean_ref - mean_cand) / max(mean_ref, 1e-12)
    wins = int(np.sum(cand < ref))
    worst_rel_reg = float(np.max(rel_deltas))
    loo = [float(np.mean(np.delete(deltas, i))) for i in range(len(keys))] if len(keys) > 1 else [mean_cand - mean_ref]
    worst_loo = float(max(loo))
    passes = (
        rel_imp >= min_relative_improvement
        and wins >= min(min_wins, len(keys))
        and worst_rel_reg <= max_relative_regression
        and worst_loo < 0.0
    )
    return {
        "scenario_count": len(keys),
        "mean_candidate": mean_cand,
        "mean_reference": mean_ref,
        "mean_delta": mean_cand - mean_ref,
        "relative_improvement": rel_imp,
        "wins": wins,
        "worst_relative_regression": worst_rel_reg,
        "worst_leave_one_out_mean_delta": worst_loo,
        "passes_gate": bool(passes),
    }
