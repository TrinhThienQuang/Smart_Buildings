"""Configurable plant-layer HVAC controller, coordinate search, and evaluation.

Keeps all baseline files untouched while exposing clean, interpretable plant
parameters that compose with learned zone controllers (Ridge, MLP, Boosting)
both locally and in standalone pure-NumPy Kaggle submissions.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from smart_buildings.baselines.pid_plus import (
    PIDWaterResetPolicy,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
)
try:
    from smart_buildings.learning.zone_baseline import RidgeModel, ZoneFeatureEncoder
except ModuleNotFoundError:  # pragma: no cover - standalone Kaggle snapshot fallback
    from zone_baseline import RidgeModel, ZoneFeatureEncoder  # type: ignore[no-redef]

TRAIN_BUILDINGS = frozenset({
    "building_train_1",
    "building_train_2",
    "building_train_4",
    "building_train_5",
})
HOLDOUT_BUILDINGS = frozenset({
    "building_train_7",
    "building_train_8",
})

VALID_OCCUPANCY_MODES = ("off", "relax", "relax_precond")

# Representative 5-scenario subset spanning all 4 train buildings and 5 climates.
DEFAULT_TUNE_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_1", "fairbanks_1"),
    ("building_train_2", "phoenix_6"),
    ("building_train_4", "atlanta_5"),
    ("building_train_5", "denver_3"),
    ("building_train_5", "singapore_4"),
)

# Standard 10 unseen-building holdout scenarios from configs/local_cv_splits.yaml.
DEFAULT_EVAL_SCENARIOS: tuple[tuple[str, str], ...] = (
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

DEFAULT_SMOKE_TUNE_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_1", "fairbanks_1"),
    ("building_train_2", "phoenix_6"),
)

DEFAULT_SMOKE_EVAL_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_7", "fairbanks_7"),
    ("building_train_8", "phoenix_4"),
)

DEFAULT_SEARCH_SPACE: dict[str, tuple[Any, ...]] = {
    "use_sensor_econ_low": (False, True),
    "fan_pressure_exponent": (1.0, 1.25, 1.5),
    "heating_only_pump": (False, True),
    "kp": (0.35, 0.5, 0.7),
    "ki": (0.01, 0.02, 0.04),
    "occupancy_mode": ("off", "relax", "relax_precond"),
}


class PlantConfig:
    """Interpretable plant-layer configuration on top of PIDWaterResetPolicy."""

    FIELD_NAMES: tuple[str, ...] = (
        "use_sensor_band",
        "use_worst_zone",
        "use_sensor_econ_low",
        "fan_pressure_exponent",
        "kp",
        "ki",
        "kd",
        "heating_only_pump",
        "occupancy_mode",
        "unoccupied_band_margin_k",
    )

    def __init__(
        self,
        *,
        use_sensor_band: bool = False,
        use_worst_zone: bool = False,
        use_sensor_econ_low: bool = False,
        fan_pressure_exponent: float = 1.0,
        kp: float = 0.5,
        ki: float = 0.02,
        kd: float = 0.1,
        heating_only_pump: bool = False,
        occupancy_mode: str = "off",
        unoccupied_band_margin_k: float = 2.0,
    ) -> None:
        for flag_name, val in (
            ("use_sensor_band", use_sensor_band),
            ("use_worst_zone", use_worst_zone),
            ("use_sensor_econ_low", use_sensor_econ_low),
            ("heating_only_pump", heating_only_pump),
        ):
            if not isinstance(val, bool):
                raise ValueError(f"{flag_name} must be a bool, got {val!r}")
            object.__setattr__(self, flag_name, val)

        for num_name, raw_val in (
            ("fan_pressure_exponent", fan_pressure_exponent),
            ("kp", kp),
            ("ki", ki),
            ("kd", kd),
            ("unoccupied_band_margin_k", unoccupied_band_margin_k),
        ):
            num_val = float(raw_val)
            if not np.isfinite(num_val):
                raise ValueError(f"{num_name} must be finite, got {raw_val!r}")
            object.__setattr__(self, num_name, num_val)

        if occupancy_mode not in VALID_OCCUPANCY_MODES:
            raise ValueError(
                f"occupancy_mode must be one of {VALID_OCCUPANCY_MODES}, "
                f"got {occupancy_mode!r}"
            )
        object.__setattr__(self, "occupancy_mode", str(occupancy_mode))

        if self.fan_pressure_exponent <= 0.0:
            raise ValueError("fan_pressure_exponent must be positive")
        if self.kp < 0.0 or self.ki < 0.0 or self.kd < 0.0:
            raise ValueError("PID gains kp, ki, kd must be non-negative")
        if self.unoccupied_band_margin_k < 0.0:
            raise ValueError("unoccupied_band_margin_k must be non-negative")

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"PlantConfig is immutable; cannot set {name!r}")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PlantConfig):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={getattr(self, k)!r}" for k in self.FIELD_NAMES)
        return f"PlantConfig({items})"

    def with_updates(self, **updates: Any) -> "PlantConfig":
        data = self.to_dict()
        data.update(updates)
        return PlantConfig.from_mapping(data)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.FIELD_NAMES}

    def config_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "PlantConfig":
        payload = dict(data.get("plant_config", data))
        allowed = set(cls.FIELD_NAMES)
        unknown = sorted(set(payload.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown PlantConfig fields: {unknown}")
        return cls(**payload)

    @classmethod
    def load(cls, path: str | Path) -> "PlantConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON object in {path}")
        return cls.from_mapping(raw)

    def save(self, path: str | Path, *, metadata: Mapping[str, Any] | None = None) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": 1,
            "config_hash": self.config_hash(),
            "plant_config": self.to_dict(),
        }
        if metadata:
            payload["metadata"] = dict(metadata)
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


PLANT_PRESETS: dict[str, PlantConfig] = {
    "baseline": PlantConfig(),
    "sensor_band": PlantConfig(
        use_sensor_band=True,
    ),
    "sensor_band_worst_zone": PlantConfig(
        use_sensor_band=True,
        use_worst_zone=True,
    ),
    "soft_fan_econ": PlantConfig(
        use_sensor_band=True,
        use_worst_zone=True,
        use_sensor_econ_low=True,
        fan_pressure_exponent=1.5,
    ),
    "occupancy_aware": PlantConfig(
        use_sensor_band=True,
        use_worst_zone=True,
        use_sensor_econ_low=True,
        fan_pressure_exponent=1.5,
        occupancy_mode="relax_precond",
    ),
}


def resolve_plant_config(
    spec: PlantConfig | Mapping[str, Any] | str | Path | None = None,
) -> PlantConfig:
    """Resolve a PlantConfig from an instance, preset name, JSON file, or dict."""
    if spec is None:
        return PLANT_PRESETS["baseline"]
    if isinstance(spec, PlantConfig):
        return spec
    if isinstance(spec, Mapping):
        return PlantConfig.from_mapping(spec)
    if isinstance(spec, Path):
        return PlantConfig.load(spec)
    if isinstance(spec, str):
        if spec in PLANT_PRESETS:
            return PLANT_PRESETS[spec]
        candidate_path = Path(spec)
        if candidate_path.is_file():
            return PlantConfig.load(candidate_path)
        raise ValueError(
            f"Unknown plant preset or missing config file: {spec!r}. "
            f"Available presets: {sorted(PLANT_PRESETS)}"
        )
    raise TypeError(f"Unsupported plant_config specification: {type(spec).__name__}")


class ConfigurablePlantPolicy(PIDWaterResetPolicy):
    """Parameterized plant controller; bit-identical to PIDWaterResetPolicy at defaults."""

    # Standard simulator occupancy normalization constant when shifted occupancy is active.
    _SHIFTED_OCC_CONST = 125.0

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        plant_config: PlantConfig | Mapping[str, Any] | str | Path | None = None,
    ) -> None:
        cfg = resolve_plant_config(plant_config)
        self.plant_config = cfg
        self.USE_SENSOR_BAND = cfg.use_sensor_band
        self.USE_WORST_ZONE = cfg.use_worst_zone

        names = list(building_meta_data["observation_field_names"])
        self._num_occ_idx = names.index("num_occupants") if "num_occupants" in names else None
        self._comfort_soon_idx = (
            names.index("comfort_mode_soon") if "comfort_mode_soon" in names else None
        )
        self._occ_shifted = False

        super().__init__(
            building_meta_data,
            action_spec,
            kp=cfg.kp,
            ki=cfg.ki,
            kd=cfg.kd,
        )

    @property
    def name(self) -> str:
        return "configurable_plant"

    def reset(self) -> None:
        super().reset()
        self._water_integral = 0.0
        self._occ_shifted = False
        self._last_efforts = []

    def _is_unoccupied(self, obs: np.ndarray) -> bool:
        if self._num_occ_idx is None:
            return False
        val = float(obs[self._num_occ_idx])
        if not np.isfinite(val):
            return False
        if val < -1e-6:
            self._occ_shifted = True
            zero_threshold = -(self._SHIFTED_OCC_CONST - 0.5) / (self._SHIFTED_OCC_CONST + 1.0)
            return val <= zero_threshold
        if self._occ_shifted:
            return False
        return val <= 0.5

    def _is_comfort_soon(self, obs: np.ndarray) -> bool:
        if self._comfort_soon_idx is None:
            return False
        val = float(obs[self._comfort_soon_idx])
        return bool(np.isfinite(val) and val > 0.5)

    def _raw_zone_band(
        self, obs: np.ndarray, vav_id: str, low: float, high: float
    ) -> tuple[float, float]:
        if not self.plant_config.use_sensor_band:
            return low, high
        idx = self._sensor_band_indices.get(vav_id)
        if idx is None:
            return low, high
        lo_idx, hi_idx = idx
        lo = float(obs[lo_idx]) if lo_idx is not None else low
        hi = float(obs[hi_idx]) if hi_idx is not None else high
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return low, high
        return lo, hi

    def _zone_band(
        self, obs: np.ndarray, vav_id: str, low: float, high: float
    ) -> tuple[float, float]:
        lo, hi = self._raw_zone_band(obs, vav_id, low, high)
        mode = self.plant_config.occupancy_mode
        if mode == "off":
            return lo, hi

        unoccupied = self._is_unoccupied(obs)
        comfort_soon = self._is_comfort_soon(obs)

        if mode == "relax_precond" and comfort_soon:
            c_lo, c_hi = float(self.comfort_temp_window[0]), float(self.comfort_temp_window[1])
            if np.isfinite(c_lo) and np.isfinite(c_hi) and c_hi > c_lo:
                cand_lo = max(lo, c_lo)
                cand_hi = min(hi, c_hi)
                if cand_hi > cand_lo:
                    return cand_lo, cand_hi
            return lo, hi

        if unoccupied and not comfort_soon:
            margin = self.plant_config.unoccupied_band_margin_k
            return lo - margin, hi + margin

        return lo, hi

    def _ahu_effective_band(
        self, obs: np.ndarray, ctrl: Mapping[str, Any], low: float, high: float
    ) -> tuple[float, float]:
        if not self.plant_config.use_sensor_band and self.plant_config.occupancy_mode == "off":
            return low, high
        zones = ctrl.get("zones", ())
        if not zones:
            return low, high
        bands = [self._zone_band(obs, vav_id, low, high) for vav_id, _, _ in zones]
        eff_low = float(np.mean([b[0] for b in bands]))
        eff_high = float(np.mean([b[1] for b in bands]))
        if not np.isfinite(eff_low) or not np.isfinite(eff_high) or eff_high <= eff_low:
            return low, high
        return eff_low, eff_high

    def _ahu_error(self, obs: np.ndarray, ctrl: Mapping[str, Any], low: float, high: float) -> float:
        if self.plant_config.use_worst_zone:
            return self._worst_zone_error(obs, ctrl, low, high)
        temps = [self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]]
        eff_low, eff_high = self._ahu_effective_band(obs, ctrl, low, high)
        return self._deadband_error(float(np.mean(temps)), eff_low, eff_high)

    def _commanded_pressure(self, u: float) -> float:
        exp = self.plant_config.fan_pressure_exponent
        effort = abs(u) if exp == 1.0 else (abs(u) ** exp)
        return float(np.clip(2.0 * effort - 1.0, -1.0, 1.0))

    def _recirculation(
        self, obs: np.ndarray, ctrl: Mapping[str, Any], u: float, low: float, high: float
    ) -> float:
        eff_low = low
        if self.plant_config.use_sensor_econ_low:
            zones = ctrl.get("zones", ())
            if zones:
                eff_low = max(
                    self._zone_band(obs, vav_id, low, high)[0] for vav_id, _, _ in zones
                )
        return super()._recirculation(obs, ctrl, u, eff_low, high)

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        hour, day = self._get_hour_and_day(obs)
        is_weekday = day < 5
        is_work_hour = self.morning_start_hour <= hour < self.evening_start_hour
        if is_weekday and is_work_hour:
            low_temp, high_temp = self.comfort_temp_window
        else:
            low_temp, high_temp = self.eco_temp_window

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        any_heating = False
        any_active = False
        self._last_efforts = []

        for idx in self.recirculation_indices:
            continuous[idx] = 1.0

        for i, ctrl in enumerate(self.ahu_controllers):
            if not ctrl["zone_obs_indices"]:
                continue

            self._command_zones(continuous, ctrl["zones"], obs, low_temp, high_temp)
            error = self._ahu_error(obs, ctrl, low_temp, high_temp)

            state = self.pid_state[i]
            if error == 0.0:
                state["integral"] *= 0.5
                state["prev_error"] = 0.0
                continuous[ctrl["temp_idx"]] = -1.0
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = -1.0
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = 1.0
                discrete[ctrl["run_discrete_idx"]] = 0
                continue

            state["integral"] = float(
                np.clip(
                    state["integral"] + error, -self.integral_limit, self.integral_limit
                )
            )
            derivative = error - state["prev_error"]
            state["prev_error"] = error

            u = float(
                np.clip(
                    self.kp * error + self.ki * state["integral"] + self.kd * derivative,
                    -1.0,
                    1.0,
                )
            )

            continuous[ctrl["temp_idx"]] = u
            self._last_efforts.append(u)
            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = self._commanded_pressure(u)
            discrete[ctrl["run_discrete_idx"]] = 1

            if ctrl.get("recirc_idx") is not None:
                continuous[ctrl["recirc_idx"]] = self._recirculation(
                    obs, ctrl, u, low_temp, high_temp
                )

            any_active = True
            if error > 0:
                any_heating = True

        pump_active = any_heating if self.plant_config.heating_only_pump else any_active
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = 1.0 if any_heating else -1.0
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = 1.0 if pump_active else -1.0
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = 1 if pump_active else 0

        if self.water_temp_idx is not None:
            shortfall = self._heating_shortfall(obs, low_temp, high_temp)
            if shortfall > self.RESET_DEADBAND_K:
                self._water_integral += self.RESET_INTEGRAL_GAIN * (
                    shortfall - self.RESET_DEADBAND_K
                )
            else:
                self._water_integral *= self.RESET_INTEGRAL_DECAY
            self._water_integral = float(np.clip(self._water_integral, 0.0, 1.0))

            if continuous[self.water_temp_idx] > 0.0:
                frac = self._water_fraction(shortfall)
                continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)

        return {"continuous_action": continuous, "discrete_action": discrete}


class HybridZonePlantPolicy:
    """Combines ConfigurablePlantPolicy with a learned per-zone damper/reheat model."""

    name = "hybrid_zone_plant"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        *,
        model_path: str | Path | None = None,
        zone_model: RidgeModel | None = None,
        zone_predictor: Callable[[np.ndarray], np.ndarray] | None = None,
        plant_config: PlantConfig | Mapping[str, Any] | str | Path | None = None,
        policy_name: str | None = None,
    ) -> None:
        self.plant = ConfigurablePlantPolicy(
            building_meta_data, action_spec, plant_config=plant_config
        )
        self.plant_config = self.plant.plant_config
        if policy_name:
            self.name = policy_name

        self.encoder: ZoneFeatureEncoder | None = None
        self.model: RidgeModel | None = None
        self._zone_predictor = zone_predictor

        if zone_predictor is not None:
            self.encoder = ZoneFeatureEncoder(building_meta_data)
        elif zone_model is not None:
            self.model = zone_model
            self.encoder = ZoneFeatureEncoder(
                building_meta_data,
                feature_version=getattr(self.model, "feature_version", "zone-v1"),
            )
        elif model_path is not None:
            self.model = RidgeModel.load(model_path)
            self.encoder = ZoneFeatureEncoder(
                building_meta_data,
                feature_version=self.model.feature_version,
            )

        self.prediction_steps = 0
        self.fallback_steps = 0

    def reset(self) -> None:
        self.plant.reset()
        if self.encoder is not None:
            self.encoder.reset()
        self.prediction_steps = 0
        self.fallback_steps = 0

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        baseline = self.plant.get_action(obs)
        if self.encoder is None or (self.model is None and self._zone_predictor is None):
            return baseline

        try:
            if self._zone_predictor is not None:
                prediction = np.asarray(self._zone_predictor(np.asarray(obs)), dtype=np.float64)
                expected_shape = (len(self.encoder.zones), 2)
                if prediction.shape != expected_shape or not np.isfinite(prediction).all():
                    raise ValueError("Invalid custom zone prediction")
                prediction = np.clip(prediction, -1.0, 1.0)
            else:
                features = self.encoder.transform_step(obs)
                prediction = self.model.predict(features)
        except (ValueError, FloatingPointError):
            self.fallback_steps += 1
            return baseline

        continuous = np.asarray(baseline["continuous_action"], dtype=np.float32).copy()
        continuous[self.encoder.action_indices] = prediction.astype(np.float32)
        self.prediction_steps += 1
        return {
            "continuous_action": continuous,
            "discrete_action": np.asarray(baseline["discrete_action"], dtype=np.int32).copy(),
        }


# === END EMBEDDABLE CONTROLLER CORE ===
# ---------------------------------------------------------------------------
# Closed-loop simulation helpers, coordinate search, and evaluation runners
# ---------------------------------------------------------------------------


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _validate_scenarios(
    scenarios: Sequence[Sequence[str]],
    *,
    allowed_buildings: frozenset[str] | None = None,
    context: str = "evaluation",
) -> list[tuple[str, str]]:
    if not scenarios:
        raise ValueError(f"No scenarios provided for {context}")
    normalized: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in scenarios:
        if len(entry) != 2:
            raise ValueError(f"Expected (building, weather) pair, got {entry!r}")
        building, weather = str(entry[0]), str(entry[1])
        if (
            not building
            or not weather
            or any(sep in weather for sep in ("/", "\\", ":"))
            or weather in {".", ".."}
        ):
            raise ValueError(f"Invalid scenario pair: {(building, weather)!r}")
        if allowed_buildings is not None and building not in allowed_buildings:
            raise ValueError(
                f"{context} forbids building {building!r}; "
                f"allowed buildings: {sorted(allowed_buildings)}"
            )
        pair = (building, weather)
        if pair in seen:
            raise ValueError(f"Duplicate scenario pair: {pair!r}")
        seen.add(pair)
        normalized.append(pair)
    return normalized


def _resolve_scenario_dir(source_root: Path, building: str, weather: str) -> Path:
    building_root = (source_root / "smart_buildings/training_scenarios" / building).resolve()
    scenario_dir = (building_root / weather).resolve()
    if not scenario_dir.is_relative_to(building_root) or not (scenario_dir / "config.gin").is_file():
        raise FileNotFoundError(f"Missing scenario config.gin under {scenario_dir}")
    return scenario_dir


def _extract_reward_metrics(summary: Mapping[str, Any], steps: int) -> dict[str, float]:
    total_reward = float(summary["total_reward"])
    if not np.isfinite(total_reward):
        raise ValueError("Nonfinite simulator total_reward")
    w_prod = float(summary.get("productivity_weight", 0.6))
    w_energy = float(summary.get("energy_weight", 0.2))
    w_carbon = float(summary.get("carbon_weight", 0.2))

    raw_prod = float(summary.get("total_normalized_productivity_regret", 0.0))
    raw_energy = float(summary.get("total_normalized_energy_cost", 0.0))
    raw_carbon = float(summary.get("total_normalized_carbon_emission", 0.0))

    comfort_regret = abs(raw_prod) / steps
    energy_cost = raw_energy / steps
    carbon_emission = raw_carbon / steps

    return {
        "total_reward": total_reward,
        "mean_reward": total_reward / steps,
        "score": abs(total_reward / steps),
        "comfort_regret": comfort_regret,
        "energy_cost": energy_cost,
        "carbon_emission": carbon_emission,
        "weighted_comfort_penalty": w_prod * comfort_regret,
        "weighted_energy_penalty": w_energy * energy_cost,
        "weighted_carbon_penalty": w_carbon * carbon_emission,
    }


EpisodeSimulatorFn = Callable[
    [Path, str, str, str, PlantConfig, Path | None, int, int], dict[str, Any]
]


def _default_episode_simulator(
    episode_work_dir: Path,
    building: str,
    weather: str,
    policy_label: str,
    plant_config: PlantConfig,
    model_path: Path | None,
    steps: int,
    seed: int,
    *,
    source_root: Path,
) -> dict[str, Any]:
    from smart_buildings import evaluate

    scenario_dir = _resolve_scenario_dir(source_root, building, weather)
    instances: list[HybridZonePlantPolicy] = []

    class _PolicyFactory(HybridZonePlantPolicy):
        def __init__(self, metadata: Mapping[str, Any], action_spec: Any) -> None:
            super().__init__(
                metadata,
                action_spec,
                model_path=model_path,
                plant_config=plant_config,
                policy_name=policy_label,
            )
            instances.append(self)

    random.seed(seed)
    np.random.seed(seed)
    summary = evaluate.evaluate_policy_for_config(
        scenario_results_dir=episode_work_dir / building / weather,
        input_dir=scenario_dir,
        policy_key=policy_label,
        policy_class=_PolicyFactory,
        num_steps=steps,
    )
    if int(summary["total_steps"]) != steps:
        raise ValueError(
            f"Incomplete simulator episode for {building}/{weather}: "
            f"expected {steps}, got {summary['total_steps']}"
        )
    metrics = _extract_reward_metrics(summary, steps)
    inst = instances[-1] if instances else None
    metrics["prediction_steps"] = int(inst.prediction_steps) if inst else 0
    metrics["fallback_steps"] = int(inst.fallback_steps) if inst else 0
    return metrics


def _run_or_load_episode(
    *,
    output_dir: Path,
    source_root: Path,
    building: str,
    weather: str,
    policy_label: str,
    plant_config: PlantConfig,
    model_path: Path | None,
    model_sha256: str | None,
    steps: int,
    seed: int,
    resume: bool,
    simulator_fn: EpisodeSimulatorFn | None = None,
) -> dict[str, Any]:
    cfg_hash = plant_config.config_hash()
    zone_tag = model_sha256[:12] if model_sha256 else "plant_only"
    receipt_dir = output_dir / "receipts" / f"{zone_tag}_{cfg_hash[:12]}"
    receipt_path = receipt_dir / f"{building}__{weather}__s{steps}__seed{seed}.json"

    if resume and receipt_path.is_file():
        cached = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            cached.get("config_hash") == cfg_hash
            and cached.get("model_sha256") == model_sha256
            and cached.get("building") == building
            and cached.get("weather") == weather
            and cached.get("steps") == steps
            and cached.get("seed") == seed
        ):
            row = dict(cached)
            row["policy"] = policy_label
            row["from_receipt"] = True
            return row

    episode_work_dir = output_dir / "episodes" / f"{policy_label}_{cfg_hash[:8]}"
    if simulator_fn is not None:
        metrics = simulator_fn(
            episode_work_dir,
            building,
            weather,
            policy_label,
            plant_config,
            model_path,
            steps,
            seed,
        )
    else:
        metrics = _default_episode_simulator(
            episode_work_dir,
            building,
            weather,
            policy_label,
            plant_config,
            model_path,
            steps,
            seed,
            source_root=source_root,
        )

    receipt = {
        "building": building,
        "weather": weather,
        "policy": policy_label,
        "steps": steps,
        "seed": seed,
        "config_hash": cfg_hash,
        "model_sha256": model_sha256,
        "plant_config": plant_config.to_dict(),
        **metrics,
    }
    receipt_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = receipt_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(receipt_path)

    row = dict(receipt)
    row["from_receipt"] = False
    return row


def _summarize_policy_rows(
    policy_label: str,
    plant_config: PlantConfig,
    rows: Sequence[Mapping[str, Any]],
    reference_rows_by_pair: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    mean_score = float(np.mean([float(r["score"]) for r in rows]))
    mean_comfort = float(np.mean([float(r["comfort_regret"]) for r in rows]))
    mean_energy = float(np.mean([float(r["energy_cost"]) for r in rows]))
    mean_carbon = float(np.mean([float(r["carbon_emission"]) for r in rows]))
    total_fallbacks = int(sum(int(r.get("fallback_steps", 0)) for r in rows))

    summary: dict[str, Any] = {
        "policy": policy_label,
        "config_hash": plant_config.config_hash(),
        "num_scenarios": len(rows),
        "mean_score": mean_score,
        "mean_comfort_regret": mean_comfort,
        "mean_energy_cost": mean_energy,
        "mean_carbon_emission": mean_carbon,
        "total_fallback_steps": total_fallbacks,
        "plant_config": plant_config.to_dict(),
    }

    if reference_rows_by_pair:
        ref_scores = [
            float(reference_rows_by_pair[(str(r["building"]), str(r["weather"]))]["score"])
            for r in rows
        ]
        ref_mean = float(np.mean(ref_scores))
        wins = sum(
            1
            for r in rows
            if float(r["score"])
            < float(reference_rows_by_pair[(str(r["building"]), str(r["weather"]))]["score"])
            - 1e-12
        )
        delta = mean_score - ref_mean
        pct_change = (delta / ref_mean * 100.0) if ref_mean > 0 else 0.0
        summary["delta_vs_reference"] = delta
        summary["pct_change_vs_reference"] = pct_change
        summary["wins_vs_reference"] = wins

    return summary


CSV_EPISODE_COLUMNS = (
    "policy",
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
    "weighted_comfort_penalty",
    "weighted_energy_penalty",
    "weighted_carbon_penalty",
    "prediction_steps",
    "fallback_steps",
    "config_hash",
    "from_receipt",
)

CSV_SUMMARY_COLUMNS = (
    "policy",
    "num_scenarios",
    "mean_score",
    "mean_comfort_regret",
    "mean_energy_cost",
    "mean_carbon_emission",
    "delta_vs_reference",
    "pct_change_vs_reference",
    "wins_vs_reference",
    "total_fallback_steps",
    "config_hash",
)


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_coordinate_search(
    *,
    source_root: str | Path,
    output_dir: str | Path,
    model_path: str | Path | None = None,
    scenarios: Sequence[Sequence[str]] = DEFAULT_TUNE_SCENARIOS,
    initial_config: PlantConfig | Mapping[str, Any] | str | None = "sensor_band_worst_zone",
    search_space: Mapping[str, Sequence[Any]] | None = None,
    steps: int = 8640,
    seed: int = 42,
    resume: bool = True,
    num_passes: int = 1,
    simulator_fn: EpisodeSimulatorFn | None = None,
) -> dict[str, Any]:
    """Coordinate search over plant parameters strictly on TRAIN_BUILDINGS."""
    if not 1 <= steps <= 8640:
        raise ValueError("steps must be in [1, 8640]")
    if num_passes < 1:
        raise ValueError("num_passes must be >= 1")

    validated_scenarios = _validate_scenarios(
        scenarios,
        allowed_buildings=TRAIN_BUILDINGS,
        context="Plant coordinate search (tune)",
    )

    src_path = Path(source_root).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_model = Path(model_path).resolve() if model_path is not None else None
    model_sha = sha256_file(resolved_model) if resolved_model is not None else None

    start_cfg = resolve_plant_config(initial_config)
    grid = dict(search_space) if search_space is not None else dict(DEFAULT_SEARCH_SPACE)
    for param_name, values in grid.items():
        if param_name not in PlantConfig.FIELD_NAMES:
            raise ValueError(f"Unknown PlantConfig parameter in search_space: {param_name!r}")
        if not values:
            raise ValueError(f"Empty candidate list for parameter {param_name!r}")

    evaluated_cache: dict[str, tuple[PlantConfig, list[dict[str, Any]], dict[str, Any]]] = {}
    all_episode_rows: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    def _evaluate_candidate(label: str, cfg: PlantConfig) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        cfg_hash = cfg.config_hash()
        if cfg_hash in evaluated_cache:
            _, cached_rows, cached_summary = evaluated_cache[cfg_hash]
            return cached_rows, cached_summary

        rows: list[dict[str, Any]] = []
        for building, weather in validated_scenarios:
            row = _run_or_load_episode(
                output_dir=out_path,
                source_root=src_path,
                building=building,
                weather=weather,
                policy_label=label,
                plant_config=cfg,
                model_path=resolved_model,
                model_sha256=model_sha,
                steps=steps,
                seed=seed,
                resume=resume,
                simulator_fn=simulator_fn,
            )
            rows.append(row)
            all_episode_rows.append(row)

        summary = _summarize_policy_rows(label, cfg, rows)
        evaluated_cache[cfg_hash] = (cfg, rows, summary)
        return rows, summary

    incumbent_cfg = start_cfg
    initial_rows, incumbent_summary = _evaluate_candidate("initial", incumbent_cfg)
    initial_rows_by_pair = {(r["building"], r["weather"]): r for r in initial_rows}
    initial_mean_score = float(np.mean([r["score"] for r in initial_rows]))

    step_index = 0
    for pass_idx in range(num_passes):
        changed_in_pass = False
        for param_name, candidates in grid.items():
            best_param_cfg = incumbent_cfg
            best_param_summary = incumbent_summary
            coordinate_trials: list[dict[str, Any]] = []

            for value in candidates:
                step_index += 1
                trial_cfg = incumbent_cfg.with_updates(**{param_name: value})
                label = f"tune_p{pass_idx + 1}_{param_name}_{value}"
                _, trial_summary = _evaluate_candidate(label, trial_cfg)
                coordinate_trials.append({
                    "parameter": param_name,
                    "candidate_value": value,
                    "config_hash": trial_cfg.config_hash(),
                    "mean_score": trial_summary["mean_score"],
                    "mean_comfort_regret": trial_summary["mean_comfort_regret"],
                    "mean_energy_cost": trial_summary["mean_energy_cost"],
                    "mean_carbon_emission": trial_summary["mean_carbon_emission"],
                })
                if trial_summary["mean_score"] < best_param_summary["mean_score"] - 1e-12:
                    best_param_cfg = trial_cfg
                    best_param_summary = trial_summary

            updated = best_param_cfg.config_hash() != incumbent_cfg.config_hash()
            if updated:
                incumbent_cfg = best_param_cfg
                incumbent_summary = best_param_summary
                changed_in_pass = True

            history.append({
                "pass": pass_idx + 1,
                "parameter": param_name,
                "selected_value": getattr(incumbent_cfg, param_name),
                "updated": updated,
                "incumbent_score": incumbent_summary["mean_score"],
                "trials": coordinate_trials,
            })

        if not changed_in_pass:
            break

    summary_rows: list[dict[str, Any]] = []
    for cfg, rows, _ in evaluated_cache.values():
        label = "best_tuned" if cfg.config_hash() == incumbent_cfg.config_hash() else f"cand_{cfg.config_hash()[:8]}"
        summary_rows.append(_summarize_policy_rows(label, cfg, rows, initial_rows_by_pair))
    summary_rows.sort(key=lambda r: float(r["mean_score"]))

    best_summary = _summarize_policy_rows(
        "tuned", incumbent_cfg, evaluated_cache[incumbent_cfg.config_hash()][1], initial_rows_by_pair
    )

    incumbent_cfg.save(
        out_path / "plant_config.json",
        metadata={
            "mode": "tune",
            "status": "full_train_tune" if steps == 8640 else "smoke_only",
            "steps_per_episode": steps,
            "seed": seed,
            "scenarios": [list(p) for p in validated_scenarios],
            "model_sha256": model_sha,
            "initial_score": initial_mean_score,
            "best_score": best_summary["mean_score"],
        },
    )

    _write_csv(out_path / "tuning_results.csv", CSV_EPISODE_COLUMNS, all_episode_rows)
    _write_csv(out_path / "tuning_summary.csv", CSV_SUMMARY_COLUMNS, summary_rows)

    report = {
        "schema_version": 1,
        "mode": "tune",
        "status": "full_train_tune" if steps == 8640 else "smoke_only",
        "metric": "mean_absolute_per_scenario_mean_reward",
        "lower_is_better": True,
        "steps_per_episode": steps,
        "seed": seed,
        "scenarios": [list(p) for p in validated_scenarios],
        "model_sha256": model_sha,
        "initial_config": start_cfg.to_dict(),
        "best_config": incumbent_cfg.to_dict(),
        "best_config_hash": incumbent_cfg.config_hash(),
        "initial_mean_score": initial_mean_score,
        "best_mean_score": best_summary["mean_score"],
        "unique_configs_evaluated": len(evaluated_cache),
        "coordinate_history": history,
        "summaries": summary_rows,
    }
    (out_path / "tuning_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def run_policy_evaluation(
    *,
    source_root: str | Path,
    output_dir: str | Path,
    candidates: Mapping[str, PlantConfig | Mapping[str, Any] | str | Path] | Sequence[str],
    model_path: str | Path | None = None,
    include_pure_baseline: bool = True,
    reference_policy: str | None = None,
    scenarios: Sequence[Sequence[str]] = DEFAULT_EVAL_SCENARIOS,
    allow_train_buildings: bool = False,
    steps: int = 8640,
    seed: int = 42,
    resume: bool = True,
    simulator_fn: EpisodeSimulatorFn | None = None,
) -> dict[str, Any]:
    """Evaluate multiple plant configurations side-by-side on holdout scenarios."""
    if not 1 <= steps <= 8640:
        raise ValueError("steps must be in [1, 8640]")

    allowed = (TRAIN_BUILDINGS | HOLDOUT_BUILDINGS) if allow_train_buildings else HOLDOUT_BUILDINGS
    validated_scenarios = _validate_scenarios(
        scenarios,
        allowed_buildings=allowed,
        context="Policy evaluation",
    )

    if isinstance(candidates, Mapping):
        resolved_candidates = {
            str(name): resolve_plant_config(spec) for name, spec in candidates.items()
        }
    else:
        resolved_candidates = {
            str(name): resolve_plant_config(name) for name in candidates
        }
    if not resolved_candidates:
        raise ValueError("At least one candidate configuration is required")

    src_path = Path(source_root).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_model = Path(model_path).resolve() if model_path is not None else None
    model_sha = sha256_file(resolved_model) if resolved_model is not None else None

    all_rows: list[dict[str, Any]] = []
    rows_by_policy: dict[str, tuple[PlantConfig, list[dict[str, Any]]]] = {}

    if include_pure_baseline and resolved_model is not None and "pid_water" not in resolved_candidates:
        pure_cfg = PLANT_PRESETS["baseline"]
        pure_rows: list[dict[str, Any]] = []
        for building, weather in validated_scenarios:
            row = _run_or_load_episode(
                output_dir=out_path,
                source_root=src_path,
                building=building,
                weather=weather,
                policy_label="pid_water",
                plant_config=pure_cfg,
                model_path=None,
                model_sha256=None,
                steps=steps,
                seed=seed,
                resume=resume,
                simulator_fn=simulator_fn,
            )
            pure_rows.append(row)
            all_rows.append(row)
        rows_by_policy["pid_water"] = (pure_cfg, pure_rows)

    for label, cfg in resolved_candidates.items():
        policy_rows: list[dict[str, Any]] = []
        for building, weather in validated_scenarios:
            row = _run_or_load_episode(
                output_dir=out_path,
                source_root=src_path,
                building=building,
                weather=weather,
                policy_label=label,
                plant_config=cfg,
                model_path=resolved_model,
                model_sha256=model_sha,
                steps=steps,
                seed=seed,
                resume=resume,
                simulator_fn=simulator_fn,
            )
            policy_rows.append(row)
            all_rows.append(row)
        rows_by_policy[label] = (cfg, policy_rows)

    ref_key = reference_policy
    if ref_key is None:
        if "pid_water" in rows_by_policy:
            ref_key = "pid_water"
        elif "baseline" in rows_by_policy:
            ref_key = "baseline"
        else:
            ref_key = next(iter(rows_by_policy))

    if ref_key not in rows_by_policy:
        raise ValueError(f"reference_policy {ref_key!r} not in evaluated policies: {list(rows_by_policy)}")

    ref_rows_by_pair = {
        (str(r["building"]), str(r["weather"])): r for r in rows_by_policy[ref_key][1]
    }

    summaries = [
        _summarize_policy_rows(label, cfg, p_rows, ref_rows_by_pair)
        for label, (cfg, p_rows) in rows_by_policy.items()
    ]
    summaries.sort(key=lambda r: float(r["mean_score"]))

    best_entry = summaries[0]
    holdout_only = all(b in HOLDOUT_BUILDINGS for b, _ in validated_scenarios)
    status = (
        "complete_holdout_evaluation"
        if (steps == 8640 and holdout_only and len(validated_scenarios) == len(DEFAULT_EVAL_SCENARIOS))
        else ("holdout_subset_evaluation" if (steps == 8640 and holdout_only) else "smoke_only")
    )

    _write_csv(out_path / "evaluation_results.csv", CSV_EPISODE_COLUMNS, all_rows)
    _write_csv(out_path / "evaluation_summary.csv", CSV_SUMMARY_COLUMNS, summaries)

    report = {
        "schema_version": 1,
        "mode": "evaluate",
        "status": status,
        "metric": "mean_absolute_per_scenario_mean_reward",
        "lower_is_better": True,
        "leaderboard_submission": False,
        "steps_per_episode": steps,
        "seed": seed,
        "reference_policy": ref_key,
        "best_policy": best_entry["policy"],
        "best_mean_score": best_entry["mean_score"],
        "scenarios": [list(p) for p in validated_scenarios],
        "model_sha256": model_sha,
        "scores": {entry["policy"]: entry["mean_score"] for entry in summaries},
        "summaries": summaries,
        "rows": all_rows,
    }
    (out_path / "evaluation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
