"""Thermal Boosting V4: Physics-Informed Residual-Load GBDT on Gen-3 `FastThermalLoadPolicy`.

Architecture:
- Freezes the exact Gen-3 `FastThermalLoadPolicy` teacher (`0.009628` CV10 / `0.01269` Public LB,
  `teacher_config_sha256 = fa9cb19985479d6fc61f8491b01499bd36725c81c6d972d89b7f52acd97913a6`).
- Uses 30 strictly causal physical features (`zone-v4-thermal`): all 27 features of `zone-v3-phys`
  (with `_physical_kelvin` fixing the raw-Kelvin vs z-scored OAT/SAT scale bug) plus 3 occupancy
  dynamics features (`est_occupants_norm`, `delta_occupants_1step`, `delta_occupants_6step`)
  targeting RLS lag during occupancy arrival/departure transitions.
- Trains 1-output Gradient Boosted Trees (`LightGBM L2`, `LightGBM Huber`, `HistGBM L2`) on the
  shared 20-scenario Gen-3 rollout dataset (`fmongnguyn/collect-thermal-rollouts`, zero holdout
  leakage) to predict the 2-step free-response thermal residual:
      `r_free(t) = (1 + b * g) * (T_actual(t + 2) - pred_t2(t))`
- Compiles trees into a single flat pure-NumPy forest (`CompiledResidualForestV4`,
  `allow_pickle=False`, zero `sklearn`/`lightgbm`/`torch` imports at inference).
- Injects bounded residual correction into `free` BEFORE `FastThermalLoadPolicy._allocate()`:
      `free_for_alloc = clip(free + residual_scale * clip(r_hat, -max_delta_k, max_delta_k),
                             temp - 10, temp + 10)`
  preserving bit-for-bit parity with `FastThermalLoadPolicy` when `residual_scale == 0.0` and
  maintaining continuous physical allocation with zero valve chatter.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import re
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

ECON_K_PER_PA = 0.00322
SUPPLY_AIR_MIN_K = 285.0
SUPPLY_AIR_MAX_K = 305.0
MIN_STATIC_PRESSURE_PA = 200.0
STATIC_PRESSURE_MAX_PA = 2000.0

THERMAL_TEACHER_POLICY_KEY = "thermal_teacher"
THERMAL_TEACHER_CONFIG_SHA256 = (
    "fa9cb19985479d6fc61f8491b01499bd36725c81c6d972d89b7f52acd97913a6"
)

THERMAL_TEACHER_CONFIG: dict[str, float] = {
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

DEFAULT_OCCUPANCY_NORM_CONST = 125.0
DEFAULT_MIN_MODEL_UPDATES = 12
DEFAULT_MAX_DELTA_K = 0.75
RESIDUAL_MODEL_TYPE = "numpy_residual_trees_v4"
RESIDUAL_TARGET_FIELD = "free_temp_residual_k"

TARGET_FIELDS = (
    "supply_air_damper_percentage_command",
    "reheat_valve_percentage_command",
)

FEATURE_VERSION_V4 = "zone-v4-thermal"

FEATURE_NAMES_V4_THERMAL = (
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
    "signed_band_error_k",
    "temp_minus_supply_k",
    "oat_minus_zone_k",
    "ahu_max_below_k",
    "ahu_max_above_k",
    "ahu_mean_signed_err_k",
    "delta_temp_1step_k",
    "delta_temp_6step_k",
    "delta_outdoor_6step_k",
    "est_occupants_norm",
    "delta_occupants_1step",
    "delta_occupants_6step",
)

V4_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    FEATURE_VERSION_V4: FEATURE_NAMES_V4_THERMAL,
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode_occupant_count(
    occ_signal: float | np.ndarray,
    norm_const: float = DEFAULT_OCCUPANCY_NORM_CONST,
) -> float | np.ndarray:
    """Decode raw occupant count from `num_occupants = (count - 125) / 126`."""
    if isinstance(occ_signal, np.ndarray):
        arr = np.asarray(occ_signal, dtype=np.float64)
        safe = np.where(np.isfinite(arr), arr, -1.0)
        return np.maximum(0.0, safe * (norm_const + 1.0) + norm_const)
    val = float(occ_signal)
    if not np.isfinite(val):
        return 0.0
    return float(max(0.0, val * (norm_const + 1.0) + norm_const))


@dataclass(frozen=True)
class AdaptivePlantConfig:
    """Optimizable parameter set for direct closed-loop reward optimization."""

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

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "AdaptivePlantConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = asdict(cls())
        return cls(**{k: float(v) for k, v in data.items() if k in valid})


def resolve_thermal_teacher_config(
    config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
) -> AdaptivePlantConfig:
    if config is None:
        return AdaptivePlantConfig(**THERMAL_TEACHER_CONFIG)
    if isinstance(config, AdaptivePlantConfig):
        return config
    if isinstance(config, (str, Path)):
        return AdaptivePlantConfig.from_json(config)
    return AdaptivePlantConfig(**{k: float(v) for k, v in dict(config).items()})


def canonical_config_json(
    config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
) -> str:
    cfg = resolve_thermal_teacher_config(config)
    return json.dumps(cfg.to_dict(), sort_keys=True, indent=2) + "\n"


def canonical_config_sha256(
    config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
) -> str:
    return hashlib.sha256(canonical_config_json(config).encode("utf-8")).hexdigest()


class AdaptivePlantPolicy:
    """Building-agnostic adaptive HVAC Plant + Zone controller (frozen Gen-2/Gen-3 base)."""

    name = "adaptive_plant"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    ) -> None:
        self.metadata = dict(building_meta_data)
        self.action_spec = action_spec
        if isinstance(config, (str, Path)):
            self.cfg = AdaptivePlantConfig.from_json(config)
        elif isinstance(config, Mapping):
            self.cfg = AdaptivePlantConfig(**{k: float(v) for k, v in config.items()})
        elif isinstance(config, AdaptivePlantConfig):
            self.cfg = config
        else:
            self.cfg = AdaptivePlantConfig()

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

        norm = building_meta_data["observation_normalization_metadata"]
        z_norm = norm["zone_air_temperature_sensor"]
        self._zone_mean = float(z_norm["sample_mean"])
        self._zone_std = float(z_norm["sample_std"])

        self._name_to_idx = {name: i for i, name in enumerate(self.field_names)}
        self.hod_sin_idx = self._name_to_idx["hod_sin_000"]
        self.hod_cos_idx = self._name_to_idx["hod_cos_000"]
        self.dow_sin_idx = self._name_to_idx["dow_sin_000"]
        self.dow_cos_idx = self._name_to_idx["dow_cos_000"]
        self.comfort_now_idx = self._name_to_idx.get("comfort_mode_now")
        self.comfort_soon_idx = self._name_to_idx.get("comfort_mode_soon")

        self._build_ahu_mapping()
        self.reset()

    @staticmethod
    def _numeric_suffix(name: str) -> int:
        match = re.search(r"(\d+)", name)
        return int(match.group(1)) if match else 0

    def _build_ahu_mapping(self) -> None:
        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=self._numeric_suffix)
        self.n_ahu = min(len(self.temp_indices), len(ahu_ids))
        ahu_ids = ahu_ids[: self.n_ahu]

        self.ahu_controllers: list[dict[str, Any]] = []
        for i, ahu_id in enumerate(ahu_ids):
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
                "supply_idx": self._name_to_idx.get(f"ahs_{ahu_id}_supply_air_temperature_sensor"),
                "run_discrete_idx": i,
                "zones": zones,
            })

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        )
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
        comfort_soon = (
            float(obs[self.comfort_soon_idx]) > 0.5
            if self.comfort_soon_idx is not None
            else comfort_now
        )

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
    def _zone_sensor_band(
        obs: np.ndarray, zone: Mapping[str, Any], lo: float, hi: float
    ) -> tuple[float, float]:
        lo_idx, hi_idx = zone["lo_idx"], zone["hi_idx"]
        z_lo = float(obs[lo_idx]) if lo_idx is not None else lo
        z_hi = float(obs[hi_idx]) if hi_idx is not None else hi
        if not np.isfinite(z_lo) or not np.isfinite(z_hi) or z_hi <= z_lo:
            return lo, hi
        return z_lo, z_hi


class ThermalLoadPolicy(AdaptivePlantPolicy):
    """Causal zone-load identification (3-param online RLS) and inverse air/water allocation."""

    name = "thermal_load"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
        variant: str = "load_v2",
    ) -> None:
        self.variant = variant
        super().__init__(building_meta_data, action_spec, config)
        self.zones = [z for c in self.ahu_controllers for z in c["zones"]]
        self.t_indices = np.array([z["temp_idx"] for z in self.zones], dtype=int)
        self.groups: list[np.ndarray] = []
        start = 0
        for ctrl in self.ahu_controllers:
            self.groups.append(np.arange(start, start + len(ctrl["zones"])))
            start += len(ctrl["zones"])
        self.tw_idx = self._name_to_idx.get("hws_supply_water_temperature_sensor")
        self.reset()

    def reset(self) -> None:
        super().reset()
        n = sum(len(c["zones"]) for c in self.ahu_controllers)
        self.theta = np.tile([0.55, 0.35, 0.0], (n, 1))
        self.covariance = np.tile(np.diag([0.1, 1.0, 0.002]), (n, 1, 1))
        self.history: deque[tuple[dict[str, np.ndarray], np.ndarray]] = deque(maxlen=2)
        self.previous_temperature: np.ndarray | None = None
        self.previous_delta: np.ndarray | None = None
        self.previous_q: np.ndarray | None = None
        self.model_updates = 0
        self.diagnostic: dict[str, Any] = {}

    def _physical(
        self,
        action: Mapping[str, np.ndarray],
        obs_at_action: np.ndarray,
        start_temperature: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.zones)
        g, supply, coil = np.zeros(n), np.zeros(n), np.zeros(n)
        a, d = action["continuous_action"], action["discrete_action"]
        tw = float(obs_at_action[self.tw_idx]) if self.tw_idx is not None else 310.0
        wp = (
            max(0.0, 10.0 * (float(a[self.water_pressure_idx]) + 1.0))
            if self.water_pressure_idx is not None
            else 20.0
        )
        if not d[self.water_discrete_idx]:
            wp = 0.0
        for ctrl, inds in zip(self.ahu_controllers, self.groups):
            if not d[ctrl["run_discrete_idx"]] or not len(inds):
                continue
            dampers = np.maximum(
                0.1, (a[[z["damper_idx"] for z in ctrl["zones"]]].astype(float) + 1.0) / 2.0
            )
            pressure = max(200.0, 1000.0 * (float(a[ctrl["pressure_idx"]]) + 1.0))
            flow = 2.0 * dampers * np.sqrt(pressure / 2000.0)
            if flow.sum() > 20.0:
                flow *= 20.0 / flow.sum()
            recirc = min(0.7, (float(a[ctrl["recirc_idx"]]) + 1.0) / 2.0)
            oat = float(obs_at_action[ctrl["oat_idx"]])
            mixed = (
                recirc * np.dot(flow, start_temperature[inds]) / max(flow.sum(), 1e-8)
                + (1.0 - recirc) * oat
            )
            ts = min(295.0 + 10.0 * float(a[ctrl["temp_idx"]]), mixed)
            g[inds] = 1206.0 * flow
            supply[inds] = ts
            valve = (a[[z["reheat_idx"] for z in ctrl["zones"]]].astype(float) + 1.0) / 2.0
            water_duty = 125.4 * valve * np.sqrt(wp) * (tw - ts)
            limit = g[inds] * max(0.0, min(tw, 308.15) - ts)
            coil[inds] = np.minimum(np.maximum(water_duty, 0.0), limit)
        return g, supply, coil

    def _update(self, temperature: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        delta = (
            None if self.previous_temperature is None else temperature - self.previous_temperature
        )
        observed_q = None
        if len(self.history) == 2:
            old_action, old_obs = self.history[0]
            g, ts, coil = self._physical(old_action, old_obs, self.previous_temperature)
            observed_q = coil + g * (ts - temperature)
            if self.previous_q is not None and self.previous_delta is not None:
                phi = np.column_stack(
                    (
                        self.previous_delta,
                        (observed_q - self.previous_q) / 1000.0,
                        np.ones(len(temperature)),
                    )
                )
                pphi = np.einsum("nij,nj->ni", self.covariance, phi)
                gain = pphi / (0.998 + np.einsum("ni,ni->n", phi, pphi))[:, None]
                residual = np.clip(delta - np.einsum("ni,ni->n", self.theta, phi), -2.0, 2.0)
                self.theta += gain * residual[:, None]
                self.theta[:, 0] = np.clip(self.theta[:, 0], 0.05, 0.9)
                self.theta[:, 1] = np.clip(self.theta[:, 1], 0.03, 3.0)
                self.theta[:, 2] = np.clip(self.theta[:, 2], -0.15, 0.15)
                self.covariance = (self.covariance - np.einsum("ni,nj->nij", gain, pphi)) / 0.998
                self.model_updates += 1
        aa, bb, cc = self.theta.T
        if delta is None:
            delta = np.zeros_like(temperature)
        if self.history and observed_q is not None:
            action, previous_obs = self.history[-1]
            g, ts, coil = self._physical(action, previous_obs, temperature)
            now = (temperature + aa * delta + bb * (coil + g * ts - observed_q) / 1000.0 + cc) / (
                1.0 + bb * g / 1000.0
            )
            last_q = coil + g * (ts - now)
            free = now + aa * (now - temperature) - bb * last_q / 1000.0 + cc
        else:
            now = temperature.copy()
            free = temperature.copy()
        self.previous_delta = delta.copy()
        self.previous_q = None if observed_q is None else observed_q.copy()
        self.previous_temperature = temperature.copy()
        return now, np.clip(free, temperature - 10.0, temperature + 10.0)

    @staticmethod
    def _cost(
        pred: np.ndarray, lo: np.ndarray, hi: np.ndarray, electricity: float = 0.0, heat: float = 0.0
    ) -> float:
        deviation = np.maximum(lo - pred, 0.0) + np.maximum(pred - hi, 0.0)
        return float(
            (deviation + np.maximum(deviation - 5.0, 0.0) ** 2 / 5.0).sum()
            + electricity / 6000.0
            + heat / 10000.0
        )

    def _allocate(
        self,
        ctrl: Mapping[str, Any],
        inds: np.ndarray,
        now: np.ndarray,
        free: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        tw: float,
        oat: float,
    ) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray] | None:
        b = self.theta[inds, 1] / 1000.0
        target = np.clip(free, lower, upper)
        request = (target - free) / b
        best: tuple[float, Any] = (self._cost(free, lower, upper), None)
        for setpoint in (285.0, 288.0, 291.0, 294.0, 297.0, 305.0):
            flow = np.full(len(inds), 0.0632455532)
            recirc = 0.7
            for _ in range(2):
                ret = float(np.dot(flow, now) / max(flow.sum(), 1e-8))
                mixed = recirc * ret + (1.0 - recirc) * oat
                ts = min(setpoint, mixed)
                if oat < ret and oat <= setpoint < 0.7 * ret + 0.3 * oat:
                    recirc = float(np.clip((setpoint - oat) / (ret - oat), 0.0, 0.7))
                    mixed = recirc * ret + (1.0 - recirc) * oat
                    ts = min(setpoint, mixed)
                heat_gap = max(0.5, min(tw, 308.15) - float(np.max(lower)))
                heat_flow = np.maximum(request, 0.0) / (1206.0 * heat_gap)
                if self.variant != "load_v1":
                    water_max = 125.4 * np.sqrt(20.0) * max(tw - ts, 0.0)
                    peak_flow = water_max / (1206.0 * max(min(tw, 308.15) - ts, 0.1))
                    heat_flow = np.minimum(heat_flow, peak_flow)
                cool_gap = np.maximum(upper - ts, 0.1)
                cool_flow = np.maximum(-request, 0.0) / (1206.0 * cool_gap)
                wanted = np.maximum(heat_flow, cool_flow)
                pressure = float(np.clip(2000.0 * (wanted.max(initial=0.0) / 2.0) ** 2, 200.0, 2000.0))
                maximum = 2.0 * np.sqrt(pressure / 2000.0)
                flow = np.clip(wanted, 0.1 * maximum, maximum)
            g = 1206.0 * flow
            coil = np.maximum((lower - free) / b + g * (lower - ts), 0.0)
            coil_cap = np.minimum(
                125.4 * np.sqrt(20.0) * max(tw - ts, 0.0),
                g * max(min(tw, 308.15) - ts, 0.0),
            )
            coil = np.minimum(coil, coil_cap)
            pred = (free + b * (coil + g * ts)) / (1.0 + b * g)
            fan = flow.sum() * pressure * (2.0 - recirc) / 0.9
            cooling = max(mixed - ts, 0.0) * g.sum() / 3.0
            cost = self._cost(pred, lower, upper, fan + cooling, coil.sum())
            if cost < best[0]:
                valve = coil / max(125.4 * np.sqrt(20.0) * max(tw - ts, 0.0), 1e-8)
                best = (cost, (setpoint, pressure, recirc, flow / maximum, valve, pred))
        return best[1]

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs = np.asarray(obs, dtype=float)
        if not np.isfinite(obs).all():
            raise ValueError("Nonfinite observation")
        temperature = obs[self.t_indices] * self._zone_std + self._zone_mean
        now, free = self._update(temperature)
        sl, sh, comfort, soon = self._effective_schedule_band(obs)
        bands = []
        for zone in self.zones:
            lo, hi = self._zone_sensor_band(obs, zone, sl, sh)
            if not comfort and soon:
                lo, hi = max(lo, sl), min(hi, sh)
            margin = 0.25 if comfort or soon else 0.1
            bands.append((lo + margin, hi - margin))
        bands_arr = np.asarray(bands)
        a = np.full(self.n_continuous, -1.0, np.float32)
        d = np.zeros(self.n_discrete, np.int32)
        for j in self.recirculation_indices:
            a[j] = 1.0
        tw = float(obs[self.tw_idx]) if self.tw_idx is not None else 310.0
        need_water = False
        for ctrl, inds in zip(self.ahu_controllers, self.groups):
            if not len(inds):
                continue
            result = self._allocate(
                ctrl,
                inds,
                now[inds],
                free[inds],
                bands_arr[inds, 0],
                bands_arr[inds, 1],
                tw,
                float(obs[ctrl["oat_idx"]]),
            )
            if result is None:
                continue
            setpoint, pressure, recirc, damper, valve, _pred = result
            d[ctrl["run_discrete_idx"]] = 1
            a[ctrl["temp_idx"]] = (setpoint - 295.0) / 10.0
            a[ctrl["pressure_idx"]] = pressure / 1000.0 - 1.0
            a[ctrl["recirc_idx"]] = 2.0 * recirc - 1.0
            a[[z["damper_idx"] for z in ctrl["zones"]]] = 2.0 * damper - 1.0
            a[[z["reheat_idx"] for z in ctrl["zones"]]] = 2.0 * valve - 1.0
            need_water |= bool(np.max(valve, initial=0.0) > 1e-6)
        if self.water_temp_idx is not None:
            a[self.water_temp_idx] = -1.0
        if self.water_pressure_idx is not None:
            a[self.water_pressure_idx] = 1.0 if need_water else -1.0
        d[self.water_discrete_idx] = int(need_water)
        action = {"continuous_action": np.clip(a, -1.0, 1.0), "discrete_action": d}
        self.history.append(({k: v.copy() for k, v in action.items()}, obs.copy()))
        self.diagnostic = {"now": now, "free": free, "theta": self.theta.copy()}
        return action


class FastThermalLoadPolicy(ThermalLoadPolicy):
    """Batched 6-candidate allocator reproducing `ThermalLoadPolicy` bit-for-bit."""

    def _allocate(
        self,
        ctrl: Mapping[str, Any],
        inds: np.ndarray,
        now: np.ndarray,
        free: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        tw: float,
        oat: float,
    ) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray] | None:
        if self.variant == "load_v1":
            return super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
        b = self.theta[inds, 1] / 1000.0
        target = np.clip(free, lower, upper)
        request = (target - free) / b
        setpoints = np.array([285.0, 288.0, 291.0, 294.0, 297.0, 305.0])
        flow = np.full((6, len(inds)), 0.0632455532)
        recirc = np.full(6, 0.7)
        heat_gap = max(0.5, min(tw, 308.15) - float(np.max(lower)))
        for _ in range(2):
            ret = np.array([float(np.dot(row, now) / max(row.sum(), 1e-8)) for row in flow])
            mixed = recirc * ret + (1.0 - recirc) * oat
            ts = np.minimum(setpoints, mixed)
            mask = (oat < ret) & (oat <= setpoints) & (setpoints < 0.7 * ret + 0.3 * oat)
            if np.any(mask):
                recirc[mask] = np.clip((setpoints[mask] - oat) / (ret[mask] - oat), 0.0, 0.7)
                mixed[mask] = recirc[mask] * ret[mask] + (1.0 - recirc[mask]) * oat
                ts[mask] = np.minimum(setpoints[mask], mixed[mask])
            heat_flow = np.maximum(request, 0.0) / (1206.0 * heat_gap)
            water_max = 125.4 * np.sqrt(20.0) * np.maximum(tw - ts, 0.0)
            peak_flow = water_max / (1206.0 * np.maximum(min(tw, 308.15) - ts, 0.1))
            heat_flow = np.minimum(heat_flow[None, :], peak_flow[:, None])
            cool_gap = np.maximum(upper[None, :] - ts[:, None], 0.1)
            cool_flow = np.maximum(-request, 0.0)[None, :] / (1206.0 * cool_gap)
            wanted = np.maximum(heat_flow, cool_flow)
            pressure = np.array(
                [float(np.clip(2000.0 * (row.max(initial=0.0) / 2.0) ** 2, 200.0, 2000.0)) for row in wanted]
            )
            maximum = 2.0 * np.sqrt(pressure / 2000.0)
            flow = np.clip(wanted, 0.1 * maximum[:, None], maximum[:, None])
        g = 1206.0 * flow
        coil = np.maximum((lower - free)[None, :] / b[None, :] + g * (lower[None, :] - ts[:, None]), 0.0)
        coil_cap = np.minimum(
            125.4 * np.sqrt(20.0) * np.maximum(tw - ts, 0.0)[:, None],
            g * np.maximum(min(tw, 308.15) - ts, 0.0)[:, None],
        )
        coil = np.minimum(coil, coil_cap)
        pred = (free[None, :] + b[None, :] * (coil + g * ts[:, None])) / (1.0 + b[None, :] * g)
        fan = flow.sum(axis=1) * pressure * (2.0 - recirc) / 0.9
        cooling = np.maximum(mixed - ts, 0.0) * g.sum(axis=1) / 3.0
        deviation = np.maximum(lower[None, :] - pred, 0.0) + np.maximum(pred - upper[None, :], 0.0)
        costs = (
            (deviation + np.maximum(deviation - 5.0, 0.0) ** 2 / 5.0).sum(axis=1)
            + (fan + cooling) / 6000.0
            + coil.sum(axis=1) / 10000.0
        )
        choice = int(np.argmin(np.r_[self._cost(free, lower, upper), costs])) - 1
        if choice < 0:
            return None
        valve = coil[choice] / max(125.4 * np.sqrt(20.0) * max(tw - ts[choice], 0.0), 1e-8)
        return (
            float(setpoints[choice]),
            float(pressure[choice]),
            float(recirc[choice]),
            flow[choice] / maximum[choice],
            valve,
            pred[choice],
        )


def _eval_flat_forest(
    x: np.ndarray, forest: Mapping[str, Any], batch_size: int = 32768
) -> np.ndarray:
    """Evaluate a compiled flat tree forest in pure NumPy (leaf self-loop traversal)."""
    n_samples = x.shape[0]
    roots = forest["roots"]
    base_score = float(forest["base_score"])
    n_trees = roots.shape[0]
    if n_trees == 0:
        return np.full(n_samples, base_score, dtype=np.float64)

    feat_idx = forest["feature_idx"]
    thresh = forest["threshold"]
    left = forest["left"]
    right = forest["right"]
    val = forest["value"]
    max_depth = int(forest["max_depth"])

    out = np.empty(n_samples, dtype=np.float64)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        xb = x[start:end]
        nb = end - start
        nodes = np.broadcast_to(roots[None, :], (nb, n_trees)).copy()
        row_idx = np.arange(nb)[:, None]
        for _ in range(max_depth):
            go_left = xb[row_idx, feat_idx[nodes]] <= thresh[nodes]
            nodes = np.where(go_left, left[nodes], right[nodes])
        out[start:end] = base_score + val[nodes].sum(axis=1)
    return out


class CompiledResidualForestV4:
    """Pure-NumPy single-output boosted forest (`allow_pickle=False`) predicting `r_free` (K)."""

    def __init__(
        self,
        feature_version: str,
        forest: dict[str, Any],
        *,
        backend: str = "lightgbm",
        objective: str = "regression",
        max_delta_k: float = DEFAULT_MAX_DELTA_K,
        min_model_updates: int = DEFAULT_MIN_MODEL_UPDATES,
    ) -> None:
        if feature_version not in V4_FEATURE_SETS:
            raise ValueError(f"Unknown feature_version {feature_version!r}")
        max_delta_f = float(max_delta_k)
        min_upd = int(min_model_updates)
        if not np.isfinite(max_delta_f) or max_delta_f <= 0.0:
            raise ValueError(f"Invalid max_delta_k: {max_delta_k!r}")
        if min_upd < 0:
            raise ValueError(f"Invalid min_model_updates: {min_model_updates!r}")
        self.feature_version = feature_version
        self.feature_names = V4_FEATURE_SETS[feature_version]
        self.backend = str(backend)
        self.objective = str(objective)
        self.max_delta_k = max_delta_f
        self.min_model_updates = min_upd
        self.forest = dict(forest)
        self._validate()

    def _validate(self) -> None:
        n_features = len(self.feature_names)
        forest = self.forest
        base_score = float(forest["base_score"])
        max_depth = int(forest["max_depth"])
        roots = np.asarray(forest["roots"], dtype=np.int32)
        feat = np.asarray(forest["feature_idx"], dtype=np.int32)
        thresh = np.asarray(forest["threshold"], dtype=np.float64)
        left = np.asarray(forest["left"], dtype=np.int32)
        right = np.asarray(forest["right"], dtype=np.int32)
        val = np.asarray(forest["value"], dtype=np.float64)
        n_nodes = len(val)
        if not np.isfinite(base_score) or max_depth < 0:
            raise ValueError("Invalid base_score/max_depth in CompiledResidualForestV4")
        if roots.ndim != 1 or any(
            a.ndim != 1 or len(a) != n_nodes for a in (feat, thresh, left, right, val)
        ):
            raise ValueError("Invalid node array shapes in CompiledResidualForestV4")
        if n_nodes > 0:
            if len(roots) > 0 and (roots.min() < 0 or roots.max() >= n_nodes):
                raise ValueError("Root index out of bounds in CompiledResidualForestV4")
            if feat.min() < 0 or feat.max() >= n_features:
                raise ValueError("Feature index out of bounds in CompiledResidualForestV4")
            if left.min() < 0 or left.max() >= n_nodes or right.min() < 0 or right.max() >= n_nodes:
                raise ValueError("Child index out of bounds in CompiledResidualForestV4")
            if not np.isfinite(thresh).all() or not np.isfinite(val).all():
                raise ValueError("Nonfinite threshold/value in CompiledResidualForestV4")
        forest["base_score"] = base_score
        forest["max_depth"] = max_depth
        forest["roots"] = roots
        forest["feature_idx"] = feat
        forest["threshold"] = thresh
        forest["left"] = left
        forest["right"] = right
        forest["value"] = val

    def predict_raw(self, x: np.ndarray, batch_size: int = 32768) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.feature_names) or not np.isfinite(arr).all():
            raise ValueError("Invalid feature matrix for CompiledResidualForestV4")
        preds = _eval_flat_forest(arr, self.forest, batch_size=batch_size)
        if not np.isfinite(preds).all():
            raise ValueError("Nonfinite prediction from CompiledResidualForestV4")
        return preds

    def predict(
        self,
        x: np.ndarray,
        *,
        max_delta_k: float | None = None,
        batch_size: int = 32768,
    ) -> np.ndarray:
        cap = self.max_delta_k if max_delta_k is None else float(max_delta_k)
        if not np.isfinite(cap) or cap <= 0.0:
            raise ValueError(f"Invalid max_delta_k: {cap!r}")
        return np.clip(self.predict_raw(x, batch_size=batch_size), -cap, cap)

    def summary(self) -> dict[str, Any]:
        return {
            "model_type": RESIDUAL_MODEL_TYPE,
            "backend": self.backend,
            "objective": self.objective,
            "feature_version": self.feature_version,
            "n_features": len(self.feature_names),
            "target_field": RESIDUAL_TARGET_FIELD,
            "max_delta_k": float(self.max_delta_k),
            "min_model_updates": int(self.min_model_updates),
            "n_trees": int(len(self.forest["roots"])),
            "n_nodes": int(len(self.forest["value"])),
            "max_depth": int(self.forest["max_depth"]),
            "base_score": float(self.forest["base_score"]),
        }

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "model_type": np.array(RESIDUAL_MODEL_TYPE),
            "backend": np.array(self.backend),
            "objective": np.array(self.objective),
            "feature_version": np.array(self.feature_version),
            "feature_names": np.array(self.feature_names),
            "target_field": np.array(RESIDUAL_TARGET_FIELD),
            "max_delta_k": np.array(float(self.max_delta_k), dtype=np.float64),
            "min_model_updates": np.array(int(self.min_model_updates), dtype=np.int32),
            "base_score": np.array(float(self.forest["base_score"]), dtype=np.float64),
            "max_depth": np.array(int(self.forest["max_depth"]), dtype=np.int32),
            "roots": np.asarray(self.forest["roots"], dtype=np.int32),
            "feature_idx": np.asarray(self.forest["feature_idx"], dtype=np.int32),
            "threshold": np.asarray(self.forest["threshold"], dtype=np.float64),
            "left": np.asarray(self.forest["left"], dtype=np.int32),
            "right": np.asarray(self.forest["right"], dtype=np.int32),
            "value": np.asarray(self.forest["value"], dtype=np.float64),
        }
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "CompiledResidualForestV4":
        with np.load(path, allow_pickle=False) as data:
            if "model_type" not in data or str(data["model_type"].item()) != RESIDUAL_MODEL_TYPE:
                raise ValueError(f"Unexpected model_type in {path}")
            feature_version = str(data["feature_version"].item())
            expected_names = V4_FEATURE_SETS.get(feature_version)
            if expected_names is None or tuple(data["feature_names"].tolist()) != expected_names:
                raise ValueError(f"Feature schema mismatch in {path}")
            if str(data["target_field"].item()) != RESIDUAL_TARGET_FIELD:
                raise ValueError(f"Target field mismatch in {path}")
            forest = {
                "base_score": float(data["base_score"].item()),
                "max_depth": int(data["max_depth"].item()),
                "roots": np.asarray(data["roots"], dtype=np.int32).copy(),
                "feature_idx": np.asarray(data["feature_idx"], dtype=np.int32).copy(),
                "threshold": np.asarray(data["threshold"], dtype=np.float64).copy(),
                "left": np.asarray(data["left"], dtype=np.int32).copy(),
                "right": np.asarray(data["right"], dtype=np.int32).copy(),
                "value": np.asarray(data["value"], dtype=np.float64).copy(),
            }
            return cls(
                feature_version=feature_version,
                forest=forest,
                backend=str(data["backend"].item()) if "backend" in data else "lightgbm",
                objective=str(data["objective"].item()) if "objective" in data else "regression",
                max_delta_k=float(data["max_delta_k"].item()) if "max_delta_k" in data else DEFAULT_MAX_DELTA_K,
                min_model_updates=int(data["min_model_updates"].item())
                if "min_model_updates" in data
                else DEFAULT_MIN_MODEL_UPDATES,
            )


class ThermalZoneFeatureEncoderV4:
    """Strictly causal 30-feature encoder (`zone-v4-thermal`) with physical °C & occupancy dynamics."""

    def __init__(self, metadata: Mapping[str, Any], feature_version: str = FEATURE_VERSION_V4) -> None:
        if feature_version not in V4_FEATURE_SETS:
            raise ValueError(f"Unknown feature_version {feature_version!r}")
        self.feature_version = feature_version
        self.feature_names = V4_FEATURE_SETS[feature_version]
        names = list(metadata["observation_field_names"])
        if len(set(names)) != len(names):
            raise ValueError("Duplicate observation field names")
        self.width = len(names)
        lookup = {name: i for i, name in enumerate(names)}
        self.zones = tuple(sorted(metadata["zone_action_indices"]))
        if not self.zones:
            raise ValueError("No zone action mapping")
        self.action_indices = np.array(
            [[metadata["zone_action_indices"][z][f] for f in TARGET_FIELDS] for z in self.zones],
            dtype=int,
        )
        flat = self.action_indices.ravel()
        if len(set(flat)) != len(flat) or flat.min() < 0 or flat.max() >= int(metadata["n_continuous_action"]):
            raise ValueError("Invalid/overlapping zone action indices")

        parents: dict[str, str] = {}
        for ahu, rooms in metadata["ahu_zone_assignments"].items():
            for room in rooms:
                zone = room.replace("room_", "VAV_")
                if zone in parents:
                    raise ValueError(f"Zone {zone} assigned to multiple AHUs")
                parents[zone] = ahu

        ahu_to_idx: dict[str, list[int]] = {}
        for z_idx, zone in enumerate(self.zones):
            if zone not in parents:
                raise ValueError(f"Zone {zone} missing from ahu_zone_assignments")
            ahu_to_idx.setdefault(parents[zone], []).append(z_idx)
        self.ahu_groups = tuple(np.asarray(idxs, dtype=int) for idxs in ahu_to_idx.values())
        self.zone_parent_ahu = tuple(parents[z] for z in self.zones)

        try:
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
            self.num_occupants_col = lookup["num_occupants"]
        except KeyError as exc:
            raise ValueError(f"Missing sensor field in observation schema: {exc}") from exc

        self.normalizers = metadata["observation_normalization_metadata"]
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
        """Return physical Kelvin whether the simulator emitted raw Kelvin or z-scored values."""
        arr = np.asarray(values, dtype=np.float64)
        return arr if float(np.median(arr)) > 150.0 else self._native(arr, field)

    def _extract_instantaneous(
        self, obs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
        est_occ_norm = np.clip(decode_occupant_count(occ_raw) / 20.0, 0.0, 2.0)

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
        return base, temp, outside, supply, below, above, est_occ_norm

    def transform_episode(self, observations: np.ndarray) -> np.ndarray:
        """Encode full episode `(T, obs_dim)` -> `(T, n_zones, 30)` strictly causally."""
        obs = np.asarray(observations, dtype=np.float64)
        base, temp, outside, supply, below, above, est_occ = self._extract_instantaneous(obs)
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
            ),
            axis=-1,
        )
        return np.concatenate((base, extra), axis=-1)

    def transform_step(self, obs_1d: np.ndarray) -> np.ndarray:
        """Stateful single-step encoder `(obs_dim,)` -> `(n_zones, 30)` matching `transform_episode`."""
        obs = np.asarray(obs_1d, dtype=np.float64)[None, :]
        base, temp, outside, supply, below, above, est_occ = self._extract_instantaneous(obs)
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
            ),
            axis=-1,
        )
        return np.concatenate((base[0], extra), axis=-1)


def build_thermal_boosting_v4_policy_class(
    *,
    model_path: str | Path | None = None,
    expected_model_sha256: str | None = None,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    residual_scale: float = 1.0,
    max_delta_k: float | None = None,
    min_model_updates: int | None = None,
    policy_name: str = "thermal_boosting_v4",
) -> type:
    """Create Gen-3 `FastThermalLoadPolicy` augmented with bounded Pure-NumPy V4 Residual GBDT."""
    cfg = resolve_thermal_teacher_config(teacher_config)
    cfg_sha = canonical_config_sha256(cfg)

    loaded_model: CompiledResidualForestV4 | None = None
    resolved_model_path: Path | None = None
    model_sha: str | None = None
    if model_path is not None:
        resolved_model_path = Path(model_path).resolve()
        model_sha = sha256_file(resolved_model_path)
        if expected_model_sha256 and model_sha != expected_model_sha256:
            raise ValueError(
                f"Model SHA-256 mismatch for {resolved_model_path}: "
                f"expected {expected_model_sha256}, got {model_sha}"
            )
        loaded_model = CompiledResidualForestV4.load(resolved_model_path)

    eff_scale = float(residual_scale)
    eff_max_delta = float(
        (loaded_model.max_delta_k if loaded_model is not None else DEFAULT_MAX_DELTA_K)
        if max_delta_k is None
        else max_delta_k
    )
    eff_min_updates = int(
        (loaded_model.min_model_updates if loaded_model is not None else DEFAULT_MIN_MODEL_UPDATES)
        if min_model_updates is None
        else min_model_updates
    )
    if not np.isfinite(eff_scale) or eff_scale < 0.0:
        raise ValueError(f"Invalid residual_scale: {residual_scale!r}")
    if not np.isfinite(eff_max_delta) or eff_max_delta <= 0.0:
        raise ValueError(f"Invalid max_delta_k: {eff_max_delta!r}")
    if eff_min_updates < 0:
        raise ValueError(f"Invalid min_model_updates: {eff_min_updates!r}")

    class ThermalBoostingV4Policy(FastThermalLoadPolicy):
        name = policy_name
        last_instance = None

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None) -> None:
            super().__init__(building_meta_data, action_spec, config=cfg)
            self._action_spec = action_spec
            self.model = loaded_model
            self.model_path = resolved_model_path
            self.model_sha256 = model_sha
            self.teacher_config_sha256 = cfg_sha
            self.residual_scale = eff_scale
            self.max_delta_k = eff_max_delta
            self.min_model_updates = eff_min_updates
            if loaded_model is not None:
                self.encoder: ThermalZoneFeatureEncoderV4 | None = ThermalZoneFeatureEncoderV4(
                    building_meta_data, feature_version=loaded_model.feature_version
                )
                enc_pos = {vav_id: idx for idx, vav_id in enumerate(self.encoder.zones)}
                self._policy_to_encoder = np.array(
                    [enc_pos.get(z["vav_id"], -1) for z in self.zones], dtype=int
                )
                self._mapped_mask = self._policy_to_encoder >= 0
            else:
                self.encoder = None
                self._policy_to_encoder = np.empty(0, dtype=int)
                self._mapped_mask = np.empty(0, dtype=bool)
            self.action_calls = 0
            self.prediction_steps = 0
            self.tree_active_steps = 0
            self.fallback_steps = 0
            type(self).last_instance = self

        def reset(self) -> None:
            super().reset()
            if getattr(self, "encoder", None) is not None:
                self.encoder.reset()
            self.action_calls = 0
            self.prediction_steps = 0
            self.tree_active_steps = 0
            self.fallback_steps = 0

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            obs_f64 = np.asarray(obs, dtype=float)
            if not np.isfinite(obs_f64).all():
                raise ValueError("Nonfinite observation")
            self.action_calls += 1
            temperature = obs_f64[self.t_indices] * self._zone_std + self._zone_mean
            now, free = self._update(temperature)

            free_for_alloc = free
            if self.model is not None and self.encoder is not None:
                try:
                    features = self.encoder.transform_step(obs_f64)
                    if self.residual_scale != 0.0 and self.model_updates >= self.min_model_updates:
                        r_hat_enc = self.model.predict(features, max_delta_k=self.max_delta_k)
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
                        self.tree_active_steps += 1
                except (ValueError, FloatingPointError):
                    self.fallback_steps += 1
                    free_for_alloc = free

            sl, sh, comfort, soon = self._effective_schedule_band(obs_f64)
            bands = []
            for zone in self.zones:
                lo, hi = self._zone_sensor_band(obs_f64, zone, sl, sh)
                if not comfort and soon:
                    lo, hi = max(lo, sl), min(hi, sh)
                margin = 0.25 if comfort or soon else 0.1
                bands.append((lo + margin, hi - margin))
            bands_arr = np.asarray(bands)

            a = np.full(self.n_continuous, -1.0, np.float32)
            d = np.zeros(self.n_discrete, np.int32)
            for j in self.recirculation_indices:
                a[j] = 1.0
            tw = float(obs_f64[self.tw_idx]) if self.tw_idx is not None else 310.0
            need_water = False
            for ctrl, inds in zip(self.ahu_controllers, self.groups):
                if not len(inds):
                    continue
                result = self._allocate(
                    ctrl,
                    inds,
                    now[inds],
                    free_for_alloc[inds],
                    bands_arr[inds, 0],
                    bands_arr[inds, 1],
                    tw,
                    float(obs_f64[ctrl["oat_idx"]]),
                )
                if result is None:
                    continue
                setpoint, pressure, recirc, damper, valve, _pred = result
                d[ctrl["run_discrete_idx"]] = 1
                a[ctrl["temp_idx"]] = (setpoint - 295.0) / 10.0
                a[ctrl["pressure_idx"]] = pressure / 1000.0 - 1.0
                a[ctrl["recirc_idx"]] = 2.0 * recirc - 1.0
                a[[z["damper_idx"] for z in ctrl["zones"]]] = 2.0 * damper - 1.0
                a[[z["reheat_idx"] for z in ctrl["zones"]]] = 2.0 * valve - 1.0
                need_water |= bool(np.max(valve, initial=0.0) > 1e-6)
            if self.water_temp_idx is not None:
                a[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                a[self.water_pressure_idx] = 1.0 if need_water else -1.0
            d[self.water_discrete_idx] = int(need_water)
            action = {"continuous_action": np.clip(a, -1.0, 1.0), "discrete_action": d}
            self.history.append(({k: v.copy() for k, v in action.items()}, obs_f64.copy()))
            self.diagnostic = {
                "now": now,
                "free": free,
                "free_corrected": free_for_alloc,
                "theta": self.theta.copy(),
            }
            return action

    return ThermalBoostingV4Policy


WEEKDAY_ELEC_PRICE_USD_KWH: tuple[float, ...] = (
    0.16, 0.16, 0.16, 0.16, 0.16, 0.16,
    0.18, 0.18, 0.18, 0.18, 0.18, 0.18,
    0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
    0.16, 0.16, 0.16, 0.16, 0.16,
)
WEEKEND_ELEC_PRICE_USD_KWH: tuple[float, ...] = (0.16,) * 24
ELEC_CARBON_KG_KWH: tuple[float, ...] = (
    0.08820, 0.08779, 0.08788, 0.08783, 0.08800, 0.08820,
    0.08971, 0.09398, 0.09886, 0.10079, 0.10139, 0.10178,
    0.10259, 0.10344, 0.10414, 0.10474, 0.10207, 0.09704,
    0.09358, 0.09246, 0.09173, 0.09069, 0.08977, 0.08900,
)
GAS_PRICE_USD_KWH = 7.75 / 293.071
GAS_CARBON_KG_KWH = 53.06 / 293.071
C_ELEC_KW_PER_AHU = 80.0
C_GAS_KW_PER_AHU = 205.0

FINE_SUPPLY_SETPOINTS_K: tuple[float, ...] = (
    285.0, 287.0, 289.0, 291.0, 293.0, 295.0, 297.0, 299.0, 301.0, 303.0, 305.0
)
COARSE_SUPPLY_SETPOINTS_K: tuple[float, ...] = (285.0, 288.0, 291.0, 294.0, 297.0, 305.0)


@dataclass(frozen=True)
class ThermalBoostingV5Config:
    """Physics-aligned Energy/Carbon allocator + multi-forest ensemble knobs on top of V4."""

    # Residual ensemble controls
    ensemble_mode: str = "fixed"  # "fixed" | "oat_gated"
    secondary_weight: float = 0.5  # weight on secondary model in "fixed" mode
    oat_gate_low_c: float = 5.0   # <= low_c: 100% primary (HGB); >= high_c: 100% secondary (LGBM)
    oat_gate_high_c: float = 20.0

    # Allocator & physical fidelity upgrades (Tier 1)
    fine_setpoints: bool = True
    cooling_cop: float = 3.5
    comfort_margin_k: float = 0.10
    eco_margin_k: float = 0.0
    modulate_water_pressure: bool = True
    min_water_pressure_bar: float = 0.5
    min_water_valve: float = 1e-3

    # Reward-aligned cost & occupancy-aware zero-regret idling (Tier 2)
    reward_aligned_cost: bool = False
    occupancy_aware: bool = False
    eco_cost_weight: float = 0.05   # comfort weight when unoccupied & not pre-conditioning (0.0 = full idle)
    precond_cost_weight: float = 0.70
    preheat_lead_hours: float = 1.5
    cold_preheat_lead_hours: float = 2.0

    # V5.1 levers (neutral defaults preserve exact V5 behavior)
    post_departure_idle: bool = False
    post_departure_min_hour: float = 13.0
    adaptive_precond: bool = False
    preheat_blend_override: float | None = None
    precool_blend_override: float | None = None
    max_cold_preheat_hours: float = 3.0
    max_warm_precool_hours: float = 0.75
    dynamic_water_temp: bool = False
    max_water_temp_boost_k: float = 30.0
    water_boost_shortfall_k: float = 0.30
    pressure_caps_pa: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pressure_caps_pa"] = list(self.pressure_caps_pa)
        return d

    def config_sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def build_thermal_boosting_v5_policy_class(
    *,
    model_path: str | Path | None = None,
    expected_model_sha256: str | None = None,
    secondary_model_path: str | Path | None = None,
    expected_secondary_sha256: str | None = None,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    v5_config: ThermalBoostingV5Config | Mapping[str, Any] | None = None,
    residual_scale: float = 1.0,
    max_delta_k: float | None = None,
    min_model_updates: int | None = None,
    policy_name: str = "thermal_boosting_v5",
) -> type:
    """Gen-3 V5: Energy/Carbon-aligned allocator + Occupancy-aware idling + Multi-Forest Residual GBDT."""
    cfg = resolve_thermal_teacher_config(teacher_config)
    cfg_sha = canonical_config_sha256(cfg)
    if v5_config is None:
        v5 = ThermalBoostingV5Config()
    elif isinstance(v5_config, ThermalBoostingV5Config):
        v5 = v5_config
    else:
        v5 = ThermalBoostingV5Config(**dict(v5_config))

    if v5.ensemble_mode not in ("fixed", "oat_gated"):
        raise ValueError(f"Unsupported ensemble_mode: {v5.ensemble_mode!r}")

    loaded_model: CompiledResidualForestV4 | None = None
    resolved_model_path: Path | None = None
    model_sha: str | None = None
    if model_path is not None:
        resolved_model_path = Path(model_path).resolve()
        model_sha = sha256_file(resolved_model_path)
        if expected_model_sha256 and model_sha != expected_model_sha256:
            raise ValueError(
                f"Model SHA-256 mismatch for {resolved_model_path}: "
                f"expected {expected_model_sha256}, got {model_sha}"
            )
        loaded_model = CompiledResidualForestV4.load(resolved_model_path)

    loaded_secondary: CompiledResidualForestV4 | None = None
    resolved_secondary_path: Path | None = None
    secondary_sha: str | None = None
    if secondary_model_path is not None:
        resolved_secondary_path = Path(secondary_model_path).resolve()
        secondary_sha = sha256_file(resolved_secondary_path)
        if expected_secondary_sha256 and secondary_sha != expected_secondary_sha256:
            raise ValueError(
                f"Secondary model SHA-256 mismatch for {resolved_secondary_path}: "
                f"expected {expected_secondary_sha256}, got {secondary_sha}"
            )
        loaded_secondary = CompiledResidualForestV4.load(resolved_secondary_path)
        if loaded_model is not None and loaded_secondary.feature_version != loaded_model.feature_version:
            raise ValueError("Primary and secondary V4 forest feature_version mismatch")

    eff_scale = float(residual_scale)
    eff_max_delta = float(
        (loaded_model.max_delta_k if loaded_model is not None else DEFAULT_MAX_DELTA_K)
        if max_delta_k is None
        else max_delta_k
    )
    eff_min_updates = int(
        (loaded_model.min_model_updates if loaded_model is not None else DEFAULT_MIN_MODEL_UPDATES)
        if min_model_updates is None
        else min_model_updates
    )
    setpoints_arr = np.array(
        FINE_SUPPLY_SETPOINTS_K if v5.fine_setpoints else COARSE_SUPPLY_SETPOINTS_K,
        dtype=np.float64,
    )
    if v5.pressure_caps_pa:
        caps_list = sorted({float(np.clip(p, MIN_STATIC_PRESSURE_PA, STATIC_PRESSURE_MAX_PA)) for p in v5.pressure_caps_pa} | {STATIC_PRESSURE_MAX_PA})
        caps_arr = np.array(caps_list, dtype=np.float64)
        cand_setpoints = np.repeat(setpoints_arr, len(caps_arr))
        cand_caps: np.ndarray | None = np.tile(caps_arr, len(setpoints_arr))
    else:
        cand_setpoints = setpoints_arr
        cand_caps = None
    oat_feat_idx = FEATURE_NAMES_V4_THERMAL.index("outdoor_temperature_c")

    class ThermalBoostingV5Policy(FastThermalLoadPolicy):
        name = policy_name
        last_instance = None

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None) -> None:
            super().__init__(building_meta_data, action_spec, config=cfg)
            self._action_spec = action_spec
            self.v5 = v5
            self.model = loaded_model
            self.secondary_model = loaded_secondary
            self.model_path = resolved_model_path
            self.secondary_model_path = resolved_secondary_path
            self.model_sha256 = model_sha
            self.secondary_sha256 = secondary_sha
            self.teacher_config_sha256 = cfg_sha
            self.residual_scale = eff_scale
            self.max_delta_k = eff_max_delta
            self.min_model_updates = eff_min_updates
            self.num_occupants_idx = self._name_to_idx.get("num_occupants")
            self._occ_normalized_125 = False
            self._last_day_idx: int | None = None
            self._had_occupants_today = False
            if loaded_model is not None:
                self.encoder: ThermalZoneFeatureEncoderV4 | None = ThermalZoneFeatureEncoderV4(
                    building_meta_data, feature_version=loaded_model.feature_version
                )
                enc_pos = {vav_id: idx for idx, vav_id in enumerate(self.encoder.zones)}
                self._policy_to_encoder = np.array(
                    [enc_pos.get(z["vav_id"], -1) for z in self.zones], dtype=int
                )
                self._mapped_mask = self._policy_to_encoder >= 0
            else:
                self.encoder = None
                self._policy_to_encoder = np.empty(0, dtype=int)
                self._mapped_mask = np.empty(0, dtype=bool)
            self.action_calls = 0
            self.prediction_steps = 0
            self.tree_active_steps = 0
            self.fallback_steps = 0
            self.idle_steps = 0
            type(self).last_instance = self

        def reset(self) -> None:
            super().reset()
            if getattr(self, "encoder", None) is not None:
                self.encoder.reset()
            self._occ_normalized_125 = False
            self._last_day_idx = None
            self._had_occupants_today = False
            self.action_calls = 0
            self.prediction_steps = 0
            self.tree_active_steps = 0
            self.fallback_steps = 0
            self.idle_steps = 0

        def _time_and_occupancy(
            self,
            obs_f64: np.ndarray,
            comfort_now: bool,
            comfort_soon: bool,
            mean_oat_k: float,
            temperature: np.ndarray,
        ) -> tuple[int, float, bool, bool, bool, float]:
            angle_h = float(np.arctan2(obs_f64[self.hod_sin_idx], obs_f64[self.hod_cos_idx]))
            if angle_h < 0.0:
                angle_h += 2.0 * np.pi
            hour_float = angle_h * 24.0 / (2.0 * np.pi)
            hour_idx = int(np.floor(hour_float)) % 24
            day_idx = self._cyclic_to_index(obs_f64[self.dow_sin_idx], obs_f64[self.dow_cos_idx], 7)
            is_weekend = day_idx >= 5

            if self._last_day_idx is None or day_idx != self._last_day_idx:
                self._last_day_idx = day_idx
                self._had_occupants_today = False

            if self.num_occupants_idx is not None:
                raw_occ = float(obs_f64[self.num_occupants_idx])
                if raw_occ < -0.05:
                    self._occ_normalized_125 = True
                est_occ = (
                    max(0.0, raw_occ * 126.0 + 125.0)
                    if self._occ_normalized_125
                    else max(0.0, raw_occ)
                )
                occupied_now = est_occ >= 0.5
            else:
                occupied_now = comfort_now

            if occupied_now:
                self._had_occupants_today = True

            if self.v5.adaptive_precond:
                c_lo, c_hi = float(self.comfort_temp_window[0]), float(self.comfort_temp_window[1])
                cold_def = max(0.0, c_lo - float(np.min(temperature))) if len(temperature) else 0.0
                hot_def = max(0.0, float(np.max(temperature)) - c_hi) if len(temperature) else 0.0
                heat_lead = (
                    float(np.clip(0.35 + 0.35 * cold_def, 0.35, self.v5.max_cold_preheat_hours))
                    if cold_def > 0.2
                    else 0.25
                )
                cool_lead = (
                    float(np.clip(0.25 + 0.20 * hot_def, 0.25, self.v5.max_warm_precool_hours))
                    if hot_def > 0.2
                    else 0.25
                )
                eff_lead = max(heat_lead, cool_lead)
                precond_active = (
                    (not is_weekend)
                    and (not comfort_now)
                    and ((self.morning_start_hour - eff_lead) <= hour_float < self.morning_start_hour)
                )
                pre_ramp = (
                    float(
                        np.clip(
                            (hour_float - (self.morning_start_hour - eff_lead)) / max(eff_lead, 0.25),
                            0.0,
                            1.0,
                        )
                    )
                    if precond_active
                    else 0.0
                )
            else:
                eff_lead = (
                    self.v5.cold_preheat_lead_hours
                    if mean_oat_k < 273.15
                    else self.v5.preheat_lead_hours
                )
                morning_preheat = (
                    (not is_weekend)
                    and (not comfort_now)
                    and ((self.morning_start_hour - eff_lead) <= hour_float < self.morning_start_hour)
                )
                precond_active = (not comfort_now) and (comfort_soon or morning_preheat)
                pre_ramp = 1.0
                if morning_preheat and not comfort_soon:
                    pre_ramp = float(
                        np.clip(
                            (hour_float - (self.morning_start_hour - eff_lead)) / max(eff_lead, 0.25),
                            0.0,
                            1.0,
                        )
                    )
            return hour_idx, hour_float, is_weekend, occupied_now, precond_active, pre_ramp

        def _reward_weights_per_watt(self, hour_idx: int, is_weekend: bool) -> tuple[float, float]:
            p_e = WEEKEND_ELEC_PRICE_USD_KWH[hour_idx] if is_weekend else WEEKDAY_ELEC_PRICE_USD_KWH[hour_idx]
            c_e = ELEC_CARBON_KG_KWH[hour_idx]
            k_ahu = max(int(self.n_ahu), 1)
            max_cost = k_ahu * (C_ELEC_KW_PER_AHU * p_e + C_GAS_KW_PER_AHU * GAS_PRICE_USD_KWH)
            max_carb = k_ahu * (C_ELEC_KW_PER_AHU * c_e + C_GAS_KW_PER_AHU * GAS_CARBON_KG_KWH)
            w_elec = 0.2 * (p_e / max_cost + c_e / max_carb) / 1000.0
            w_gas = 0.2 * (GAS_PRICE_USD_KWH / max_cost + GAS_CARBON_KG_KWH / max_carb) / 1000.0
            return w_elec, w_gas

        def _allocate_v5(
            self,
            inds: np.ndarray,
            now: np.ndarray,
            free: np.ndarray,
            lower: np.ndarray,
            upper: np.ndarray,
            tw: float,
            oat: float,
            *,
            comfort_weight: float,
            w_elec: float,
            w_gas: float,
        ) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray] | None:
            if comfort_weight <= 0.0:
                return None

            n_cand = len(cand_setpoints)
            b = self.theta[inds, 1] / 1000.0
            target = np.clip(free, lower, upper)
            request = (target - free) / b
            flow = np.full((n_cand, len(inds)), 0.0632455532)
            recirc = np.full(n_cand, 0.7)
            heat_gap = max(0.5, min(tw, 308.15) - float(np.max(lower)))
            for _ in range(2):
                ret = np.array([float(np.dot(row, now) / max(row.sum(), 1e-8)) for row in flow])
                mixed = recirc * ret + (1.0 - recirc) * oat
                ts = np.minimum(cand_setpoints, mixed)
                mask = (oat < ret) & (oat <= cand_setpoints) & (cand_setpoints < 0.7 * ret + 0.3 * oat)
                if np.any(mask):
                    recirc[mask] = np.clip((cand_setpoints[mask] - oat) / (ret[mask] - oat), 0.0, 0.7)
                    mixed[mask] = recirc[mask] * ret[mask] + (1.0 - recirc[mask]) * oat
                    ts[mask] = np.minimum(cand_setpoints[mask], mixed[mask])
                heat_flow = np.maximum(request, 0.0) / (1206.0 * heat_gap)
                water_max = 125.4 * np.sqrt(20.0) * np.maximum(tw - ts, 0.0)
                peak_flow = water_max / (1206.0 * np.maximum(min(tw, 308.15) - ts, 0.1))
                heat_flow = np.minimum(heat_flow[None, :], peak_flow[:, None])
                cool_gap = np.maximum(upper[None, :] - ts[:, None], 0.1)
                cool_flow = np.maximum(-request, 0.0)[None, :] / (1206.0 * cool_gap)
                wanted = np.maximum(heat_flow, cool_flow)
                pressure = np.array(
                    [float(np.clip(2000.0 * (row.max(initial=0.0) / 2.0) ** 2, 200.0, 2000.0)) for row in wanted]
                )
                if cand_caps is not None:
                    pressure = np.minimum(pressure, cand_caps)
                maximum = 2.0 * np.sqrt(pressure / 2000.0)
                flow = np.clip(wanted, 0.1 * maximum[:, None], maximum[:, None])

            g = 1206.0 * flow
            coil = np.maximum((lower - free)[None, :] / b[None, :] + g * (lower[None, :] - ts[:, None]), 0.0)
            coil_cap = np.minimum(
                125.4 * np.sqrt(20.0) * np.maximum(tw - ts, 0.0)[:, None],
                g * np.maximum(min(tw, 308.15) - ts, 0.0)[:, None],
            )
            coil = np.minimum(coil, coil_cap)
            pred = (free[None, :] + b[None, :] * (coil + g * ts[:, None])) / (1.0 + b[None, :] * g)
            fan = flow.sum(axis=1) * pressure * (2.0 - recirc) / 0.9
            cooling = np.maximum(mixed - ts, 0.0) * g.sum(axis=1) / self.v5.cooling_cop

            dev_off = np.maximum(lower - free, 0.0) + np.maximum(free - upper, 0.0)
            dev_on = np.maximum(lower[None, :] - pred, 0.0) + np.maximum(pred - upper[None, :], 0.0)

            if self.v5.reward_aligned_cost:
                n_tot_zones = max(len(self.zones), 1)
                c_scale = comfort_weight * 0.6 / n_tot_zones
                sf_off = (dev_off / 5.0 + (np.maximum(dev_off - 5.0, 0.0) / 5.0) ** 2).sum()
                sf_on = (dev_on / 5.0 + (np.maximum(dev_on - 5.0, 0.0) / 5.0) ** 2).sum(axis=1)
                cost_off = float(c_scale * sf_off)
                costs = c_scale * sf_on + w_elec * (fan + cooling) + w_gas * coil.sum(axis=1)
            else:
                cost_off = float(
                    comfort_weight * (dev_off + np.maximum(dev_off - 5.0, 0.0) ** 2 / 5.0).sum()
                )
                costs = (
                    comfort_weight * (dev_on + np.maximum(dev_on - 5.0, 0.0) ** 2 / 5.0).sum(axis=1)
                    + (fan + cooling) / 6000.0
                    + coil.sum(axis=1) / 10000.0
                )

            choice = int(np.argmin(np.r_[cost_off, costs])) - 1
            if choice < 0:
                return None
            valve = coil[choice] / max(125.4 * np.sqrt(20.0) * max(tw - ts[choice], 0.0), 1e-8)
            return (
                float(cand_setpoints[choice]),
                float(pressure[choice]),
                float(recirc[choice]),
                flow[choice] / maximum[choice],
                valve,
                pred[choice],
            )

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            obs_f64 = np.asarray(obs, dtype=float)
            if not np.isfinite(obs_f64).all():
                raise ValueError("Nonfinite observation")
            self.action_calls += 1
            temperature = obs_f64[self.t_indices] * self._zone_std + self._zone_mean
            now, free = self._update(temperature)

            free_for_alloc = free
            if self.model is not None and self.encoder is not None:
                try:
                    features = self.encoder.transform_step(obs_f64)
                    if self.residual_scale != 0.0 and self.model_updates >= self.min_model_updates:
                        r1 = self.model.predict_raw(features)
                        if self.secondary_model is not None:
                            r2 = self.secondary_model.predict_raw(features)
                            if self.v5.ensemble_mode == "oat_gated":
                                oat_c = features[:, oat_feat_idx]
                                span = max(self.v5.oat_gate_high_c - self.v5.oat_gate_low_c, 1e-6)
                                w2 = np.clip((oat_c - self.v5.oat_gate_low_c) / span, 0.0, 1.0)
                                r_raw = (1.0 - w2) * r1 + w2 * r2
                            else:
                                w2_s = float(np.clip(self.v5.secondary_weight, 0.0, 1.0))
                                r_raw = (1.0 - w2_s) * r1 + w2_s * r2
                        else:
                            r_raw = r1
                        r_hat_enc = np.clip(r_raw, -self.max_delta_k, self.max_delta_k)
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
                        self.tree_active_steps += 1
                except (ValueError, FloatingPointError):
                    self.fallback_steps += 1
                    free_for_alloc = free

            sl, sh, comfort, soon = self._effective_schedule_band(obs_f64)
            oats = [float(obs_f64[c["oat_idx"]]) for c in self.ahu_controllers if c.get("oat_idx") is not None]
            mean_oat_k = float(np.mean(oats)) if oats else 290.0
            hour_idx, hour_float, is_weekend, occupied_now, precond_active, pre_ramp = self._time_and_occupancy(
                obs_f64, comfort, soon, mean_oat_k, temperature
            )
            w_elec, w_gas = self._reward_weights_per_watt(hour_idx, is_weekend)

            post_depart_now = (
                self.v5.post_departure_idle
                and self._had_occupants_today
                and (not occupied_now)
                and (hour_float >= self.v5.post_departure_min_hour)
            )

            if self.v5.occupancy_aware:
                if occupied_now:
                    comfort_weight = 1.0
                elif post_depart_now:
                    comfort_weight = self.v5.eco_cost_weight
                elif precond_active:
                    comfort_weight = self.v5.precond_cost_weight
                elif comfort and soon:
                    comfort_weight = 0.8
                else:
                    comfort_weight = self.v5.eco_cost_weight
            else:
                comfort_weight = 1.0

            if comfort_weight <= 0.0:
                self.idle_steps += 1

            c_lo, c_hi = float(self.comfort_temp_window[0]), float(self.comfort_temp_window[1])
            e_lo, e_hi = float(self.eco_temp_window[0]), float(self.eco_temp_window[1])
            if self.v5.adaptive_precond:
                if precond_active:
                    ph_b = self.cfg.preheat_blend if self.v5.preheat_blend_override is None else self.v5.preheat_blend_override
                    pc_b = self.cfg.precool_blend if self.v5.precool_blend_override is None else self.v5.precool_blend_override
                    sl = e_lo + pre_ramp * ph_b * max(0.0, c_lo - e_lo)
                    sh = e_hi - pre_ramp * pc_b * max(0.0, e_hi - c_hi)
                elif not comfort:
                    sl, sh = e_lo, e_hi
            elif precond_active and not soon:
                sl = e_lo + pre_ramp * self.cfg.preheat_blend * max(0.0, c_lo - e_lo)
                sh = e_hi - pre_ramp * self.cfg.precool_blend * max(0.0, e_hi - c_hi)

            bands = []
            for zone in self.zones:
                lo, hi = self._zone_sensor_band(obs_f64, zone, sl, sh)
                if precond_active:
                    lo, hi = max(lo, sl), min(hi, sh)
                margin = self.v5.comfort_margin_k if (comfort or precond_active) else self.v5.eco_margin_k
                margin = min(margin, max(0.0, 0.25 * (hi - lo)))
                bands.append((lo + margin, hi - margin))
            bands_arr = np.asarray(bands)

            a = np.full(self.n_continuous, -1.0, np.float32)
            d = np.zeros(self.n_discrete, np.int32)
            for j in self.recirculation_indices:
                a[j] = 1.0
            tw = float(obs_f64[self.tw_idx]) if self.tw_idx is not None else 310.0

            reheat_entries: list[tuple[list[int], np.ndarray]] = []
            max_valve_all = 0.0
            max_heat_shortfall = 0.0
            for ctrl, inds in zip(self.ahu_controllers, self.groups):
                if not len(inds):
                    continue
                result = self._allocate_v5(
                    inds,
                    now[inds],
                    free_for_alloc[inds],
                    bands_arr[inds, 0],
                    bands_arr[inds, 1],
                    tw,
                    float(obs_f64[ctrl["oat_idx"]]),
                    comfort_weight=comfort_weight,
                    w_elec=w_elec,
                    w_gas=w_gas,
                )
                if result is None:
                    continue
                setpoint, pressure, recirc, damper, valve, pred = result
                d[ctrl["run_discrete_idx"]] = 1
                a[ctrl["temp_idx"]] = (setpoint - 295.0) / 10.0
                a[ctrl["pressure_idx"]] = pressure / 1000.0 - 1.0
                a[ctrl["recirc_idx"]] = 2.0 * recirc - 1.0
                a[[z["damper_idx"] for z in ctrl["zones"]]] = 2.0 * damper - 1.0
                r_idxs = [z["reheat_idx"] for z in ctrl["zones"]]
                reheat_entries.append((r_idxs, valve))
                max_valve_all = max(max_valve_all, float(np.max(valve, initial=0.0)))
                max_heat_shortfall = max(
                    max_heat_shortfall,
                    float(np.max(np.maximum(bands_arr[inds, 0] - pred, 0.0), initial=0.0)),
                )

            need_water = max_valve_all > self.v5.min_water_valve
            water_temp_norm = -1.0
            if need_water:
                if (
                    self.v5.dynamic_water_temp
                    and max_valve_all >= 0.80
                    and max_heat_shortfall > self.v5.water_boost_shortfall_k
                ):
                    tw_sp = 310.0 + float(
                        np.clip(
                            25.0 * (max_heat_shortfall - self.v5.water_boost_shortfall_k),
                            0.0,
                            self.v5.max_water_temp_boost_k,
                        )
                    )
                    water_temp_norm = float(np.clip((tw_sp - 330.0) / 20.0, -1.0, 1.0))
                if self.v5.modulate_water_pressure:
                    wp = float(np.clip(20.0 * (max_valve_all ** 2), self.v5.min_water_pressure_bar, 20.0))
                    v_scale = float(np.sqrt(20.0 / wp))
                    wp_norm = wp / 10.0 - 1.0
                else:
                    v_scale = 1.0
                    wp_norm = 1.0
                for r_idxs, valve in reheat_entries:
                    v_mod = np.clip(valve * v_scale, 0.0, 1.0)
                    a[r_idxs] = 2.0 * v_mod - 1.0
            else:
                wp_norm = -1.0
                for r_idxs, _valve in reheat_entries:
                    a[r_idxs] = -1.0

            if self.water_temp_idx is not None:
                a[self.water_temp_idx] = np.float32(water_temp_norm)
            if self.water_pressure_idx is not None:
                a[self.water_pressure_idx] = np.float32(wp_norm)
            d[self.water_discrete_idx] = int(need_water)
            action = {"continuous_action": np.clip(a, -1.0, 1.0), "discrete_action": d}
            self.history.append(({k: v.copy() for k, v in action.items()}, obs_f64.copy()))
            self.diagnostic = {
                "now": now,
                "free": free,
                "free_corrected": free_for_alloc,
                "theta": self.theta.copy(),
                "comfort_weight": comfort_weight,
                "occupied_now": occupied_now,
                "water_pressure_norm": wp_norm,
                "water_temp_norm": water_temp_norm,
            }
            return action

    return ThermalBoostingV5Policy


# === Training & Validation Helpers (stripped from submission notebook 23) ===

TRAIN_20_PAIRS: tuple[tuple[str, str], ...] = (
    ("building_train_1", "atlanta_2"), ("building_train_1", "denver_7"),
    ("building_train_1", "fairbanks_1"), ("building_train_1", "phoenix_5"), ("building_train_1", "singapore_8"),
    ("building_train_2", "atlanta_3"), ("building_train_2", "denver_8"),
    ("building_train_2", "fairbanks_2"), ("building_train_2", "phoenix_6"), ("building_train_2", "singapore_1"),
    ("building_train_4", "atlanta_5"), ("building_train_4", "denver_2"),
    ("building_train_4", "fairbanks_4"), ("building_train_4", "phoenix_8"), ("building_train_4", "singapore_3"),
    ("building_train_5", "atlanta_6"), ("building_train_5", "denver_3"),
    ("building_train_5", "fairbanks_5"), ("building_train_5", "phoenix_1"), ("building_train_5", "singapore_4"),
)

HOLDOUT_10_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_7", "atlanta_8"), ("building_train_7", "denver_5"),
    ("building_train_7", "fairbanks_7"), ("building_train_7", "phoenix_3"), ("building_train_7", "singapore_6"),
    ("building_train_8", "atlanta_1"), ("building_train_8", "denver_6"),
    ("building_train_8", "fairbanks_8"), ("building_train_8", "phoenix_4"), ("building_train_8", "singapore_7"),
)

ALLOWED_TRAIN_BUILDINGS = frozenset(
    {"building_train_1", "building_train_2", "building_train_4", "building_train_5"}
)
FORBIDDEN_TRAIN_BUILDINGS = frozenset({"building_train_7", "building_train_8"})


def find_thermal_rollout_root(
    input_root: str | Path,
    explicit: str | Path | None = None,
) -> Path:
    """Locate `collected_thermal_train/` root containing `collection_report.json`."""
    if explicit is not None:
        root = Path(explicit).resolve()
        if (root / "collection_report.json").is_file():
            return root
        if any(root.glob(f"building_*/*/{THERMAL_TEACHER_POLICY_KEY}/thermal_residuals.npz")):
            return root
        raise FileNotFoundError(
            f"Missing collection_report.json or thermal_residuals.npz under {root}"
        )

    matches = sorted(
        {
            p.parent.resolve()
            for p in Path(input_root).rglob("collection_report.json")
            if json.loads(p.read_text(encoding="utf-8")).get("policy_key")
            == THERMAL_TEACHER_POLICY_KEY
        }
    )
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        full_matches = [
            m
            for m in matches
            if int(json.loads((m / "collection_report.json").read_text(encoding="utf-8")).get("num_scenarios", 0))
            == 20
        ]
        if len(full_matches) == 1:
            return full_matches[0]
    raise ValueError(
        f"Expected exactly 1 thermal rollout collection_report.json under {input_root}; "
        f"found {len(matches)}: {[str(m) for m in matches]}. Set ROLLOUT_ROOT explicitly."
    )


def load_verified_thermal_teacher_config(
    rollout_root: str | Path,
    *,
    expected_config_sha256: str = THERMAL_TEACHER_CONFIG_SHA256,
) -> tuple[AdaptivePlantConfig, str]:
    """Load and SHA-256 verify `teacher/best_config.json` from thermal rollout root."""
    root = Path(rollout_root).resolve()
    cfg_path = root / "teacher" / "best_config.json"
    if cfg_path.is_file():
        cfg = AdaptivePlantConfig.from_json(cfg_path)
    else:
        cfg = resolve_thermal_teacher_config(None)
    cfg_sha = canonical_config_sha256(cfg)
    if expected_config_sha256 and cfg_sha != expected_config_sha256:
        raise ValueError(
            f"Thermal teacher config SHA-256 mismatch: expected {expected_config_sha256}, got {cfg_sha}"
        )
    return cfg, cfg_sha


def save_verified_thermal_teacher_config(
    output_dir: str | Path,
    config: AdaptivePlantConfig | Mapping[str, Any] | None = None,
) -> Path:
    """Save canonical `teacher/best_config.json` for standalone downstream NB 22 / NB 23 verification."""
    folder = Path(output_dir) / "teacher"
    folder.mkdir(parents=True, exist_ok=True)
    cfg_path = folder / "best_config.json"
    cfg_path.write_text(canonical_config_json(config), encoding="utf-8")
    return cfg_path


def temporal_split_indices(
    steps: int,
    *,
    train_fraction: float = 0.8,
    purge_steps: int = 288,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    if not (0.0 < train_fraction < 1.0) or purge_steps < 0 or stride < 1:
        raise ValueError("Invalid temporal split arguments")
    cut = int(steps * train_fraction)
    fit_idx = np.arange(0, max(0, cut - int(purge_steps)), int(stride))
    val_idx = np.arange(cut, steps, int(stride))
    if len(fit_idx) == 0 or len(val_idx) == 0:
        raise ValueError("Episode too short for temporal split/purge")
    return fit_idx, val_idx


def iter_thermal_rollout_episodes(
    rollout_root: str | Path,
    *,
    expected_steps: int = 8640,
    expected_config_sha256: str = THERMAL_TEACHER_CONFIG_SHA256,
    require_all_20: bool = True,
) -> Iterator[dict[str, Any]]:
    """Stream validated Gen-3 thermal teacher episodes + 2-step residuals (zero holdout leakage)."""
    root = Path(rollout_root).resolve()
    for child in sorted(root.iterdir()):
        if child.is_dir() and child.name.startswith("building_") and child.name not in ALLOWED_TRAIN_BUILDINGS:
            raise ValueError(f"Holdout/unknown building directory under rollout root: {child.name}")

    report_path = root / "collection_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("policy_key") != THERMAL_TEACHER_POLICY_KEY:
            raise ValueError(f"Unexpected policy_key in collection_report.json: {report.get('policy_key')!r}")
        if expected_config_sha256 and report.get("teacher_config_sha256") != expected_config_sha256:
            raise ValueError(
                f"Rollout teacher_config_sha256 mismatch: {report.get('teacher_config_sha256')} != {expected_config_sha256}"
            )
        if int(report.get("steps", -1)) != expected_steps:
            raise ValueError(f"Rollout steps mismatch: {report.get('steps')} != {expected_steps}")
        entries = [(str(e["building"]), str(e["weather"])) for e in report.get("episodes", [])]
    else:
        entries = []
        for res_path in sorted(root.glob(f"building_*/*/{THERMAL_TEACHER_POLICY_KEY}/thermal_residuals.npz")):
            rel_parts = res_path.parent.relative_to(root).parts
            if len(rel_parts) == 3:
                entries.append((rel_parts[0], rel_parts[1]))

    if not entries:
        raise ValueError(f"No thermal rollout episodes found under {root}")

    leaked = [b for b, _ in entries if b not in ALLOWED_TRAIN_BUILDINGS]
    if leaked:
        raise ValueError(f"Holdout/unknown building leakage in thermal rollouts: {sorted(set(leaked))}")
    if len(set(entries)) != len(entries):
        raise ValueError("Duplicate (building, weather) pairs in thermal rollouts")
    if require_all_20 and (len(entries) != 20 or set(entries) != set(TRAIN_20_PAIRS)):
        raise ValueError(f"Expected exact 20 train pairs; got {len(entries)} episodes")

    for building, weather in entries:
        folder = (root / building / weather / THERMAL_TEACHER_POLICY_KEY).resolve()
        if not folder.is_relative_to(root):
            raise ValueError(f"Unsafe episode path: {folder}")
        meta = json.loads((folder / "rollout_metadata.json").read_text(encoding="utf-8"))
        if (meta.get("building"), meta.get("weather"), meta.get("policy_key")) != (
            building,
            weather,
            THERMAL_TEACHER_POLICY_KEY,
        ):
            raise ValueError(f"Rollout metadata mismatch in {folder}")
        if int(meta.get("num_steps", -1)) != expected_steps:
            raise ValueError(f"Incomplete rollout in {folder}: {meta.get('num_steps')} != {expected_steps}")
        if expected_config_sha256 and meta.get("teacher_config_sha256") not in (None, expected_config_sha256):
            raise ValueError(f"Episode teacher_config_sha256 mismatch in {folder}")

        bm = meta["building_metadata"]
        expected_zones = tuple(sorted(bm["zone_action_indices"]))
        with np.load(folder / "rollout.npz", allow_pickle=False) as npz:
            obs = np.asarray(npz["observations"], dtype=np.float32)
            rewards = np.asarray(npz["rewards"], dtype=np.float64)
        with np.load(folder / "thermal_residuals.npz", allow_pickle=False) as res:
            zone_ids = tuple(str(z) for z in res["zone_ids"].tolist())
            if zone_ids != expected_zones:
                raise ValueError(f"Residual zone_ids mismatch in {folder}")
            r_free_target = np.asarray(res["r_free_target"], dtype=np.float32)
            valid_mask = np.asarray(res["valid_mask"], dtype=bool)
        if r_free_target.shape != (expected_steps, len(expected_zones)) or not np.isfinite(r_free_target).all():
            raise ValueError(f"Invalid r_free_target shape/values in {folder}: {r_free_target.shape}")
        if valid_mask.shape != (expected_steps,):
            raise ValueError(f"Invalid valid_mask shape in {folder}: {valid_mask.shape}")

        yield {
            "building": building,
            "weather": weather,
            "steps": expected_steps,
            "metadata": bm,
            "observations": obs,
            "rewards": rewards,
            "r_free_target": r_free_target,
            "valid_mask": valid_mask,
        }


def build_v4_residual_dataset_from_rollouts(
    rollout_root: str | Path,
    *,
    expected_steps: int = 8640,
    expected_config_sha256: str = THERMAL_TEACHER_CONFIG_SHA256,
    require_all_20: bool = True,
    train_fraction: float = 0.8,
    purge_steps: int = 288,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Stream Gen-3 thermal rollouts into flat `(x_fit, y_fit, x_val, y_val)` float32 arrays."""
    x_fit_parts: list[np.ndarray] = []
    y_fit_parts: list[np.ndarray] = []
    x_val_parts: list[np.ndarray] = []
    y_val_parts: list[np.ndarray] = []
    episode_logs: list[dict[str, Any]] = []
    n_feat = len(FEATURE_NAMES_V4_THERMAL)

    for ep in iter_thermal_rollout_episodes(
        rollout_root,
        expected_steps=expected_steps,
        expected_config_sha256=expected_config_sha256,
        require_all_20=require_all_20,
    ):
        enc = ThermalZoneFeatureEncoderV4(ep["metadata"], feature_version=FEATURE_VERSION_V4)
        feats = enc.transform_episode(ep["observations"]).astype(np.float32, copy=False)
        r_free = ep["r_free_target"]
        valid_mask = ep["valid_mask"]
        fit_idx, val_idx = temporal_split_indices(
            len(feats), train_fraction=train_fraction, purge_steps=purge_steps, stride=stride
        )
        fit_idx = fit_idx[valid_mask[fit_idx]]
        val_idx = val_idx[valid_mask[val_idx]]
        if len(fit_idx) == 0 or len(val_idx) == 0:
            raise ValueError(f"No valid thermal residual rows in {ep['building']}/{ep['weather']}")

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
                    lc, rc = int(nodes["left"][u]), int(nodes["right"][u])
                    depths[lc] = depths[rc] = depths[u] + 1
                    stack.extend((lc, rc))
            depth = int(depths.max()) if n_nodes > 0 else 0
        max_depth = max(max_depth, depth)
        if n_nodes > 0 and (feat.min() < 0 or feat.max() >= n_features):
            raise ValueError("Compiled HGB feature_idx out of bounds")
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
        dec_type = str(node.get("decision_type", "<="))
        if dec_type != "<=":
            raise ValueError(f"Unsupported LightGBM decision_type: {dec_type!r}")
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


def feature_split_counts(forest: Mapping[str, Any], feature_names: tuple[str, ...]) -> dict[str, int]:
    n_nodes = len(forest["value"])
    if n_nodes == 0:
        return {name: 0 for name in feature_names}
    ids = np.arange(n_nodes, dtype=np.int32)
    is_internal = (forest["left"] != ids) | (forest["right"] != ids)
    counts = np.bincount(forest["feature_idx"][is_internal], minlength=len(feature_names))
    return {name: int(counts[i]) for i, name in enumerate(feature_names)}


def compute_residual_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(np.square(err))))
    ss_res = float(np.sum(np.square(err)))
    ss_tot = float(np.sum(np.square(yt - yt.mean())))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    zero_mae = float(np.mean(np.abs(yt)))
    zero_rmse = float(np.sqrt(np.mean(np.square(yt))))
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "zero_baseline_mae": zero_mae,
        "zero_baseline_rmse": zero_rmse,
        "mae_reduction_pct": (1.0 - mae / zero_mae) * 100.0 if zero_mae > 1e-12 else 0.0,
    }


def fit_v4_residual_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray | None = None,
    y_valid: np.ndarray | None = None,
    *,
    backend: str = "lightgbm",
    objective: str = "regression",
    huber_alpha: float = 0.10,
    max_iter: int = 350,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 31,
    max_depth: int = 6,
    min_samples_leaf: int = 300,
    l2_regularization: float = 20.0,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    max_delta_k: float = DEFAULT_MAX_DELTA_K,
    min_model_updates: int = DEFAULT_MIN_MODEL_UPDATES,
    random_state: int = 42,
) -> tuple[CompiledResidualForestV4, dict[str, Any]]:
    """Train 1-output Residual-Load GBDT (`lightgbm` L2/Huber or `hist_gbm` L2) & compile to pure NumPy."""
    fnames = FEATURE_NAMES_V4_THERMAL
    x_arr = np.asarray(x_train, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.float32).ravel()
    if x_arr.ndim != 2 or x_arr.shape[1] != len(fnames) or len(y_arr) != len(x_arr):
        raise ValueError("Invalid training arrays for fit_v4_residual_model")
    if not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all():
        raise ValueError("Nonfinite training arrays for fit_v4_residual_model")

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
        feature_version=FEATURE_VERSION_V4,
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
            f"Compiled residual forest diverged from {backend}/{objective} (max_abs_diff={max_diff:.6g})"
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
            "weighted": False,
        },
        "compiled_max_abs_diff": max_diff,
        "residual_metrics": metrics,
        "split_counts": feature_split_counts(forest, fnames),
    }
    return model, info


def evaluate_v4_gates(
    candidate_scores: Mapping[str, float],
    reference_scores: Mapping[str, float],
) -> dict[str, Any]:
    """Compute paired holdout retention & strict improvement gates vs `thermal_teacher`."""
    keys = sorted(set(candidate_scores) & set(reference_scores))
    if not keys:
        raise ValueError("No overlapping holdout scenarios")
    cand = np.array([candidate_scores[k] for k in keys], dtype=np.float64)
    ref = np.array([reference_scores[k] for k in keys], dtype=np.float64)
    deltas = cand - ref
    rel_deltas = deltas / np.maximum(ref, 1e-12)
    mean_cand, mean_ref = float(np.mean(cand)), float(np.mean(ref))
    rel_imp = (mean_ref - mean_cand) / max(mean_ref, 1e-12)
    wins = int(np.sum(cand < ref))
    worst_rel_reg = float(np.max(rel_deltas))
    loo = (
        [float(np.mean(np.delete(deltas, i))) for i in range(len(keys))]
        if len(keys) > 1
        else [mean_cand - mean_ref]
    )
    worst_loo = float(max(loo))

    passes_retention = bool(mean_cand <= mean_ref * 1.05 and worst_rel_reg <= 0.10)
    passes_improvement = bool(mean_cand < mean_ref and worst_rel_reg <= 0.08 and worst_loo < 0.0)
    return {
        "scenario_count": len(keys),
        "mean_candidate": mean_cand,
        "mean_reference": mean_ref,
        "mean_delta": mean_cand - mean_ref,
        "relative_improvement": rel_imp,
        "wins": wins,
        "worst_relative_regression": worst_rel_reg,
        "worst_leave_one_out_mean_delta": worst_loo,
        "passes_retention_gate": passes_retention,
        "passes_improvement_gate": passes_improvement,
    }


def _extract_metrics(summary: Mapping[str, Any], steps: int) -> dict[str, float]:
    total_reward = float(summary["total_reward"])
    if not np.isfinite(total_reward):
        raise ValueError("Nonfinite simulator total_reward")
    comfort = abs(float(summary.get("total_normalized_productivity_regret", 0.0))) / steps
    energy = float(summary.get("total_normalized_energy_cost", 0.0)) / steps
    carbon = float(summary.get("total_normalized_carbon_emission", 0.0)) / steps
    return {
        "total_reward": total_reward,
        "mean_reward": total_reward / steps,
        "score": abs(total_reward / steps),
        "comfort_regret": comfort,
        "energy_cost": energy,
        "carbon_emission": carbon,
    }


_FORK_V4_CTX: dict[str, Any] = {}


def _run_v4_eval_episode(
    *,
    comp_path: Path,
    out_path: Path,
    label: str,
    building: str,
    weather: str,
    steps: int,
    seed: int,
    policy_cls: type,
    residual_scale: float,
    max_delta_k: float,
    model_sha: str,
    teacher_config_sha: str,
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
        "residual_scale": float(residual_scale),
        "max_delta_k": float(max_delta_k),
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
        "model_sha256": model_sha,
        "teacher_config_sha256": teacher_config_sha,
        "from_receipt": False,
    }
    tmp = receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    tmp.replace(receipt_path)
    print(
        f"[DONE ] {label:22s} | {building}/{weather:11s} | score={row['score']:.6f} "
        f"(C={row['comfort_regret']:.4f} E={row['energy_cost']:.4f} Cb={row['carbon_emission']:.4f} "
        f"active={row['tree_active_steps']}/{steps} fb={row['fallback_steps']})",
        flush=True,
    )
    return row


def _fork_v4_worker(task: tuple[str, str, str, str]) -> tuple[str, str, str, dict[str, Any]]:
    label, building, weather, receipt_str = task
    ctx = _FORK_V4_CTX
    meta = ctx["policy_meta"][label]
    row = _run_v4_eval_episode(
        comp_path=ctx["comp_path"],
        out_path=ctx["out_path"],
        label=label,
        building=building,
        weather=weather,
        steps=ctx["steps"],
        seed=ctx["seed"],
        policy_cls=ctx["policy_classes"][label],
        residual_scale=meta["residual_scale"],
        max_delta_k=meta["max_delta_k"],
        model_sha=meta["model_sha256"],
        teacher_config_sha=ctx["teacher_config_sha"],
        receipt_path=Path(receipt_str),
        evaluator=ctx["evaluator"],
    )
    return label, building, weather, row


def run_v4_holdout_evaluation(
    *,
    comp_dir: str | Path,
    candidates: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    teacher_config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    scenarios: Sequence[Sequence[str]] = HOLDOUT_10_SCENARIOS,
    steps: int = 8640,
    seed: int = 42,
    resume: bool = True,
    num_workers: int = 4,
    evaluator: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate V4 candidates on holdout scenarios in parallel with atomic resume receipts."""
    comp_path = Path(comp_dir).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = resolve_thermal_teacher_config(teacher_config)
    cfg_sha = canonical_config_sha256(cfg)

    pairs: list[tuple[str, str]] = []
    for b, w in scenarios:
        b_s, w_s = str(b), str(w)
        if b_s not in FORBIDDEN_TRAIN_BUILDINGS:
            raise ValueError(f"Holdout evaluation expects buildings 7/8 only; got {b_s!r}")
        pairs.append((b_s, w_s))

    use_default_eval = evaluator is None
    if evaluator is None:
        from smart_buildings.evaluate import evaluate_policy_for_config
        evaluator = evaluate_policy_for_config

    policy_classes: dict[str, type] = {}
    policy_meta: dict[str, dict[str, Any]] = {}
    results_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    pending: list[tuple[str, str, str, str]] = []
    ordered_labels: list[str] = []

    cwd = Path.cwd()
    try:
        os.chdir(comp_path)
        for cand in candidates:
            label = str(cand["label"])
            raw_model_path = cand.get("model_path")
            raw_sec_path = cand.get("secondary_model_path")
            v5_cfg_raw = cand.get("v5_config")
            res_scale = float(cand.get("residual_scale", 0.0 if raw_model_path is None else 1.0))
            max_delta = float(cand.get("max_delta_k", DEFAULT_MAX_DELTA_K))
            min_upd = cand.get("min_model_updates")
            base_sha = sha256_file(raw_model_path) if raw_model_path is not None else "teacher_only"
            if v5_cfg_raw is not None or raw_sec_path is not None:
                v5_obj = (
                    v5_cfg_raw
                    if isinstance(v5_cfg_raw, ThermalBoostingV5Config)
                    else ThermalBoostingV5Config(**dict(v5_cfg_raw or {}))
                )
                sec_sha = sha256_file(raw_sec_path) if raw_sec_path is not None else "none"
                model_sha = hashlib.sha256(
                    f"{base_sha}:{sec_sha}:{v5_obj.config_sha256()}".encode("utf-8")
                ).hexdigest()
                policy_cls = build_thermal_boosting_v5_policy_class(
                    model_path=raw_model_path,
                    secondary_model_path=raw_sec_path,
                    teacher_config=cfg,
                    v5_config=v5_obj,
                    residual_scale=res_scale,
                    max_delta_k=max_delta,
                    min_model_updates=min_upd,
                    policy_name=label,
                )
            else:
                model_sha = base_sha
                policy_cls = build_thermal_boosting_v4_policy_class(
                    model_path=raw_model_path,
                    teacher_config=cfg,
                    residual_scale=res_scale,
                    max_delta_k=max_delta,
                    min_model_updates=min_upd,
                    policy_name=label,
                )
            ordered_labels.append(label)
            policy_classes[label] = policy_cls
            policy_meta[label] = {
                "model_path": str(Path(raw_model_path).resolve()) if raw_model_path else None,
                "model_filename": Path(raw_model_path).name if raw_model_path else None,
                "secondary_model_filename": Path(raw_sec_path).name if raw_sec_path else None,
                "model_sha256": model_sha,
                "residual_scale": res_scale,
                "max_delta_k": max_delta,
                "v5_config": (
                    v5_cfg_raw.to_dict()
                    if isinstance(v5_cfg_raw, ThermalBoostingV5Config)
                    else (dict(v5_cfg_raw) if v5_cfg_raw is not None else None)
                ),
            }
            receipt_dir = out_path / "receipts" / f"{label}_{model_sha[:12]}"
            receipt_dir.mkdir(parents=True, exist_ok=True)
            for building, weather in pairs:
                rcpt = receipt_dir / f"{building}__{weather}__s{steps}__seed{seed}.json"
                if resume and rcpt.is_file():
                    cached = json.loads(rcpt.read_text(encoding="utf-8"))
                    if (
                        cached.get("model_sha256") == model_sha
                        and cached.get("teacher_config_sha256") == cfg_sha
                        and cached.get("steps") == steps
                        and cached.get("seed") == seed
                        and float(cached.get("residual_scale", -1.0)) == res_scale
                        and float(cached.get("max_delta_k", -1.0)) == max_delta
                    ):
                        row = dict(cached)
                        row["policy"] = label
                        row["from_receipt"] = True
                        results_by_key[(label, building, weather)] = row
                        print(
                            f"[CACHE] {label:22s} | {building}/{weather:11s} | score={row['score']:.6f}",
                            flush=True,
                        )
                        continue
                pending.append((label, building, weather, str(rcpt)))

        can_fork = (
            int(num_workers) > 1
            and len(pending) > 1
            and use_default_eval
            and "fork" in multiprocessing.get_all_start_methods()
        )
        if can_fork:
            workers = min(int(num_workers), len(pending), os.cpu_count() or int(num_workers))
            print(f"Running {len(pending)} episodes across {workers} CPU workers (fork)...", flush=True)
            _FORK_V4_CTX.clear()
            _FORK_V4_CTX.update({
                "comp_path": comp_path,
                "out_path": out_path,
                "steps": steps,
                "seed": seed,
                "policy_classes": policy_classes,
                "policy_meta": policy_meta,
                "teacher_config_sha": cfg_sha,
                "evaluator": evaluator,
            })
            try:
                mp_ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                    futs = [pool.submit(_fork_v4_worker, t) for t in pending]
                    for fut in as_completed(futs):
                        lbl, bld, wth, row = fut.result()
                        results_by_key[(lbl, bld, wth)] = row
            finally:
                _FORK_V4_CTX.clear()
        else:
            for lbl, bld, wth, rcpt_str in pending:
                meta = policy_meta[lbl]
                row = _run_v4_eval_episode(
                    comp_path=comp_path,
                    out_path=out_path,
                    label=lbl,
                    building=bld,
                    weather=wth,
                    steps=steps,
                    seed=seed,
                    policy_cls=policy_classes[lbl],
                    residual_scale=meta["residual_scale"],
                    max_delta_k=meta["max_delta_k"],
                    model_sha=meta["model_sha256"],
                    teacher_config_sha=cfg_sha,
                    receipt_path=Path(rcpt_str),
                    evaluator=evaluator,
                )
                results_by_key[(lbl, bld, wth)] = row
    finally:
        os.chdir(cwd)

    rows = [results_by_key[(label, b, w)] for label in ordered_labels for b, w in pairs]
    with (out_path / "holdout10_per_scenario.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ref_label = ordered_labels[0]
    ref_map = {r["scenario"]: r["score"] for r in rows if r["policy"] == ref_label}
    summaries: list[dict[str, Any]] = []
    comparisons: dict[str, Any] = {}
    for label in ordered_labels:
        sub = [r for r in rows if r["policy"] == label]
        comp = evaluate_v4_gates({r["scenario"]: r["score"] for r in sub}, ref_map) if label != ref_label else None
        if comp is not None:
            comparisons[label] = comp
        summaries.append({
            "policy": label,
            "model_filename": policy_meta[label]["model_filename"],
            "residual_scale": policy_meta[label]["residual_scale"],
            "max_delta_k": policy_meta[label]["max_delta_k"],
            "mean_score": float(np.mean([r["score"] for r in sub])),
            "mean_comfort_regret": float(np.mean([r["comfort_regret"] for r in sub])),
            "mean_energy_cost": float(np.mean([r["energy_cost"] for r in sub])),
            "mean_carbon_emission": float(np.mean([r["carbon_emission"] for r in sub])),
            "wins_vs_ref": int(comp["wins"]) if comp is not None else 0,
            "worst_rel_regression": float(comp["worst_relative_regression"]) if comp is not None else 0.0,
            "worst_loo_delta": float(comp["worst_leave_one_out_mean_delta"]) if comp is not None else 0.0,
            "passes_improvement_gate": bool(comp["passes_improvement_gate"]) if comp is not None else False,
            "mean_tree_active_steps": float(np.mean([r["tree_active_steps"] for r in sub])),
            "total_fallback_steps": int(sum(r["fallback_steps"] for r in sub)),
            "model_sha256": policy_meta[label]["model_sha256"],
        })
    summaries.sort(key=lambda item: item["mean_score"])

    with (out_path / "holdout10_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    report = {
        "schema_version": 1,
        "status": "complete_holdout_10" if (steps == 8640 and len(pairs) == 10) else "smoke_only",
        "steps_per_episode": steps,
        "seed": seed,
        "reference_policy": ref_label,
        "teacher_config_sha256": cfg_sha,
        "policies": policy_meta,
        "summaries": summaries,
        "comparisons": comparisons,
    }
    (out_path / "holdout10_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
