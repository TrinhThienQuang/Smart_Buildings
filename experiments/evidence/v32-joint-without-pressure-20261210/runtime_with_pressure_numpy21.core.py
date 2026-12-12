"""Unqualified standalone controller core, not a submission artifact."""
from __future__ import annotations


# Source: smart_buildings/learning/adaptive_plant_policy.py
"""Physics-grounded adaptive Plant + Zone controller and direct-reward parametrization.

Pure NumPy + Python stdlib (safe for Kaggle Internet=Off inference).
Addresses three structural failure modes observed on holdout buildings:
1. Limit-cycle oscillation on low-thermal-mass buildings (e.g. building_train_8/phoenix_4):
   replaces raw worst-zone + instant 2|u|-1 pressure with blended zone aggregation,
   EMA/slew-rate damping on AHU supply temperature & static pressure, and hysteresis.
2. Cold-climate fan paradox (e.g. building_train_8/fairbanks_8):
   decouples heating static pressure from |u| when outside air is colder than zones,
   preventing high fan pressure from drawing excess freezing outside air and letting VAV
   reheat coils operate at high effectiveness without flooding zones with cold air.
3. Missing pre-conditioning:
   uses `comfort_mode_soon` (60 min lookahead) to ramp effective heating/cooling targets
   from eco toward comfort before occupancy arrives.
"""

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


@dataclass(frozen=True)
class AdaptivePlantConfig:
    """Optimizable parameter set for direct closed-loop reward optimization."""

    # Pre-conditioning & deadband shaping
    preheat_blend: float = 0.70
    precool_blend: float = 0.50
    comfort_margin_k: float = 0.30
    end_coast_k: float = 0.00

    # AHU error aggregation & damped PID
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

    # Split static pressure (cooling vs cold-climate heating)
    cool_pressure_gain: float = 0.85
    cool_pressure_ema_alpha: float = 0.40
    heat_pressure_base: float = 0.05
    heat_pressure_gain: float = 0.15
    heat_pressure_thresh_k: float = 2.0

    # Economizer & Zone VAVs
    econ_margin: float = 1.0
    zone_damper_cool_k: float = 2.2
    zone_damper_heat_k: float = 3.0
    heat_damper_thresh_k: float = 1.5
    reheat_full_k: float = 1.8
    reheat_bias_k: float = 0.20

    # Hot-water reset
    water_reset_full_k: float = 3.5
    water_effort_weight: float = 0.80
    water_effort_quantile: float = 0.25

    @classmethod
    def param_specs(cls) -> tuple[tuple[str, float, float], ...]:
        """(field_name, low, high) bounds for direct black-box reward optimization."""
        return (
            ("preheat_blend", 0.0, 1.0),
            ("precool_blend", 0.0, 1.0),
            ("comfort_margin_k", 0.0, 1.0),
            ("end_coast_k", 0.0, 0.8),
            ("worst_weight", 0.05, 1.0),
            ("kp_heat", 0.10, 0.80),
            ("kp_cool", 0.10, 0.80),
            ("ki", 0.0, 0.05),
            ("kd", 0.0, 0.40),
            ("u_ema_alpha", 0.15, 1.0),
            ("max_du_per_step", 0.08, 1.0),
            ("ahu_on_deadband_k", 0.0, 0.40),
            ("eco_ahu_on_deadband_k", 0.0, 1.0),
            ("cool_pressure_gain", 0.25, 1.5),
            ("cool_pressure_ema_alpha", 0.15, 1.0),
            ("heat_pressure_base", 0.0, 0.50),
            ("heat_pressure_gain", 0.0, 0.60),
            ("heat_pressure_thresh_k", 0.5, 5.0),
            ("econ_margin", 0.5, 2.0),
            ("zone_damper_cool_k", 0.8, 5.0),
            ("zone_damper_heat_k", 1.0, 6.0),
            ("heat_damper_thresh_k", 0.0, 4.0),
            ("reheat_full_k", 0.5, 4.0),
            ("reheat_bias_k", -0.2, 0.8),
            ("water_reset_full_k", 1.5, 7.0),
            ("water_effort_weight", 0.0, 1.2),
        )

    def to_vector(self) -> np.ndarray:
        return np.array([getattr(self, name) for name, _, _ in self.param_specs()], dtype=np.float64)

    @classmethod
    def from_vector(cls, vec: np.ndarray, base: "AdaptivePlantConfig | None" = None) -> "AdaptivePlantConfig":
        specs = cls.param_specs()
        if len(vec) != len(specs):
            raise ValueError(f"Expected {len(specs)} parameters, got {len(vec)}")
        kwargs = asdict(base or cls())
        for (name, lo, hi), val in zip(specs, vec):
            kwargs[name] = float(np.clip(val, lo, hi))
        return cls(**kwargs)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "AdaptivePlantConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: float(v) for k, v in data.items() if k in asdict(cls())})


class AdaptivePlantPolicy:
    """Building-agnostic adaptive HVAC Plant + Zone controller."""

    name = "adaptive_plant"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        config: AdaptivePlantConfig | dict[str, Any] | str | Path | None = None,
    ):
        self.metadata = building_meta_data
        self.action_spec = action_spec
        if isinstance(config, (str, Path)):
            self.cfg = AdaptivePlantConfig.from_json(config)
        elif isinstance(config, dict):
            self.cfg = AdaptivePlantConfig(**config)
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
    def _zone_sensor_band(obs: np.ndarray, zone: dict[str, Any], lo: float, hi: float) -> tuple[float, float]:
        lo_idx, hi_idx = zone["lo_idx"], zone["hi_idx"]
        z_lo = float(obs[lo_idx]) if lo_idx is not None else lo
        z_hi = float(obs[hi_idx]) if hi_idx is not None else hi
        if not np.isfinite(z_lo) or not np.isfinite(z_hi) or z_hi <= z_lo:
            return lo, hi
        return z_lo, z_hi

    def _effective_zone_band(
        self, obs: np.ndarray, zone: dict[str, Any], sched_lo: float, sched_hi: float,
        comfort_now: bool, comfort_soon: bool,
    ) -> tuple[float, float]:
        z_lo, z_hi = self._zone_sensor_band(obs, zone, sched_lo, sched_hi)
        # Preserve per-zone offset vs schedule while applying pre-conditioning & margin
        if not comfort_now and comfort_soon:
            z_lo = max(z_lo, sched_lo)
            z_hi = min(z_hi, sched_hi)
        if comfort_now or comfort_soon:
            margin = min(self.cfg.comfort_margin_k, max(0.0, 0.25 * (z_hi - z_lo)))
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
        f_outside = (mean_zone_k - target_k) / (mean_zone_k - oat_k)
        recirc = 1.0 - f_outside
        return float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))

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

            zone_temps: list[float] = []
            heat_errs: list[float] = []
            cool_errs: list[float] = []
            reheat_demands: list[float] = []

            for z in zones:
                t_k = self._denormalize_zone_temp(obs[z["temp_idx"]])
                zone_temps.append(t_k)
                z_lo, z_hi = self._effective_zone_band(obs, z, sched_lo, sched_hi, comfort_now, comfort_soon)
                err = self._deadband_error(t_k, z_lo, z_hi)
                heat_errs.append(max(0.0, err))
                cool_errs.append(max(0.0, -err))
                all_shortfalls.append(max(0.0, z_lo - t_k))

                # Zone damper & reheat
                if err < 0.0:
                    damper = min(1.0, (-err) / max(0.1, self.cfg.zone_damper_cool_k))
                elif err > 0.0:
                    damper = float(np.clip(
                        (err - self.cfg.heat_damper_thresh_k) / max(0.2, self.cfg.zone_damper_heat_k),
                        0.0, 1.0,
                    ))
                else:
                    damper = 0.0

                reheat_err = max(0.0, (z_lo + self.cfg.reheat_bias_k) - t_k) if (err > 0.0 or comfort_now or comfort_soon) else 0.0
                reheat = float(np.clip(reheat_err / max(0.1, self.cfg.reheat_full_k), 0.0, 1.0)) if err > -0.1 else 0.0
                reheat_demands.append(reheat)

                if z["damper_idx"] is not None:
                    continuous[z["damper_idx"]] = np.float32(2.0 * damper - 1.0)
                if z["reheat_idx"] is not None:
                    continuous[z["reheat_idx"]] = np.float32(2.0 * reheat - 1.0)

            mean_t = float(np.mean(zone_temps))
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

            # Slew-rate + EMA damping to prevent bang-bang oscillation on low-mass buildings
            du = float(np.clip(u_raw - st["u_smooth"], -self.cfg.max_du_per_step, self.cfg.max_du_per_step))
            u_target = st["u_smooth"] + du
            u = float(np.clip((1.0 - self.cfg.u_ema_alpha) * st["u_smooth"] + self.cfg.u_ema_alpha * u_target, -1.0, 1.0))
            st["u_smooth"] = u

            oat_k = float(obs[ctrl["oat_idx"]]) if ctrl["oat_idx"] is not None else None
            cold_ambient = oat_k is not None and np.isfinite(oat_k) and oat_k < mean_t - 1.0

            if u >= 0.0 and cold_ambient:
                # Heating in cold ambient: keep fan pressure low so 30% outside-air floor
                # doesn't flood zones with freezing air, ramping only on severe deficit.
                p_frac = float(np.clip(
                    self.cfg.heat_pressure_base + self.cfg.heat_pressure_gain * max(0.0, agg_heat - self.cfg.heat_pressure_thresh_k),
                    0.0, 1.0,
                ))
            else:
                p_frac = float(np.clip(abs(u) * self.cfg.cool_pressure_gain, 0.0, 1.0))

            p_frac = float(np.clip((1.0 - self.cfg.cool_pressure_ema_alpha) * st["p_smooth"] + self.cfg.cool_pressure_ema_alpha * p_frac, 0.0, 1.0))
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
                    self.cfg.water_effort_weight * float(np.quantile(heating_efforts, self.cfg.water_effort_quantile))
                    if heating_efforts
                    else 0.0
                )
                w_frac = float(np.clip(max(demand, sat), 0.0, 1.0))
                continuous[self.water_temp_idx] = np.float32(2.0 * w_frac - 1.0)
            else:
                continuous[self.water_temp_idx] = -1.0

        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = np.float32(1.0 if need_water else -1.0)
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = 1 if need_water else 0

        return {"continuous_action": continuous, "discrete_action": discrete}


# Source: smart_buildings/learning/thermal_load_policy.py
"""Causal zone-load identification and inverse air/water allocation.

The room sensor reports the start of the previous simulation interval. Model
updates therefore pair an observed temperature change with the action TWO
calls ago. No simulator objects, scenario identifiers or future weather enter
this controller. Only NumPy and the participant-facing metadata are required.
"""

from collections import deque
import numpy as np



class ThermalLoadPolicy(AdaptivePlantPolicy):
    name = 'thermal_load'

    def __init__(self, building_meta_data, action_spec, config=None, variant='load_v2'):
        self.variant = variant
        super().__init__(building_meta_data, action_spec, config)
        self.zones = [z for c in self.ahu_controllers for z in c['zones']]
        self.t_indices = np.array([z['temp_idx'] for z in self.zones])
        self.groups = []
        start = 0
        for ctrl in self.ahu_controllers:
            self.groups.append(np.arange(start, start+len(ctrl['zones'])))
            start += len(ctrl['zones'])
        self.tw_idx = self._name_to_idx.get('hws_supply_water_temperature_sensor')
        self.reset()

    def reset(self):
        super().reset()
        n = sum(len(c['zones']) for c in self.ahu_controllers)
        self.theta = np.tile([.55, .35, 0.], (n, 1))
        self.covariance = np.tile(np.diag([.1, 1., .002]), (n, 1, 1))
        self.history = deque(maxlen=2)
        self.previous_temperature = None
        self.previous_delta = None
        self.previous_q = None
        self.model_updates = 0
        self.diagnostic = {}

    def _physical(self, action, obs_at_action, start_temperature):
        """Infer supply/coil duty from a past command and causal telemetry.

        q(T_end) = coil + conductance * (supply - T_end).
        Airflow and coil constants are the public equipment equations, not a
        lookup of hidden per-building thermal properties.
        """
        n = len(self.zones)
        g, supply, coil = np.zeros(n), np.zeros(n), np.zeros(n)
        a, d = action['continuous_action'], action['discrete_action']
        tw = float(obs_at_action[self.tw_idx]) if self.tw_idx is not None else 310.
        wp = max(0., 10*(float(a[self.water_pressure_idx])+1)) if self.water_pressure_idx is not None else 20.
        if not d[self.water_discrete_idx]: wp = 0.
        for ctrl, inds in zip(self.ahu_controllers, self.groups):
            if not d[ctrl['run_discrete_idx']] or not len(inds): continue
            dampers = np.maximum(.1, (a[[z['damper_idx'] for z in ctrl['zones']]].astype(float)+1)/2)
            pressure = max(200., 1000*(float(a[ctrl['pressure_idx']])+1))
            flow = 2*dampers*np.sqrt(pressure/2000)
            if flow.sum() > 20: flow *= 20/flow.sum()
            recirc = min(.7, (float(a[ctrl['recirc_idx']])+1)/2)
            oat = float(obs_at_action[ctrl['oat_idx']])
            mixed = recirc*np.dot(flow, start_temperature[inds])/max(flow.sum(), 1e-8)+(1-recirc)*oat
            ts = min(295+10*float(a[ctrl['temp_idx']]), mixed)
            g[inds] = 1206*flow
            supply[inds] = ts
            valve = (a[[z['reheat_idx'] for z in ctrl['zones']]].astype(float)+1)/2
            water_duty = 125.4*valve*np.sqrt(wp)*(tw-ts)
            limit = g[inds]*max(0., min(tw, 308.15)-ts)
            coil[inds] = np.minimum(np.maximum(water_duty, 0.), limit)
        return g, supply, coil

    def _update(self, temperature):
        delta = None if self.previous_temperature is None else temperature-self.previous_temperature
        observed_q = None
        if len(self.history) == 2:
            old_action, old_obs = self.history[0]
            g, ts, coil = self._physical(old_action, old_obs, self.previous_temperature)
            observed_q = coil+g*(ts-temperature)
            if self.previous_q is not None and self.previous_delta is not None:
                phi = np.column_stack((self.previous_delta, (observed_q-self.previous_q)/1000,
                                       np.ones(len(temperature))))
                pphi = np.einsum('nij,nj->ni', self.covariance, phi)
                gain = pphi/(.998+np.einsum('ni,ni->n', phi, pphi))[:, None]
                residual = np.clip(delta-np.einsum('ni,ni->n', self.theta, phi), -2., 2.)
                self.theta += gain*residual[:, None]
                self.theta[:, 0] = np.clip(self.theta[:, 0], .05, .9)
                self.theta[:, 1] = np.clip(self.theta[:, 1], .03, 3.)
                self.theta[:, 2] = np.clip(self.theta[:, 2], -.15, .15)
                self.covariance = (self.covariance-np.einsum('ni,nj->nij', gain, pphi))/.998
                self.model_updates += 1
        aa, bb, cc = self.theta.T
        if delta is None: delta = np.zeros_like(temperature)
        if self.history and observed_q is not None:
            action, previous_obs = self.history[-1]
            g, ts, coil = self._physical(action, previous_obs, temperature)
            now = (temperature+aa*delta+bb*(coil+g*ts-observed_q)/1000+cc)/(1+bb*g/1000)
            last_q = coil+g*(ts-now)
            free = now+aa*(now-temperature)-bb*last_q/1000+cc
        else:
            now = temperature.copy()
            free = temperature.copy()
        self.previous_delta = delta.copy()
        self.previous_q = None if observed_q is None else observed_q.copy()
        self.previous_temperature = temperature.copy()
        return now, np.clip(free, temperature-10, temperature+10)

    @staticmethod
    def _cost(pred, lo, hi, electricity=0., heat=0.):
        deviation = np.maximum(lo-pred, 0.)+np.maximum(pred-hi, 0.)
        return float((deviation+np.maximum(deviation-5, 0.)**2/5).sum()
                     +electricity/6000+heat/10000)

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        b = self.theta[inds, 1]/1000
        target = np.clip(free, lower, upper)
        request = (target-free)/b
        best = (self._cost(free, lower, upper), None)
        for setpoint in (285., 288., 291., 294., 297., 305.):
            # Estimate return mixing; a second pass uses the chosen zone flows.
            flow = np.full(len(inds), .0632455532)
            recirc = .7
            for _ in range(2):
                ret = float(np.dot(flow, now)/max(flow.sum(), 1e-8))
                mixed = recirc*ret+(1-recirc)*oat
                ts = min(setpoint, mixed)
                # Use free cooling when it attains the requested supply with
                # less compressor work, respecting the 70% recirculation cap.
                if oat < ret and oat <= setpoint < .7*ret+.3*oat:
                    recirc = float(np.clip((setpoint-oat)/(ret-oat), 0., .7))
                    mixed = recirc*ret+(1-recirc)*oat
                    ts = min(setpoint, mixed)
                heat_gap = max(0.5, min(tw, 308.15)-float(np.max(lower)))
                heat_flow = np.maximum(request, 0)/(1206*heat_gap)
                if self.variant != 'load_v1':
                    # Heat rises with flow only until the water-limited coil
                    # ceases to reach discharge temperature. Beyond that peak,
                    # more cold outside air REDUCES net zone heating.
                    water_max = 125.4*np.sqrt(20)*max(tw-ts, 0.)
                    peak_flow = water_max/(1206*max(min(tw, 308.15)-ts, .1))
                    heat_flow = np.minimum(heat_flow, peak_flow)
                cool_gap = np.maximum(upper-ts, .1)
                cool_flow = np.maximum(-request, 0)/(1206*cool_gap)
                wanted = np.maximum(heat_flow, cool_flow)
                pressure = float(np.clip(2000*(wanted.max(initial=0)/2)**2, 200, 2000))
                maximum = 2*np.sqrt(pressure/2000)
                flow = np.clip(wanted, .1*maximum, maximum)
            g = 1206*flow
            # Only reheat when unheated supply would violate the lower band.
            coil = np.maximum((lower-free)/b+g*(lower-ts), 0.)
            coil_cap = np.minimum(125.4*np.sqrt(20)*max(tw-ts, 0),
                                  g*max(min(tw, 308.15)-ts, 0))
            coil = np.minimum(coil, coil_cap)
            pred = (free+b*(coil+g*ts))/(1+b*g)
            fan = flow.sum()*pressure*(2-recirc)/.9
            cooling = max(mixed-ts, 0)*g.sum()/3.
            cost = self._cost(pred, lower, upper, fan+cooling, coil.sum())
            if cost < best[0]:
                valve = coil/max(125.4*np.sqrt(20)*max(tw-ts, 0), 1e-8)
                best = (cost, (setpoint, pressure, recirc, flow/maximum, valve, pred))
        return best[1]

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float)
        if not np.isfinite(obs).all(): raise ValueError('Nonfinite observation')
        temperature = obs[self.t_indices]*self._zone_std+self._zone_mean
        now, free = self._update(temperature)
        sl, sh, comfort, soon = self._effective_schedule_band(obs)
        bands = []
        for zone in self.zones:
            lo, hi = self._zone_sensor_band(obs, zone, sl, sh)
            if not comfort and soon: lo, hi = max(lo, sl), min(hi, sh)
            margin = .25 if comfort or soon else .1
            bands.append((lo+margin, hi-margin))
        bands = np.asarray(bands)
        a = np.full(self.n_continuous, -1., np.float32)
        d = np.zeros(self.n_discrete, np.int32)
        for j in self.recirculation_indices: a[j] = 1.
        tw = float(obs[self.tw_idx]) if self.tw_idx is not None else 310.
        need_water = False
        for ctrl, inds in zip(self.ahu_controllers, self.groups):
            if not len(inds): continue
            result = self._allocate(ctrl, inds, now[inds], free[inds], bands[inds, 0], bands[inds, 1],
                                    tw, float(obs[ctrl['oat_idx']]))
            if result is None: continue
            setpoint, pressure, recirc, damper, valve, pred = result
            d[ctrl['run_discrete_idx']] = 1
            a[ctrl['temp_idx']] = (setpoint-295)/10
            a[ctrl['pressure_idx']] = pressure/1000-1
            a[ctrl['recirc_idx']] = 2*recirc-1
            a[[z['damper_idx'] for z in ctrl['zones']]] = 2*damper-1
            a[[z['reheat_idx'] for z in ctrl['zones']]] = 2*valve-1
            need_water |= bool(np.max(valve, initial=0) > 1e-6)
        if self.water_temp_idx is not None: a[self.water_temp_idx] = -1.
        if self.water_pressure_idx is not None: a[self.water_pressure_idx] = 1. if need_water else -1.
        d[self.water_discrete_idx] = int(need_water)
        action = {'continuous_action': np.clip(a, -1, 1), 'discrete_action': d}
        self.history.append(({k: v.copy() for k, v in action.items()}, obs.copy()))
        self.diagnostic = {'now': now, 'free': free, 'theta': self.theta.copy()}
        return action


# Source: smart_buildings/learning/thermal_fast_policy.py
"""Batch the six supply candidates without changing the reference controller.

The reference remains frozen for evaluation. This implementation must reproduce
every recorded action before it may be substituted in a submission.
"""
import numpy as np


class FastThermalLoadPolicy(ThermalLoadPolicy):
    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        if self.variant=='load_v1':
            return super()._allocate(ctrl,inds,now,free,lower,upper,tw,oat)
        b=self.theta[inds,1]/1000
        target=np.clip(free,lower,upper)
        request=(target-free)/b
        setpoints=np.array([285.,288.,291.,294.,297.,305.])
        flow=np.full((6,len(inds)),.0632455532)
        recirc=np.full(6,.7)
        heat_gap=max(.5,min(tw,308.15)-float(np.max(lower)))
        for _ in range(2):
            # Preserve the reference's row-wise BLAS dot/reduction order.
            ret=np.array([float(np.dot(row,now)/max(row.sum(),1e-8)) for row in flow])
            mixed=recirc*ret+(1-recirc)*oat
            ts=np.minimum(setpoints,mixed)
            mask=(oat<ret)&(oat<=setpoints)&(setpoints<.7*ret+.3*oat)
            if np.any(mask):
                recirc[mask]=np.clip((setpoints[mask]-oat)/(ret[mask]-oat),0.,.7)
                mixed[mask]=recirc[mask]*ret[mask]+(1-recirc[mask])*oat
                ts[mask]=np.minimum(setpoints[mask],mixed[mask])
            heat_flow=np.maximum(request,0)/(1206*heat_gap)
            water_max=125.4*np.sqrt(20)*np.maximum(tw-ts,0.)
            peak_flow=water_max/(1206*np.maximum(min(tw,308.15)-ts,.1))
            heat_flow=np.minimum(heat_flow[None,:],peak_flow[:,None])
            cool_gap=np.maximum(upper[None,:]-ts[:,None],.1)
            cool_flow=np.maximum(-request,0)[None,:]/(1206*cool_gap)
            wanted=np.maximum(heat_flow,cool_flow)
            pressure=np.array([float(np.clip(2000*(row.max(initial=0)/2)**2,200,2000)) for row in wanted])
            maximum=2*np.sqrt(pressure/2000)
            flow=np.clip(wanted,.1*maximum[:,None],maximum[:,None])
        g=1206*flow
        coil=np.maximum((lower-free)[None,:]/b[None,:]+g*(lower[None,:]-ts[:,None]),0.)
        coil_cap=np.minimum(125.4*np.sqrt(20)*np.maximum(tw-ts,0)[:,None],
                            g*np.maximum(min(tw,308.15)-ts,0)[:,None])
        coil=np.minimum(coil,coil_cap)
        pred=(free[None,:]+b[None,:]*(coil+g*ts[:,None]))/(1+b[None,:]*g)
        fan=flow.sum(axis=1)*pressure*(2-recirc)/.9
        cooling=np.maximum(mixed-ts,0)*g.sum(axis=1)/3.
        deviation=np.maximum(lower[None,:]-pred,0.)+np.maximum(pred-upper[None,:],0.)
        costs=(deviation+np.maximum(deviation-5,0.)**2/5).sum(axis=1)+(fan+cooling)/6000+coil.sum(axis=1)/10000
        choice=int(np.argmin(np.r_[self._cost(free,lower,upper),costs]))-1
        if choice<0:return None
        valve=coil[choice]/max(125.4*np.sqrt(20)*max(tw-ts[choice],0),1e-8)
        return (float(setpoints[choice]),float(pressure[choice]),float(recirc[choice]),
                flow[choice]/maximum[choice],valve,pred[choice])


# Source: smart_buildings/learning/economic_thermal_policy.py
"""Thermal-load controller with explicit setback and water pressure reset.

Uses only participant metadata and causal observations. The submitted v2
controller is kept unchanged so all experiments have a stable comparator.
"""

import numpy as np


class EconomicThermalPolicy(FastThermalLoadPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 setback_k=0., pump_reset=True, full_precondition=False,
                 comfort_margin=.25, water_temperature=310., heat_charge_k=0.):
        self.setback_k = float(setback_k)
        self.pump_reset = bool(pump_reset)
        self.full_precondition = bool(full_precondition)
        self.comfort_margin = float(comfort_margin)
        self.water_temperature = float(water_temperature)
        self.heat_charge_k = float(heat_charge_k)
        super().__init__(building_meta_data, action_spec, config, variant='load_v2')
        self.valve_indices = np.array([z['reheat_idx'] for z in self.zones])

    def _effective_schedule_band(self, obs):
        lo, hi, comfort, soon = super()._effective_schedule_band(obs)
        if self.full_precondition and soon and not comfort:
            lo, hi = map(float, self.comfort_temp_window)
        return lo, hi, comfort, soon

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        comfort = bool(obs[self.comfort_now_idx] > .5)
        soon = bool(obs[self.comfort_soon_idx] > .5)
        # Retain the sensor's per-zone offsets; expand only the unoccupied band.
        if not comfort and not soon:
            zlo -= self.setback_k
            zhi += self.setback_k
        # Parent adds .25 K at occupied/preconditioned times.
        if comfort or soon:
            zlo += self.comfort_margin - .25
            zhi -= self.comfort_margin - .25
        return zlo, zhi

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        if self.heat_charge_k > 0 and oat < float(now.mean())-5:
            # A short burst can avoid repeatedly ventilating at minimum flow.
            # Charge only when heating would be needed now; never raise the
            # boiler setpoint as a consequence of individual pulses.
            if np.any(free < lower):
                lower = np.minimum(lower+self.heat_charge_k, upper-.1)
        return super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)

    def get_action(self, obs):
        action = super().get_action(obs)
        action['continuous_action'][self.water_temp_idx] = (self.water_temperature-330.)/20.
        if self.pump_reset and action['discrete_action'][self.water_discrete_idx]:
            a = action['continuous_action']
            valve = np.clip((a[self.valve_indices].astype(float)+1)/2, 0., 1.)
            peak = float(valve.max(initial=0.))
            if peak > 1e-6:
                # Q_i = Kv_i sqrt(dP): scale all valves together so every
                # water flow stays constant while the most open valve is 1.
                # Shipped scenarios use zero header resistance.
                pressure = max(.001, 20.*peak**2)
                scale = np.sqrt(pressure/20.)
                a[self.valve_indices] = 2.*valve/scale-1.
                a[self.water_pressure_idx] = pressure/10.-1.
                # The observer must see the command actually sent to the plant.
        self.history[-1] = ({k:v.copy() for k,v in action.items()},
                            np.asarray(obs, dtype=float).copy())
        return action


# Source: smart_buildings/learning/night_band_thermal_policy.py
"""Separate cooling setback from heating setback and reset unused hot water."""
import numpy as np


class NightBandThermalPolicy(EconomicThermalPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,*,cooling_setback_k=2.,
                 demand_water=False,**options):
        self.cooling_setback_k=float(cooling_setback_k)
        self.demand_water=bool(demand_water)
        super().__init__(building_meta_data,action_spec,config,**options)

    def reset(self):
        super().reset()
        self.cold_water_demand=False
        self.warm_outside_steps=0

    def _zone_sensor_band(self,obs,zone,lo,hi):
        zlo,zhi=super()._zone_sensor_band(obs,zone,lo,hi)
        if not bool(obs[self.comfort_now_idx]>.5) and not bool(obs[self.comfort_soon_idx]>.5):
            zhi+=self.cooling_setback_k-self.setback_k
        return zlo,zhi

    def get_action(self,obs):
        action=super().get_action(obs)
        if self.demand_water:
            outside=min(float(obs[c['oat_idx']]) for c in self.ahu_controllers)
            if outside<float(self.comfort_temp_window[0])-2:
                self.cold_water_demand=True
                self.warm_outside_steps=0
            elif outside>float(self.comfort_temp_window[1])+3:
                self.warm_outside_steps+=1
                if self.warm_outside_steps>=288:self.cold_water_demand=False
            else:self.warm_outside_steps=0
            target=self.water_temperature if self.cold_water_demand else 310.
            action['continuous_action'][self.water_temp_idx]=(target-330.)/20.
            self.history[-1]=({k:v.copy() for k,v in action.items()},np.asarray(obs,dtype=float).copy())
        return action


# Source: smart_buildings/learning/ramped_thermal_policy.py
"""Causal morning recovery along a temperature trajectory, not a step target."""
import numpy as np


class RampedThermalPolicy(NightBandThermalPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,*,recovery_hours=3.,**options):
        self.recovery_hours=float(recovery_hours)
        super().__init__(building_meta_data,action_spec,config,**options)

    def reset(self):
        super().reset()
        self.opening_phase=None
        self.previous_soon=False
        self.preparing=False
        self.remaining_hours=0.
        self.zone_recovery={}

    def _effective_schedule_band(self,obs):
        result=super()._effective_schedule_band(obs)
        _,_,comfort,soon=result
        hour=float(np.arctan2(obs[self.hod_sin_idx],obs[self.hod_cos_idx])%(2*np.pi))*24/(2*np.pi)
        if soon and not comfort and not self.previous_soon:self.opening_phase=(hour+1.)%24
        self.previous_soon=soon
        self.preparing=False
        if not comfort and self.opening_phase is not None:
            remaining=(self.opening_phase-hour)%24
            offset=(self.opening_phase-self.morning_start_hour+12)%24-12
            angle=np.arctan2(obs[self.dow_sin_idx],obs[self.dow_cos_idx])%(2*np.pi)
            day=(int(np.rint(angle*7/(2*np.pi)))+int(np.floor((hour-offset)/24)))%7
            self.preparing=bool(soon or (day<5 and 0<remaining<=self.recovery_hours+1e-5))
            self.remaining_hours=remaining
        if not self.preparing:
            self.zone_recovery.clear()
            return result
        # Zone-specific trajectories below set the cooling band. Returning
        # unoccupied mode prevents the parent from clamping them immediately
        # to the final comfort upper bound. Heating still gets authoritative
        # one-hour preparation through _zone_sensor_band.
        return float(self.eco_temp_window[0]),float(self.eco_temp_window[1]),False,False

    def _zone_sensor_band(self,obs,zone,lo,hi):
        zlo,zhi=super()._zone_sensor_band(obs,zone,lo,hi)
        if not self.preparing:return zlo,zhi
        final=float(self.comfort_temp_window[1])-self.comfort_margin
        if zone['vav_id'] not in self.zone_recovery:
            current=float(obs[zone['temp_idx']])*self._zone_std+self._zone_mean
            self.zone_recovery[zone['vav_id']]=(max(current,final),max(self.remaining_hours,1/12))
        initial,duration=self.zone_recovery[zone['vav_id']]
        target=final+(initial-final)*float(np.clip(self.remaining_hours/duration,0.,1.))
        zhi=target+.1  # Parent's unoccupied safety margin is .1 K.
        if bool(obs[self.comfort_soon_idx]>.5):
            zlo=max(zlo,float(self.comfort_temp_window[0])+self.comfort_margin-.1)
        return zlo,zhi


# Source: smart_buildings/learning/stored_cooling_policy.py
"""Use the comfort deadband as storage when observed days have a hot swing.

Storage is enabled by the past 24 hours of outside-air telemetry, never a
weather forecast or scenario identifier. Flat tropical weather leaves it off.
"""
from collections import deque
import numpy as np


class StoredCoolingPolicy(RampedThermalPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,*,storage_k=2.5,**options):
        self.storage_k=float(storage_k)
        super().__init__(building_meta_data,action_spec,config,**options)

    def reset(self):
        super().reset()
        self.outside_history=deque(maxlen=288)
        self.storage_targets={}

    def get_action(self,obs):
        outside=float(obs[self.ahu_controllers[0]['oat_idx']])
        self.outside_history.append(outside)
        return super().get_action(obs)

    def _effective_schedule_band(self,obs):
        result=super()._effective_schedule_band(obs)
        if not self.preparing:self.storage_targets.clear()
        return result

    def _zone_sensor_band(self,obs,zone,lo,hi):
        zlo,zhi=super()._zone_sensor_band(obs,zone,lo,hi)
        if not self.preparing:return zlo,zhi
        if zone['vav_id'] not in self.storage_targets and len(self.outside_history)==288:
            swing=max(self.outside_history)-min(self.outside_history)
            outside=float(obs[self.ahu_controllers[0]['oat_idx']])
            depth=self.storage_k*float(np.clip((swing-4.)/6.,0.,1.))
            if outside>float(self.comfort_temp_window[1]) and depth>.05:
                self.storage_targets[zone['vav_id']]=max(
                    float(self.comfort_temp_window[0])+self.comfort_margin+.2,
                    float(self.comfort_temp_window[1])-depth)
        if zone['vav_id'] in self.storage_targets:
            initial,duration=self.zone_recovery[zone['vav_id']]
            final=self.storage_targets[zone['vav_id']]
            target=final+(max(initial,final)-final)*float(np.clip(self.remaining_hours/duration,0.,1.))
            zhi=target+.1
        return zlo,zhi


# Source: smart_buildings/learning/vacancy_aware_thermal_policy.py
"""Relax scheduled comfort only after sustained observed whole-building vacancy.

The rule uses the participant's current occupant-count sensor. It neither
predicts holidays nor uses a scenario identifier or future occupancy. A grace
period preserves morning preparation and short zero-count observations.
"""

import numpy as np



class VacancyAwareThermalPolicy(StoredCoolingPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 vacancy_grace_steps=12, **options):
        self.vacancy_grace_steps = int(vacancy_grace_steps)
        if self.vacancy_grace_steps < 1:
            raise ValueError('Vacancy grace must be positive')
        super().__init__(building_meta_data, action_spec, config, **options)
        self.occupancy_index = self._name_to_idx.get('num_occupants')
        normalization = building_meta_data['observation_normalization_metadata'].get('num_occupants', {})
        self.occupancy_mean = float(normalization.get('sample_mean', 0.))
        self.occupancy_std = float(normalization.get('sample_std', 1.))

    def reset(self):
        super().reset()
        self.empty_comfort_steps = 0
        self.observed_vacant = False

    def get_action(self, obs):
        occupied_schedule = bool(obs[self.comfort_now_idx] > .5)
        if self.occupancy_index is not None:
            count = float(obs[self.occupancy_index]) * self.occupancy_std + self.occupancy_mean
            empty = abs(count) < 1e-8
        else:
            empty = False
        if occupied_schedule and empty:
            self.empty_comfort_steps += 1
        else:
            self.empty_comfort_steps = 0
        self.observed_vacant = self.empty_comfort_steps >= self.vacancy_grace_steps
        return super().get_action(obs)

    def _effective_schedule_band(self, obs):
        result = super()._effective_schedule_band(obs)
        if self.observed_vacant:
            self.preparing = False
            self.zone_recovery.clear()
            self.storage_targets.clear()
            return float(self.eco_temp_window[0]), float(self.eco_temp_window[1]), False, False
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        if not self.observed_vacant:
            return super()._zone_sensor_band(obs, zone, lo, hi)
        # Preserve each zone's offset from the scheduled comfort band while
        # selecting the already tested unoccupied operating band. The raw
        # observation and the observer's action history remain unchanged.
        offsets = []
        for key, reference in [('lo_idx', self.comfort_temp_window[0]),
                               ('hi_idx', self.comfort_temp_window[1])]:
            index = zone[key]
            value = float(obs[index]) if index is not None else float(reference)
            offsets.append(value - float(reference))
        return (float(self.eco_temp_window[0]) + offsets[0] - self.setback_k,
                float(self.eco_temp_window[1]) + offsets[1] + self.cooling_setback_k)


# Source: smart_buildings/learning/aligned_band_policy.py
"""Reconcile delayed zone setpoint sensors at an observed schedule transition.

Trust current zone windows in steady periods. Only on a change of the
participant comfort flag, if a sensor still exactly matches its previously
observed mode, use the other mode's learned window (or metadata plus learned
zone offsets). Raw observations and identification history remain untouched.
"""
import numpy as np


class AlignedBandPolicy(VacancyAwareThermalPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *, align_bands=True, **options):
        self.align_bands = bool(align_bands)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.previous_comfort_flag = None
        self.band_transition = None
        self.observed_windows = {False: {}, True: {}}
        self.band_corrections = 0

    def get_action(self, obs):
        current = bool(obs[self.comfort_now_idx] > .5)
        self.band_transition = current if (self.previous_comfort_flag is not None
                                           and current != self.previous_comfort_flag) else None
        if current == self.previous_comfort_flag:
            for zone in self.zones:
                if zone['lo_idx'] is None or zone['hi_idx'] is None:
                    continue
                window = np.array([obs[zone['lo_idx']], obs[zone['hi_idx']]], dtype=float)
                if np.isfinite(window).all() and window[1] > window[0]:
                    self.observed_windows[current][zone['vav_id']] = window
        action = super().get_action(obs)
        self.previous_comfort_flag = current
        return action

    def _zone_sensor_band(self, obs, zone, lo, hi):
        current = self.band_transition
        if (not self.align_bands or current is None
            or zone['lo_idx'] is None or zone['hi_idx'] is None):
            return super()._zone_sensor_band(obs, zone, lo, hi)
        previous_window = self.observed_windows[not current].get(zone['vav_id'])
        raw = np.array([obs[zone['lo_idx']], obs[zone['hi_idx']]], dtype=float)
        if previous_window is None or not np.allclose(raw, previous_window, atol=1e-5, rtol=0.):
            return super()._zone_sensor_band(obs, zone, lo, hi)
        target = self.observed_windows[current].get(zone['vav_id'])
        if target is None:
            previous_global = self.eco_temp_window if current else self.comfort_temp_window
            target_global = self.comfort_temp_window if current else self.eco_temp_window
            target = np.asarray(target_global, dtype=float) + previous_window - np.asarray(previous_global)
        if target[1] <= target[0]:
            return super()._zone_sensor_band(obs, zone, lo, hi)
        local = np.asarray(obs, dtype=float).copy()
        local[zone['lo_idx']], local[zone['hi_idx']] = target
        self.band_corrections += 1
        return super()._zone_sensor_band(local, zone, lo, hi)


# Source: smart_buildings/learning/pressure_frontier_policy.py
"""Compare lower fan-pressure allocations with the unchanged aligned action.

The original allocator meets the largest flow request and clips every other
zone to that pressure's damper floor. Lower pressure may reduce both fan work
and forced outdoor-air conditioning, at the price of a constrained peak zone.
Evaluate that tradeoff with the existing one-step model; never change bands,
the model fit, or observations. Only participant equipment equations are used.
"""

import numpy as np


class PressureFrontierPolicy(AlignedBandPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 pressure_frontier=True, **options):
        self.pressure_frontier = bool(pressure_frontier)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.pressure_frontier_choices = 0
        self.pressure_frontier_evaluations = 0
        self.pressure_frontier_proxy_gain = 0.

    def _physical_solution(self, solution, b, now, free, lower, upper, tw, oat):
        if solution is None:
            return self._cost(free, lower, upper), free
        setpoint, pressure, recirc, dampers, valves, _ = solution
        flow = 2. * np.sqrt(pressure / 2000.) * dampers
        if flow.sum() > 20.:
            flow = flow * (20. / flow.sum())
        ret = float(np.dot(flow, now) / max(flow.sum(), 1e-8))
        mixed = recirc * ret + (1. - recirc) * oat
        ts = min(setpoint, mixed)
        g = 1206. * flow
        coil = np.minimum(125.4 * np.sqrt(20.) * max(tw-ts, 0.) * valves,
                          g * max(min(tw, 308.15)-ts, 0.))
        pred = (free + b * (coil + g * ts)) / (1. + b * g)
        fan = flow.sum() * pressure * (2. - recirc) / .9
        # Keep the baseline's COP3 proxy. This experiment changes pressure,
        # not cooling-cost weights; actual reward is tested independently.
        cooling = max(mixed-ts, 0.) * g.sum() / 3.
        return self._cost(pred, lower, upper, fan+cooling, coil.sum()), pred

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        baseline = super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
        if not self.pressure_frontier:
            return baseline
        b = self.theta[inds, 1] / 1000.
        request = (np.clip(free, lower, upper) - free) / b
        setpoints = np.array([285., 288., 291., 294., 297., 305.])
        flow = np.full((6, len(inds)), .0632455532)
        recirc = np.full(6, .7)
        heat_gap = max(.5, min(tw, 308.15)-float(np.max(lower)))
        for _ in range(2):
            ret = np.array([float(np.dot(row, now) / max(row.sum(), 1e-8)) for row in flow])
            mixed = recirc * ret + (1. - recirc) * oat
            ts = np.minimum(setpoints, mixed)
            mask = (oat < ret) & (oat <= setpoints) & (setpoints < .7 * ret + .3 * oat)
            recirc[mask] = np.clip((setpoints[mask]-oat)/(ret[mask]-oat), 0., .7)
            mixed[mask] = recirc[mask]*ret[mask] + (1.-recirc[mask])*oat
            ts[mask] = np.minimum(setpoints[mask], mixed[mask])
            heat_flow = np.maximum(request, 0.) / (1206. * heat_gap)
            water_max = 125.4 * np.sqrt(20.) * np.maximum(tw-ts, 0.)
            peak_flow = water_max / (1206. * np.maximum(min(tw, 308.15)-ts, .1))
            wanted = np.maximum(np.minimum(heat_flow[None, :], peak_flow[:, None]),
                                np.maximum(-request, 0.)[None, :] /
                                (1206. * np.maximum(upper[None, :]-ts[:, None], .1)))
            pressure = np.clip(2000. * (wanted.max(axis=1)/2.)**2, 200., 2000.)
            maximum = 2. * np.sqrt(pressure/2000.)
            flow = np.clip(wanted, .1*maximum[:, None], maximum[:, None])
        baseline_cost, _ = self._physical_solution(baseline, b, now, free, lower, upper, tw, oat)
        best_cost, best = baseline_cost, baseline
        for j in np.flatnonzero(pressure > 210.):
            # Fixed grid, declared before replay/closed-loop evaluation.
            # Include200Pa and two intermediate maximum-flow fractions.
            candidates = np.unique(np.clip(pressure[j]*np.array([0., .25, .5625]), 200., pressure[j]))
            for p in candidates:
                max_flow = 2. * np.sqrt(p/2000.)
                f = np.clip(wanted[j], .1*max_flow, max_flow)
                if f.sum() > 20.:
                    f *= 20./f.sum()
                ret = float(np.dot(f, now)/max(f.sum(), 1e-8))
                r = .7
                if oat < ret and oat <= setpoints[j] < .7*ret+.3*oat:
                    r = float(np.clip((setpoints[j]-oat)/(ret-oat), 0., .7))
                supply = min(setpoints[j], r*ret+(1.-r)*oat)
                g = 1206.*f
                coil = np.maximum((lower-free)/b + g*(lower-supply), 0.)
                coil = np.minimum(coil, np.minimum(125.4*np.sqrt(20.)*max(tw-supply, 0.),
                                                   g*max(min(tw, 308.15)-supply, 0.)))
                valves = coil/max(125.4*np.sqrt(20.)*max(tw-supply, 0.), 1e-8)
                solution = (float(setpoints[j]), float(p), r, f/max_flow, valves, free)
                cost, pred = self._physical_solution(solution, b, now, free, lower, upper, tw, oat)
                self.pressure_frontier_evaluations += 1
                if cost < best_cost-1e-10:
                    best_cost = cost
                    best = (*solution[:5], pred)
        if best is not baseline:
            self.pressure_frontier_choices += 1
            self.pressure_frontier_proxy_gain += baseline_cost-best_cost
        return best


# Source: smart_buildings/learning/heating_timing_policy.py
"""Fixed causal alternatives to the original full-target heating preparation.

Keep cooling recovery, vacancy, night floors, identification and every comfort
window unchanged. Only after observing the schedule phase, compare a fixed
half-hour full-target start or a one-hour heating ramp. No thermal planner,
future observations, scenario lookup, or simulator state enters this policy.
"""

import numpy as np


class HeatingTimingPolicy(AlignedBandPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 heating_timing='baseline', **options):
        if heating_timing not in ('baseline', 'late_half_hour', 'ramp_one_hour'):
            raise ValueError('Unknown fixed heating timing')
        self.heating_timing = heating_timing
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.heating_timing_origins = {}
        self.heating_timing_zone_calls = 0
        self.heating_timing_days = set()
        self.heating_timing_calls = 0

    def get_action(self, obs):
        self.heating_timing_calls += 1
        return super().get_action(obs)

    def _effective_schedule_band(self, obs):
        result = super()._effective_schedule_band(obs)
        if (not self.preparing or self.remaining_hours > 1.+1e-5
                or bool(obs[self.comfort_now_idx] > .5)):
            self.heating_timing_origins.clear()
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        if (self.heating_timing == 'baseline' or not self.preparing
                or self.opening_phase is None or self.observed_vacant
                or bool(obs[self.comfort_now_idx] > .5)
                or not bool(obs[self.comfort_soon_idx] > .5)):
            return zlo, zhi
        key = zone['vav_id']
        final_window = self.observed_windows[True].get(key)
        eco_window = self.observed_windows[False].get(key)
        if final_window is None:
            # Zone offsets may be observed first in the off-hour band.
            offset = 0. if eco_window is None else float(eco_window[0])-float(self.eco_temp_window[0])
            final_lower = float(self.comfort_temp_window[0])+offset
        else:
            final_lower = float(final_window[0])
        eco_lower = (float(eco_window[0]) if eco_window is not None
                     else float(self.eco_temp_window[0])+final_lower-float(self.comfort_temp_window[0]))
        floor = eco_lower-self.setback_k
        # End at exactly the unchanged allocator's requested heating target.
        # Its preparation clamp can differ from the occupied per-zone band;
        # changing that clamp would confound this timing experiment.
        final = zlo+.1
        if self.heating_timing == 'late_half_hour':
            if self.remaining_hours <= .5+1e-5:
                return zlo, zhi
            new_lower = floor
        else:
            if key not in self.heating_timing_origins:
                current = float(obs[zone['temp_idx']])*self._zone_std+self._zone_mean
                self.heating_timing_origins[key] = (min(current, final), max(self.remaining_hours, 1./12.))
            initial, duration = self.heating_timing_origins[key]
            target = final+(initial-final)*float(np.clip(self.remaining_hours/duration, 0., 1.))
            new_lower = max(floor, target-.1)
        if new_lower < zlo-1e-8:
            self.heating_timing_zone_calls += 1
            self.heating_timing_days.add((self.heating_timing_calls-1)//288)
        return min(zlo, new_lower), zhi


# Source: smart_buildings/learning/calibrated_margin_policy.py
"""Reduce occupied steady-state safety margins using matured one-step errors.

Keep the original margin around schedule changes, preparation and vacancy.
Predictions are evaluated two calls later against the delayed room sensor.
One-sided room quantiles never enlarge the margin beyond the baseline.
This experiment requires actual closed-loop reward and comfort validation.
"""

from collections import deque
import numpy as np


class CalibratedMarginPolicy(AlignedBandPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *,
                 calibrate_margins=True, margin_history=144, margin_min_samples=72,
                 margin_recent_samples=12, margin_settle_steps=36,
                 minimum_margin_k=.01, margin_padding_k=.01, **options):
        self.calibrate_margins = bool(calibrate_margins)
        self.margin_history = int(margin_history)
        self.margin_min_samples = int(margin_min_samples)
        self.margin_recent_samples = int(margin_recent_samples)
        self.margin_settle_steps = int(margin_settle_steps)
        self.minimum_margin_k = float(minimum_margin_k)
        self.margin_padding_k = float(margin_padding_k)
        if not 1 <= self.margin_min_samples <= self.margin_history:
            raise ValueError('Invalid margin history/minimum samples')
        if min(self.margin_recent_samples, self.margin_settle_steps) < 1:
            raise ValueError('Need positive context sample counts')
        super().__init__(building_meta_data, action_spec, config, **options)
        if self.calibrate_margins and not 0. <= self.minimum_margin_k <= self.comfort_margin:
            raise ValueError('Minimum margin must be within the baseline margin')
        self.margin_zone_index = {z['vav_id']: i for i, z in enumerate(self.zones)}

    def reset(self):
        super().reset()
        self.margin_predictions = deque(maxlen=2)
        self.margin_errors = deque(maxlen=self.margin_history)
        self.margin_steady_steps = 0
        self.margin_session_samples = 0
        self.margin_context = False
        self.previous_margin_comfort = False
        self.heating_margins = self.cooling_margins = None
        self.calibrated_zone_calls = 0

    def _update(self, temperature):
        if self.calibrate_margins:
            if (len(self.margin_predictions) == 2 and self.margin_predictions[0][1]
                    and self.margin_context and not self.observed_vacant):
                self.margin_errors.append(temperature-self.margin_predictions[0][0])
                self.margin_session_samples += 1
            self.heating_margins = np.full(len(temperature), self.comfort_margin)
            self.cooling_margins = np.full(len(temperature), self.comfort_margin)
            if (len(self.margin_errors) >= self.margin_min_samples
                    and self.margin_session_samples >= self.margin_recent_samples):
                errors = np.asarray(self.margin_errors)
                self.heating_margins = np.clip(np.quantile(-errors, .95, axis=0)+self.margin_padding_k,
                                               self.minimum_margin_k, self.comfort_margin)
                self.cooling_margins = np.clip(np.quantile(errors, .95, axis=0)+self.margin_padding_k,
                                               self.minimum_margin_k, self.comfort_margin)
        return super()._update(temperature)

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        if (self.calibrate_margins and self.margin_context and not self.observed_vacant
                and not self.preparing and self.heating_margins is not None
                and self.margin_session_samples >= self.margin_recent_samples):
            index = self.margin_zone_index[zone['vav_id']]
            zlo += self.heating_margins[index]-self.comfort_margin
            zhi -= self.cooling_margins[index]-self.comfort_margin
            if min(self.heating_margins[index], self.cooling_margins[index]) < self.comfort_margin:
                self.calibrated_zone_calls += 1
        return zlo, zhi

    def get_action(self, obs):
        if not self.calibrate_margins:
            return super().get_action(obs)
        comfortable = bool(obs[self.comfort_now_idx] > .5)
        if comfortable and self.previous_margin_comfort:
            self.margin_steady_steps += 1
        else:
            self.margin_steady_steps = int(comfortable)
            self.margin_session_samples = 0
        count = (float(obs[self.occupancy_index])*self.occupancy_std+self.occupancy_mean
                 if self.occupancy_index is not None else 1.)
        self.margin_context = bool(comfortable and self.margin_steady_steps >= self.margin_settle_steps
                                   and count > 1e-8)
        if not self.margin_context:
            self.margin_session_samples = 0
        action = super().get_action(obs)
        now, free = self.diagnostic['now'], self.diagnostic['free']
        g, supply, coil = self._physical(action, np.asarray(obs, dtype=float), now)
        b = self.theta[:, 1]/1000.
        prediction = (free+b*(coil+g*supply))/(1.+b*g)
        valid = self.margin_context and not self.observed_vacant and not self.preparing
        self.margin_predictions.append((prediction.copy(), valid))
        self.previous_margin_comfort = comfortable
        return action


# Source: smart_buildings/learning/joint_energy_policy.py
"""Prospective joint hypothesis, evaluated by the official weighted reward.

Each standalone component retains its recorded failed gate. The joint
controller combines distinct operating mechanisms; no sum of standalone
percentages qualifies it. It must pass new paired total-reward and robustness
checks plus the unchanged final10% development target before any export.
"""



class JointEnergyPolicy(CalibratedMarginPolicy, HeatingTimingPolicy, PressureFrontierPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, **options):
        options.setdefault('calibrate_margins', True)
        options.setdefault('heating_timing', 'ramp_one_hour')
        options.setdefault('pressure_frontier', True)
        options.setdefault('vacancy_grace_steps', 3)
        super().__init__(building_meta_data, action_spec, config, **options)
