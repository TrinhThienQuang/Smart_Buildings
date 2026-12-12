# Inherited frozen Gen-3 teacher from exp-quang-submit-thermal (Trinh Thien Quang, 0.01269 Public LB / 0.009628 CV10).
# Kept verbatim without algorithmic changes for reproducible Gen-3 Ridge distillation & residual learning.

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


THERMAL_TEACHER_CONFIG = {'preheat_blend': 0.676479234925745, 'precool_blend': 0.23012289397698413, 'comfort_margin_k': 0.7948352171209445, 'end_coast_k': 0.013922858175435267, 'worst_weight': 0.2739829638978969, 'kp_heat': 0.3217397223272784, 'kp_cool': 0.1, 'ki': 0.031521902594947464, 'kd': 0.1773847228047171, 'integral_limit': 8.0, 'u_ema_alpha': 0.5357138149364563, 'max_du_per_step': 0.4962128882984523, 'ahu_on_deadband_k': 0.0, 'eco_ahu_on_deadband_k': 0.3376308822060592, 'cool_pressure_gain': 0.9065669969740959, 'cool_pressure_ema_alpha': 0.3197550174184901, 'heat_pressure_base': 0.029355434856171723, 'heat_pressure_gain': 0.01351976929938456, 'heat_pressure_thresh_k': 1.2683921559627822, 'econ_margin': 1.145688138509245, 'zone_damper_cool_k': 1.7971636558296025, 'zone_damper_heat_k': 3.273415849192112, 'heat_damper_thresh_k': 0.40834554790213395, 'reheat_full_k': 1.8528931555287074, 'reheat_bias_k': 0.17515488202204355, 'water_reset_full_k': 2.6255807149917416, 'water_effort_weight': 1.1996970711584274, 'water_effort_quantile': 0.25}
