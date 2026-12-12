"""Gen-4A / Ridge V7-Econ: Exact-Reward Economic Plant/Zone + Residual-Load Ridge.

Targets `< 0.0095` Public LB from Gen-3.5 (`0.01018` Public LB / `0.00754` CV10)
by attacking the 96.9% Energy + Carbon bottleneck directly across Layers 1–3
while preserving 100% causality, pure NumPy + stdlib execution (`Internet: Off`),
0% holdout leakage, and bit-for-bit parity with `VacancyAwareThermalPolicy` when
all V7-Econ upgrades are disabled.

Six cleanly togglable, ablatable upgrades (M1–M6):
- **M1 (`use_reward_aligned_cost`)**: Exact reward-aligned `_cost()` using true
  simulator normalization (`80 kW/AHU` electricity, `205 kW/AHU` gas), true
  chiller `COP = 3.5`, per-zone comfort scaling (`0.12 / n_zones`), PG&E weekday/
  weekend TOU electricity prices (`16/18/20 c/kWh`), hourly grid carbon intensity
  (`87.8–104.7 kg/MWh`), pump electricity, and dual-mode economizer check
  (`recirc = 0.7` vs `economizer`).
- **M2 (`use_2d_pressure_opt`)**: Joint 2D `(setpoint, pressure_cap)` search so
  a single outlier zone cannot force high fan pressure (`P^1.5`) and 30% cold
  ventilation across the entire AHU.
- **M3 (`use_dynamic_boiler`)**: Drops boiler tank setpoint to `310 K` during
  unoccupied eco/vacant/weekend periods to eliminate standing tank dissipation
  `Q_loss ~ (T_tank - T_out)`, pre-charging back to `350 K` before morning recovery.
- **M4 (`use_winter_pulse_coast`)**: Intermittent pulse-and-coast winter heating
  (`pulse_charge_k`) when ambient air is freezing (`oat < mean_T - 10 K`): charges
  heated zones inside the deadband during an ON burst so the AHU can shut fully
  OFF (`run = 0`, zero freezing ventilation) on subsequent steps.
- **M5 (`use_asymmetric_vacancy`)**: Causal per-day occupancy state machine using
  `saw_occupants_today`: afternoon departure switches to eco at `grace = 1` step
  (5 min, since departed occupants do not return until next morning), all-day
  holiday uses `grace = 3`, while morning arrival keeps safe `grace = 6`.
- **M6 (`use_end_of_day_coasting`)**: Relaxes `comfort_margin` to `0.0 K` during
  the final 60 minutes of occupied mode (`comfort_now=1, comfort_soon=0`, peak
  `20 c/kWh` TOU window) to coast on building thermal inertia.

Supports both Zero-Shot transfer of Phong's Gen-3.5 `v6op` Residual-Load Ridge
artifact (`SHA ac904116...` / `42fa1cfd...`, 0 minutes retraining) and On-Policy
retraining on 20 V7-Econ training rollouts (`buildings 1, 2, 4, 5`).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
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
    from smart_buildings.learning.thermal_v6 import (
        resolve_economic_options,
        resolve_vacancy_config,
    )
    from smart_buildings.learning.vacancy_teacher import (
        VACANCY_ECONOMIC_OPTIONS,
        VACANCY_TEACHER_CONFIG,
        AdaptivePlantConfig,
        VacancyAwareThermalPolicy,
    )
    from smart_buildings.learning.zone_baseline import (
        FEATURE_SCHEMAS,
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
    from thermal_v6 import (  # type: ignore[no-redef]
        resolve_economic_options,
        resolve_vacancy_config,
    )
    from vacancy_teacher import (  # type: ignore[no-redef]
        VACANCY_ECONOMIC_OPTIONS,
        VACANCY_TEACHER_CONFIG,
        AdaptivePlantConfig,
        VacancyAwareThermalPolicy,
    )
    from zone_baseline import (  # type: ignore[no-redef]
        FEATURE_SCHEMAS,
        ZoneFeatureEncoder,
        compute_reward_weights,
    )

# Exact public reward/energy schedules from simulator (`electricity_energy_cost.py`,
# `natural_gas_energy_cost.py`, `energy_scale.py`, `constants.py`).
C_ELECTRICITY_PER_AHU_W = 80000.0
C_NATURAL_GAS_PER_AHU_W = 205000.0
TRUE_CHILLER_COP = 3.5

# kg CO2 / MWh by hour of day (0..23)
CARBON_KG_PER_MWH_BY_HOUR = np.array(
    [
        88.19666493, 87.79190866, 87.87607686, 87.83054163,
        88.00279618, 88.19648183, 89.70663283, 93.97947901,
        98.85868291, 100.7853521, 101.3866866, 101.7795612,
        102.5919168, 103.4403736, 104.1380294, 104.7359292,
        102.0714466, 97.04226176, 93.57895651, 92.46355045,
        91.72914657, 90.69209747, 89.76552213, 88.99950995,
    ],
    dtype=np.float64,
)
# USD / kWh by hour of day (0..23)
WEEKDAY_PRICE_USD_PER_KWH = np.array(
    [
        0.16, 0.16, 0.16, 0.16, 0.16, 0.16,
        0.18, 0.18, 0.18, 0.18, 0.18, 0.18,
        0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
        0.20, 0.16, 0.16, 0.16, 0.16, 0.16,
    ],
    dtype=np.float64,
)
WEEKEND_PRICE_USD_PER_KWH = np.full(24, 0.16, dtype=np.float64)

# Mean annual gas price ($7.65 / 293.07107 kWh) and gas CO2 (53.12 / 293.07107 kg/kWh)
KWH_PER_MMBTU = 293.07107
GAS_PRICE_USD_PER_KWH = 7.65 / KWH_PER_MMBTU
GAS_CARBON_KG_PER_KWH = 53.12 / KWH_PER_MMBTU

V7_ECON_POLICY_KEY = "v7_econ_teacher"
V7_ECON_TRAIN_5_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "phoenix_5"),
    ("building_train_2", "singapore_1"),
    ("building_train_4", "denver_2"),
    ("building_train_5", "atlanta_6"),
)


@dataclass(frozen=True)
class V7EconOptions:
    """Configuration for Gen-4A (M1–M6) upgrades on `VacancyAwareThermalPolicy`."""

    # M1: Exact reward-aligned allocator cost + COP=3.5 + TOU/Carbon + dual recirc check
    use_reward_aligned_cost: bool = True
    energy_cost_scale: float = 1.0
    cooling_cop: float = TRUE_CHILLER_COP
    check_min_oa_recirc: bool = True
    use_pump_cost_in_m1: bool = False
    pump_efficiency: float = 0.7
    supply_setpoints_k: tuple[float, ...] = (285.0, 287.5, 290.0, 292.5, 295.0, 298.0, 305.0)

    # M2: Joint 2D (setpoint, pressure_cap) search
    use_2d_pressure_opt: bool = True
    pressure_cap_factors: tuple[float, ...] = (1.0, 0.65, 0.40, 0.22)

    # M3: Dynamic boiler tank setpoint (drop to eco temp when unoccupied/vacant)
    use_dynamic_boiler: bool = True
    boiler_eco_temp_k: float = 310.0
    boiler_precharge_hours: float = 1.0

    # M4: Winter pulse-and-coast (burst heating inside deadband in freezing ambient)
    use_winter_pulse_coast: bool = True
    pulse_charge_k: float = 0.60
    pulse_oat_delta_k: float = 10.0

    # M5: Asymmetric causal vacancy (grace=1 after afternoon departure)
    use_asymmetric_vacancy: bool = True
    afternoon_departure_grace_steps: int = 1
    holiday_grace_steps: int = 3
    morning_arrival_grace_steps: int = 6
    morning_arrival_window_hours: float = 1.5

    # M6: End-of-day thermal coasting (comfort_now=1, comfort_soon=0)
    use_end_of_day_coasting: bool = True
    eod_coast_margin_k: float = 0.0
    eod_relax_k: float = 0.0

    # M9 (V7.1): AlignedBand causal fix for 1-step setpoint sensor lag at schedule boundaries
    use_aligned_band: bool = False

    # M10 (V7.1): Deep night heating setback + Adaptive Optimum-Start morning heating ramp
    use_deep_heating_recovery: bool = False
    deep_heating_setback_k: float = 30.0
    heat_ramp_rate_k_per_hr: float = 8.5
    heat_lead_hours: float = 0.15
    adaptive_comfort_soon_heat: bool = True

    def __post_init__(self) -> None:
        if self.energy_cost_scale <= 0.0 or not np.isfinite(self.energy_cost_scale):
            raise ValueError(f"energy_cost_scale must be finite and > 0, got {self.energy_cost_scale}")
        if self.cooling_cop <= 0.0 or not np.isfinite(self.cooling_cop):
            raise ValueError(f"cooling_cop must be finite and > 0, got {self.cooling_cop}")
        if not self.supply_setpoints_k:
            raise ValueError("supply_setpoints_k must be non-empty")
        if not self.pressure_cap_factors or any(f <= 0.0 or f > 1.0 for f in self.pressure_cap_factors):
            raise ValueError(f"pressure_cap_factors must be in (0, 1], got {self.pressure_cap_factors}")
        if not (310.0 <= self.boiler_eco_temp_k <= 350.0):
            raise ValueError(f"boiler_eco_temp_k must be in [310, 350], got {self.boiler_eco_temp_k}")
        if self.boiler_precharge_hours < 0.0:
            raise ValueError(f"boiler_precharge_hours must be >= 0, got {self.boiler_precharge_hours}")
        if self.pulse_charge_k < 0.0 or self.pulse_charge_k > 3.0:
            raise ValueError(f"pulse_charge_k must be in [0, 3], got {self.pulse_charge_k}")
        if self.afternoon_departure_grace_steps < 1 or self.holiday_grace_steps < 1 or self.morning_arrival_grace_steps < 1:
            raise ValueError("All vacancy grace steps must be >= 1")
        if self.eod_coast_margin_k < 0.0 or self.eod_relax_k < 0.0:
            raise ValueError("eod_coast_margin_k and eod_relax_k must be >= 0")
        if self.pump_efficiency <= 0.0 or self.pump_efficiency > 1.0:
            raise ValueError(f"pump_efficiency must be in (0, 1], got {self.pump_efficiency}")
        if self.deep_heating_setback_k < 0.0 or self.deep_heating_setback_k > 45.0:
            raise ValueError(f"deep_heating_setback_k must be in [0, 45], got {self.deep_heating_setback_k}")
        if self.heat_ramp_rate_k_per_hr <= 0.0:
            raise ValueError(f"heat_ramp_rate_k_per_hr must be > 0, got {self.heat_ramp_rate_k_per_hr}")
        if self.heat_lead_hours < 0.0 or self.heat_lead_hours > 1.0:
            raise ValueError(f"heat_lead_hours must be in [0, 1], got {self.heat_lead_hours}")

    @classmethod
    def v22_parity(cls) -> "V7EconOptions":
        """All M1–M10 disabled — guarantees bit-for-bit parity with `VacancyAwareThermalPolicy`."""
        return cls(
            use_reward_aligned_cost=False,
            use_pump_cost_in_m1=False,
            use_2d_pressure_opt=False,
            use_dynamic_boiler=False,
            use_winter_pulse_coast=False,
            use_asymmetric_vacancy=False,
            use_end_of_day_coasting=False,
            use_aligned_band=False,
            use_deep_heating_recovery=False,
        )

    @classmethod
    def v71_clean(
        cls,
        *,
        use_aligned_band: bool = True,
        use_deep_heating_recovery: bool = True,
        deep_heating_setback_k: float = 30.0,
        heat_ramp_rate_k_per_hr: float = 8.5,
        heat_lead_hours: float = 0.15,
        adaptive_comfort_soon_heat: bool = True,
        energy_cost_scale: float = 1.0,
        use_pump_cost_in_m1: bool = True,
    ) -> "V7EconOptions":
        """Clean V7.1 stack: proven M1+ & M3 + M9 AlignedBand + M10 DeepHeating/OptimumStart.

        Explicitly disables harmful Gen-4A flags (M2 winter cap, M4 winter pulse, M5/M6).
        """
        return cls(
            use_reward_aligned_cost=True,
            energy_cost_scale=energy_cost_scale,
            use_pump_cost_in_m1=use_pump_cost_in_m1,
            use_2d_pressure_opt=False,
            use_dynamic_boiler=True,
            use_winter_pulse_coast=False,
            use_asymmetric_vacancy=False,
            use_end_of_day_coasting=False,
            use_aligned_band=use_aligned_band,
            use_deep_heating_recovery=use_deep_heating_recovery,
            deep_heating_setback_k=deep_heating_setback_k,
            heat_ramp_rate_k_per_hr=heat_ramp_rate_k_per_hr,
            heat_lead_hours=heat_lead_hours,
            adaptive_comfort_soon_heat=adaptive_comfort_soon_heat,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["supply_setpoints_k"] = list(self.supply_setpoints_k)
        d["pressure_cap_factors"] = list(self.pressure_cap_factors)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "V7EconOptions":
        kwargs = dict(data)
        if "supply_setpoints_k" in kwargs:
            kwargs["supply_setpoints_k"] = tuple(float(v) for v in kwargs["supply_setpoints_k"])
        if "pressure_cap_factors" in kwargs:
            kwargs["pressure_cap_factors"] = tuple(float(v) for v in kwargs["pressure_cap_factors"])
        return cls(**kwargs)

    def sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def resolve_v7_econ_options(
    v7_options: V7EconOptions | Mapping[str, Any] | None = None,
) -> V7EconOptions:
    if v7_options is None:
        return V7EconOptions()
    if isinstance(v7_options, V7EconOptions):
        return v7_options
    return V7EconOptions.from_dict(v7_options)


def compute_exact_reward_weights(
    hour: int,
    is_weekday: bool,
    n_ahu: int,
    n_zones: int,
    *,
    energy_cost_scale: float = 1.0,
) -> tuple[float, float, float]:
    """Return `(w_dev_per_zone_k, w_elec_per_w, w_gas_per_w)` in true reward units.

    Matches `SetpointEnergyCarbonRegretFunction` (`u=0.6, v=0.2, w=0.2`,
    `productivity_deviation_ref=5 K`) and `energy_scale.py` (`80 kW/AHU`
    electricity, `205 kW/AHU` gas).
    """
    h = int(hour) % 24
    k = max(1, int(n_ahu))
    v = max(1, int(n_zones))

    p_e = float(WEEKDAY_PRICE_USD_PER_KWH[h] if is_weekday else WEEKEND_PRICE_USD_PER_KWH[h])
    c_e = float(CARBON_KG_PER_MWH_BY_HOUR[h]) / 1000.0  # kg CO2 / kWh
    p_g = float(GAS_PRICE_USD_PER_KWH)
    c_g = float(GAS_CARBON_KG_PER_KWH)

    max_e_kw = (C_ELECTRICITY_PER_AHU_W / 1000.0) * k
    max_g_kw = (C_NATURAL_GAS_PER_AHU_W / 1000.0) * k

    denom_cost = max_e_kw * p_e + max_g_kw * p_g
    denom_carb = max_e_kw * c_e + max_g_kw * c_g

    # Per-Watt marginal reward loss (divided by 1000 to convert W -> kW)
    w_elec = (0.2 * (p_e / denom_cost) + 0.2 * (c_e / denom_carb)) / 1000.0
    w_gas = (0.2 * (p_g / denom_cost) + 0.2 * (c_g / denom_carb)) / 1000.0

    # Comfort regret for 1 zone with 1 K deviation (shortfall = d/5, weight = 0.6/V)
    w_dev = 0.12 / float(v)
    scale = float(energy_cost_scale)
    return w_dev, w_elec * scale, w_gas * scale


class EconVacancyThermalPolicy(VacancyAwareThermalPolicy):
    """Gen-4A physics-economic upgrade over `VacancyAwareThermalPolicy` (M1–M6)."""

    name = V7_ECON_POLICY_KEY

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
        *,
        v7_options: V7EconOptions | Mapping[str, Any] | None = None,
        economic_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self.v7 = resolve_v7_econ_options(v7_options)
        cfg = resolve_vacancy_config(config)
        opts = resolve_economic_options(economic_overrides)
        self._step_hour = 12
        self._step_hour_float = 12.0
        self._step_is_weekday = True
        self._step_comfort_now = False
        self._step_comfort_soon = False
        self._step_eod_coasting = False
        self._step_saw_occupants_today = False
        self._step_comfort_steps_today = 0
        self._step_any_reheat_demand = False
        self._prev_comfort_now_aligned: bool | None = None
        self._zone_comfort_offsets: dict[str, tuple[float, float]] = {}
        self._zone_eco_offsets: dict[str, tuple[float, float]] = {}
        super().__init__(dict(building_meta_data), action_spec, config=cfg, **opts)
        self._total_zones = max(1, len(self.zones))
        self._setpoints_arr = np.asarray(self.v7.supply_setpoints_k, dtype=np.float64)
        self._pressure_factors = tuple(float(f) for f in self.v7.pressure_cap_factors)

    def reset(self) -> None:
        super().reset()
        self._step_hour = 12
        self._step_hour_float = 12.0
        self._step_is_weekday = True
        self._step_comfort_now = False
        self._step_comfort_soon = False
        self._step_eod_coasting = False
        self._step_saw_occupants_today = False
        self._step_comfort_steps_today = 0
        self._step_any_reheat_demand = False
        self._prev_comfort_now_aligned = None
        self._zone_comfort_offsets = {}
        self._zone_eco_offsets = {}

    def _decode_clock(self, obs: np.ndarray) -> tuple[int, float, bool]:
        hour_f = float(
            np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx]) % (2.0 * np.pi)
        ) * 24.0 / (2.0 * np.pi)
        hour_i = int(np.floor(hour_f)) % 24
        day_angle = float(
            np.arctan2(obs[self.dow_sin_idx], obs[self.dow_cos_idx]) % (2.0 * np.pi)
        )
        day_i = int(np.floor(7.0 * day_angle / (2.0 * np.pi))) % 7
        return hour_i, hour_f, (day_i < 5)

    def _is_v22_allocator_parity(self) -> bool:
        return (
            not self.v7.use_reward_aligned_cost
            and not self.v7.use_2d_pressure_opt
            and not self.v7.use_winter_pulse_coast
        )

    def _eval_candidate_cost(
        self,
        pred: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        electricity_w: np.ndarray | float,
        gas_w: np.ndarray | float,
    ) -> np.ndarray | float:
        dev = np.maximum(lower - pred, 0.0) + np.maximum(pred - upper, 0.0)
        dev_eff = dev + np.maximum(dev - 5.0, 0.0) ** 2 / 5.0
        dev_sum = dev_eff.sum(axis=-1)
        if not self.v7.use_reward_aligned_cost:
            return dev_sum + electricity_w / 6000.0 + gas_w / 10000.0
        w_dev, w_elec, w_gas = compute_exact_reward_weights(
            self._step_hour,
            self._step_is_weekday,
            self.n_ahu,
            self._total_zones,
            energy_cost_scale=self.v7.energy_cost_scale,
        )
        # During unoccupied/eco/vacant mode, simulator comfort regret is 0; keep small
        # guard (0.25 * w_dev) so 15K setback still bounds extreme freezing/overheating.
        eff_w_dev = w_dev if (self._step_comfort_now or self._step_comfort_soon or self.preparing) else (0.25 * w_dev)
        return eff_w_dev * dev_sum + w_elec * electricity_w + w_gas * gas_w

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        if self._is_v22_allocator_parity():
            return super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)

        # M4: Winter Pulse-and-Coast (only when freezing ambient AND an AHU burst is needed)
        eff_lower = lower
        if (
            self.v7.use_winter_pulse_coast
            and self.v7.pulse_charge_k > 0.0
            and self._step_comfort_now
            and not self.observed_vacant
            and not self._step_eod_coasting
            and oat < float(np.mean(now)) - self.v7.pulse_oat_delta_k
        ):
            if np.any(free < lower):
                eff_lower = np.minimum(lower + self.v7.pulse_charge_k, upper - 0.30)

        b = self.theta[inds, 1] / 1000.0
        target = np.clip(free, eff_lower, upper)
        request = (target - free) / b

        # Baseline "OFF" option (0 W fan, 0 W chiller, 0 W gas, 0% outside air!)
        # Evaluated against the TRUE lower/upper band so pulse-charge never forces ON unnecessarily.
        off_cost = float(self._eval_candidate_cost(free, lower, upper, 0.0, 0.0))
        best_cost = off_cost
        best_action = None

        setpoints = (
            self._setpoints_arr
            if self.v7.use_reward_aligned_cost
            else np.array([285.0, 288.0, 291.0, 294.0, 297.0, 305.0], dtype=np.float64)
        )
        n_sp = len(setpoints)
        n_z = len(inds)
        cop = float(self.v7.cooling_cop) if self.v7.use_reward_aligned_cost else 3.0

        # Build recirc modes: economizer-enabled + optionally min-outside-air (recirc=0.7)
        recirc_modes = (True, False) if (self.v7.use_reward_aligned_cost and self.v7.check_min_oa_recirc) else (True,)
        cap_factors = self._pressure_factors if self.v7.use_2d_pressure_opt else (1.0,)
        heat_gap = max(0.5, min(tw, 308.15) - float(np.max(eff_lower)))

        for allow_econ in recirc_modes:
            flow = np.full((n_sp, n_z), 0.0632455532, dtype=np.float64)
            recirc = np.full(n_sp, 0.7, dtype=np.float64)
            for _ in range(2):
                ret = np.array([float(np.dot(row, now) / max(row.sum(), 1e-8)) for row in flow])
                mixed = recirc * ret + (1.0 - recirc) * oat
                ts = np.minimum(setpoints, mixed)
                if allow_econ:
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
                base_pressure = np.array(
                    [float(np.clip(2000.0 * (row.max(initial=0.0) / 2.0) ** 2, 200.0, 2000.0)) for row in wanted],
                    dtype=np.float64,
                )
                maximum = 2.0 * np.sqrt(base_pressure / 2000.0)
                flow = np.clip(wanted, 0.1 * maximum[:, None], maximum[:, None])

            # M2: Evaluate multiple pressure caps per (setpoint, recirc_mode)
            for cap_factor in cap_factors:
                if cap_factor >= 0.999:
                    pressure = base_pressure
                else:
                    pressure = np.maximum(200.0, base_pressure * cap_factor)
                    # Skip redundant cap if already at 200 Pa floor for every setpoint
                    if np.allclose(pressure, base_pressure):
                        continue
                maximum = 2.0 * np.sqrt(pressure / 2000.0)
                cand_flow = np.clip(wanted, 0.1 * maximum[:, None], maximum[:, None])
                g = 1206.0 * cand_flow
                coil = np.maximum((eff_lower - free)[None, :] / b[None, :] + g * (eff_lower[None, :] - ts[:, None]), 0.0)
                coil_cap = np.minimum(
                    125.4 * np.sqrt(20.0) * np.maximum(tw - ts, 0.0)[:, None],
                    g * np.maximum(min(tw, 308.15) - ts, 0.0)[:, None],
                )
                coil = np.minimum(coil, coil_cap)
                pred = (free[None, :] + b[None, :] * (coil + g * ts[:, None])) / (1.0 + b[None, :] * g)
                fan = cand_flow.sum(axis=1) * pressure * (2.0 - recirc) / 0.9
                cooling = np.maximum(mixed - ts, 0.0) * g.sum(axis=1) / cop
                pump_w: np.ndarray | float = 0.0
                if self.v7.use_reward_aligned_cost and self.v7.use_pump_cost_in_m1:
                    denom_v = np.maximum(125.4 * np.sqrt(20.0) * np.maximum(tw - ts, 0.0), 1e-8)[:, None]
                    cand_valve = np.clip(coil / denom_v, 0.0, 1.0)
                    peak_v = cand_valve.max(axis=1)
                    p_bar = np.where(peak_v > 1e-6, np.maximum(0.001, 20.0 * peak_v ** 2), 0.0)
                    q_w_m3s = (125.4 * np.sqrt(20.0) / 4186000.0) * cand_valve.sum(axis=1)
                    pump_w = q_w_m3s * (p_bar * 1.0e5) / float(self.v7.pump_efficiency)

                # Evaluate true reward cost against actual [lower, upper] (with mild pulse incentive if M4 active)
                if eff_lower is lower:
                    costs = self._eval_candidate_cost(
                        pred, lower[None, :], upper[None, :], fan + cooling + pump_w, coil.sum(axis=1)
                    )
                else:
                    # True comfort + energy cost; add small bonus for successful charge inside deadband
                    costs = self._eval_candidate_cost(
                        pred, lower[None, :], upper[None, :], fan + cooling + pump_w, coil.sum(axis=1)
                    )
                    # Account for future ventilation saved when charging zones above lower
                    w_dev, w_elec, w_gas = compute_exact_reward_weights(
                        self._step_hour, self._step_is_weekday, self.n_ahu, self._total_zones,
                        energy_cost_scale=self.v7.energy_cost_scale,
                    )
                    # Approximate 1-step saved idle ventilation heat if all zones charged >= lower + 0.5*pulse
                    min_vent_flow = 0.1 * 2.0 * np.sqrt(200.0 / 2000.0) * n_z
                    min_vent_heat_w = 1206.0 * min_vent_flow * 0.3 * max(float(np.mean(now)) - oat, 0.0)
                    saved_idle_cost = w_gas * min_vent_heat_w + w_elec * (min_vent_flow * 200.0 * 1.3 / 0.9)
                    charge_frac = np.mean(
                        np.clip((pred - lower[None, :]) / max(self.v7.pulse_charge_k, 0.1), 0.0, 1.0),
                        axis=1,
                    )
                    costs = costs - 0.6 * saved_idle_cost * charge_frac

                idx_best = int(np.argmin(costs))
                c_val = float(costs[idx_best])
                if c_val < best_cost:
                    best_cost = c_val
                    denom_valve = max(125.4 * np.sqrt(20.0) * max(tw - float(ts[idx_best]), 0.0), 1e-8)
                    valve = coil[idx_best] / denom_valve
                    best_action = (
                        float(setpoints[idx_best]),
                        float(pressure[idx_best]),
                        float(recirc[idx_best]),
                        cand_flow[idx_best] / maximum[idx_best],
                        valve,
                        pred[idx_best],
                    )

        if best_action is not None and float(np.max(best_action[4], initial=0.0)) > 1e-6:
            self._step_any_reheat_demand = True
        return best_action

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        vid = zone["vav_id"]
        c_lo, c_hi = float(self.comfort_temp_window[0]), float(self.comfort_temp_window[1])
        e_lo, e_hi = float(self.eco_temp_window[0]), float(self.eco_temp_window[1])

        # M9 (V7.1): Causal AlignedBand fix for 1-step setpoint sensor lag at schedule boundaries.
        # Raw obs & history remain completely untouched; only corrects stale boundary readings.
        if self.v7.use_aligned_band and not self.observed_vacant and not self.preparing:
            lo_idx, hi_idx = zone["lo_idx"], zone["hi_idx"]
            if lo_idx is not None and hi_idx is not None:
                raw_lo = float(obs[lo_idx])
                raw_hi = float(obs[hi_idx])
                if np.isfinite(raw_lo) and np.isfinite(raw_hi) and raw_hi > raw_lo:
                    if self._step_comfort_now and abs(raw_lo - e_lo) + 1e-6 < abs(raw_lo - c_lo):
                        off_lo, off_hi = self._zone_comfort_offsets.get(vid, (0.0, 0.0))
                        zlo = c_lo + off_lo + (self.comfort_margin - 0.25)
                        zhi = c_hi + off_hi - (self.comfort_margin - 0.25)
                    elif (
                        not self._step_comfort_now
                        and not self._step_comfort_soon
                        and abs(raw_lo - c_lo) + 1e-6 < abs(raw_lo - e_lo)
                    ):
                        off_lo, off_hi = self._zone_eco_offsets.get(vid, (0.0, 0.0))
                        zlo = e_lo + off_lo - self.setback_k
                        zhi = e_hi + off_hi + self.cooling_setback_k

        # M10 (V7.1): Deep night heating setback + Adaptive Optimum-Start morning heating ramp.
        # Only activates after opening_phase has been causally observed from past comfort_soon.
        if self.v7.use_deep_heating_recovery and self.opening_phase is not None:
            deep_sb = max(float(self.setback_k), float(self.v7.deep_heating_setback_k))
            extra_sb = deep_sb - float(self.setback_k)
            if self.observed_vacant or (
                not self._step_comfort_now and not self._step_comfort_soon and not self.preparing
            ):
                zlo -= extra_sb
            elif self.preparing and not self.observed_vacant:
                rem = max(0.0, float(self.remaining_hours))
                off_lo = self._zone_comfort_offsets.get(vid, (0.0, 0.0))[0] if self.v7.use_aligned_band else 0.0
                eco_off_lo = self._zone_eco_offsets.get(vid, (0.0, 0.0))[0] if self.v7.use_aligned_band else 0.0
                eco_floor = e_lo + eco_off_lo - deep_sb
                # Causal holiday check: within 54 min of opening_phase yet comfort_soon is still 0
                if rem < 0.90 and not self._step_comfort_soon:
                    zlo = eco_floor
                else:
                    final_lo = c_lo + off_lo + float(self.comfort_margin)
                    eff_rem = max(0.0, rem - float(self.v7.heat_lead_hours))
                    ramp_lo = final_lo - float(self.v7.heat_ramp_rate_k_per_hr) * eff_rem
                    if self.v7.adaptive_comfort_soon_heat:
                        # Replaces RampedThermalPolicy's premature 60-min hard snap with exact
                        # zone-temperature-adaptive optimum start (+0.1 added by ThermalLoadPolicy)
                        zlo = max(eco_floor, ramp_lo - 0.1)
                    else:
                        zlo = max(zlo, ramp_lo - 0.1)
                zlo = min(zlo, zhi - 0.25)

        # M6: End-of-day coasting (comfort_now=1, comfort_soon=0, not vacant)
        if (
            self.v7.use_end_of_day_coasting
            and self._step_eod_coasting
            and not self.observed_vacant
        ):
            # Undo comfort_margin applied by EconomicThermalPolicy and replace with eod_coast_margin_k
            delta_margin = self.comfort_margin - self.v7.eod_coast_margin_k
            zlo -= delta_margin + self.v7.eod_relax_k
            zhi += delta_margin + self.v7.eod_relax_k
        return zlo, zhi

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs = np.asarray(obs, dtype=np.float64)
        self._step_hour, self._step_hour_float, self._step_is_weekday = self._decode_clock(obs)
        comfort_now = bool(obs[self.comfort_now_idx] > 0.5) if self.comfort_now_idx is not None else False
        comfort_soon = bool(obs[self.comfort_soon_idx] > 0.5) if self.comfort_soon_idx is not None else comfort_now
        self._step_comfort_now = comfort_now
        self._step_comfort_soon = comfort_soon
        self._step_eod_coasting = bool(comfort_now and not comfort_soon)
        self._step_any_reheat_demand = False

        # M9 (V7.1): Learn steady-state per-zone setpoint offsets on non-transition steps
        if (
            self.v7.use_aligned_band
            and self._prev_comfort_now_aligned is not None
            and comfort_now == self._prev_comfort_now_aligned
        ):
            ref_lo, ref_hi = (
                (float(self.comfort_temp_window[0]), float(self.comfort_temp_window[1]))
                if comfort_now
                else (float(self.eco_temp_window[0]), float(self.eco_temp_window[1]))
            )
            target_dict = self._zone_comfort_offsets if comfort_now else self._zone_eco_offsets
            for zone in self.zones:
                lo_idx, hi_idx = zone["lo_idx"], zone["hi_idx"]
                if lo_idx is None or hi_idx is None:
                    continue
                raw_lo, raw_hi = float(obs[lo_idx]), float(obs[hi_idx])
                if (
                    np.isfinite(raw_lo)
                    and np.isfinite(raw_hi)
                    and raw_hi > raw_lo
                    and abs(raw_lo - ref_lo) <= 3.0
                    and abs(raw_hi - ref_hi) <= 3.0
                ):
                    target_dict[zone["vav_id"]] = (raw_lo - ref_lo, raw_hi - ref_hi)

        # M5: Asymmetric causal vacancy state tracking
        saved_grace = self.vacancy_grace_steps
        if self.v7.use_asymmetric_vacancy:
            if not comfort_now and not comfort_soon:
                self._step_saw_occupants_today = False
                self._step_comfort_steps_today = 0
            if comfort_now:
                self._step_comfort_steps_today += 1
                if self.occupancy_index is not None:
                    count = float(obs[self.occupancy_index]) * self.occupancy_std + self.occupancy_mean
                    if count > 0.5:
                        self._step_saw_occupants_today = True
                if self._step_saw_occupants_today:
                    # Occupants already arrived and now departed -> never return until tomorrow
                    self.vacancy_grace_steps = int(self.v7.afternoon_departure_grace_steps)
                elif self._step_comfort_steps_today >= int(round(self.v7.morning_arrival_window_hours * 12.0)):
                    # Past morning arrival window with zero occupants -> likely holiday / closed day
                    self.vacancy_grace_steps = int(self.v7.holiday_grace_steps)
                else:
                    self.vacancy_grace_steps = int(self.v7.morning_arrival_grace_steps)

        try:
            action = super().get_action(obs)
        finally:
            self.vacancy_grace_steps = saved_grace
            self._prev_comfort_now_aligned = comfort_now

        # M3: Dynamic boiler tank setpoint (save overnight/vacant standing dissipation)
        if self.v7.use_dynamic_boiler and self.water_temp_idx is not None:
            need_hot_tank = bool(
                (self._step_comfort_now and not self.observed_vacant)
                or self._step_comfort_soon
                or self.preparing
                or self._step_any_reheat_demand
                or bool(action["discrete_action"][self.water_discrete_idx])
            )
            # Pre-charge tank before morning recovery begins
            if (
                not need_hot_tank
                and not self.observed_vacant
                and self.opening_phase is not None
                and self.cold_water_demand
                and self._step_is_weekday
            ):
                remaining = (self.opening_phase - self._step_hour_float) % 24.0
                if 0.0 < remaining <= (self.recovery_hours + self.v7.boiler_precharge_hours + 1e-5):
                    need_hot_tank = True

            if need_hot_tank and self.cold_water_demand:
                target_tw = float(self.water_temperature)
            else:
                target_tw = float(self.v7.boiler_eco_temp_k)
            action["continuous_action"][self.water_temp_idx] = np.float32((target_tw - 330.0) / 20.0)
            self.history[-1] = ({k: v.copy() for k, v in action.items()}, obs.copy())

        return action


class InstrumentedV7EconTeacher(EconVacancyThermalPolicy):
    """Bit-for-bit wrapper around `EconVacancyThermalPolicy` recording exact 2-step `r_free`."""

    name = V7_ECON_POLICY_KEY

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
        *,
        v7_options: V7EconOptions | Mapping[str, Any] | None = None,
        economic_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self._trace_temp_k: list[np.ndarray] = []
        self._trace_pred_t2_k: list[np.ndarray] = []
        self._trace_one_plus_bg: list[np.ndarray] = []
        self._trace_model_updates: list[int] = []
        self._step_pred: np.ndarray | None = None
        self._step_one_plus_bg: np.ndarray | None = None
        super().__init__(
            building_meta_data,
            action_spec,
            config=config,
            v7_options=v7_options,
            economic_overrides=economic_overrides,
        )
        self.policy_zone_ids = tuple(z["vav_id"] for z in self.zones)
        self.encoder_zone_ids = tuple(sorted(building_meta_data["zone_action_indices"]))
        policy_pos = {vav_id: idx for idx, vav_id in enumerate(self.policy_zone_ids)}
        self._encoder_to_policy = np.array(
            [policy_pos[vav_id] for vav_id in self.encoder_zone_ids], dtype=int
        )

    def reset(self) -> None:
        super().reset()
        self._trace_temp_k = []
        self._trace_pred_t2_k = []
        self._trace_one_plus_bg = []
        self._trace_model_updates = []
        self._step_pred = None
        self._step_one_plus_bg = None

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        result = super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
        if self._step_pred is not None and self._step_one_plus_bg is not None:
            if result is None:
                self._step_pred[inds] = free
                self._step_one_plus_bg[inds] = 1.0
            else:
                _sp, pressure, _recirc, damper, _valve, pred = result
                b = self.theta[inds, 1] / 1000.0
                maximum = 2.0 * np.sqrt(pressure / 2000.0)
                g = 1206.0 * (damper * maximum)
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
        if not np.isfinite(self._step_pred).all():
            free = self.diagnostic.get("free", temp_k)
            missing = ~np.isfinite(self._step_pred)
            self._step_pred[missing] = free[missing]
            self._step_one_plus_bg[missing] = 1.0
        idx = self._encoder_to_policy
        self._trace_temp_k.append(temp_k[idx].astype(np.float32))
        self._trace_pred_t2_k.append(self._step_pred[idx].astype(np.float32))
        self._trace_one_plus_bg.append(self._step_one_plus_bg[idx].astype(np.float32))
        self._trace_model_updates.append(int(self.model_updates))
        self._step_pred = None
        self._step_one_plus_bg = None
        return action

    def build_residual_arrays(
        self,
        *,
        clip_target_k: float = RESIDUAL_CLIP_TARGET_K,
        min_model_updates: int = DEFAULT_MIN_MODEL_UPDATES,
    ) -> dict[str, np.ndarray]:
        n_steps = len(self._trace_temp_k)
        n_zones = len(self.encoder_zone_ids)
        if n_steps == 0:
            raise ValueError("No steps recorded in InstrumentedV7EconTeacher")
        temps = np.asarray(self._trace_temp_k, dtype=np.float64)
        preds = np.asarray(self._trace_pred_t2_k, dtype=np.float64)
        one_plus_bg = np.asarray(self._trace_one_plus_bg, dtype=np.float64)
        updates = np.asarray(self._trace_model_updates, dtype=np.int32)

        r_free = np.zeros((n_steps, n_zones), dtype=np.float32)
        valid = np.zeros(n_steps, dtype=bool)
        if n_steps > 2:
            raw_err = temps[2:] - preds[:-2]
            raw_r = one_plus_bg[:-2] * raw_err
            r_free[:-2] = np.clip(raw_r, -float(clip_target_k), float(clip_target_k)).astype(np.float32)
            valid[:-2] = (
                (updates[:-2] >= int(min_model_updates))
                & np.isfinite(raw_r).all(axis=1)
            )
        return {
            "r_free_target": r_free,
            "valid_mask": valid,
            "pred_t2_k": preds.astype(np.float32),
            "one_plus_bg": one_plus_bg.astype(np.float32),
            "model_updates": updates,
            "zone_ids": np.asarray(self.encoder_zone_ids),
        }


class ResidualV7EconPolicy(EconVacancyThermalPolicy):
    """Gen-4A controller: `EconVacancyThermalPolicy` (M1–M6) + 4-Way Residual-Load Ridge."""

    name = "ridge_v7_econ"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        *,
        model_path: str | Path | None = None,
        model: ResidualLoadRidgeModel | None = None,
        expected_model_sha256: str | None = None,
        config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
        v7_options: V7EconOptions | Mapping[str, Any] | None = None,
        economic_overrides: Mapping[str, Any] | None = None,
        residual_scale_override: float | None = None,
        max_delta_k_override: float | None = None,
    ) -> None:
        if model is not None:
            loaded_model = model
            self.model_path = None
            self.model_sha256 = None
        elif model_path is not None:
            resolved = Path(model_path).resolve()
            actual_sha = sha256_file(resolved)
            if expected_model_sha256 is not None and actual_sha != expected_model_sha256:
                raise ValueError(
                    f"Model SHA-256 mismatch: expected {expected_model_sha256}, got {actual_sha}"
                )
            loaded_model = ResidualLoadRidgeModel.load(resolved)
            self.model_path = str(resolved)
            self.model_sha256 = actual_sha
        else:
            loaded_model = None
            self.model_path = None
            self.model_sha256 = None

        self.residual_model = loaded_model
        self.residual_scale = (
            float(residual_scale_override)
            if residual_scale_override is not None
            else (float(loaded_model.residual_scale) if loaded_model is not None else 0.0)
        )
        self.max_delta_k = (
            float(max_delta_k_override)
            if max_delta_k_override is not None
            else (float(loaded_model.max_delta_k) if loaded_model is not None else 0.75)
        )
        self.min_model_updates = (
            int(loaded_model.min_model_updates) if loaded_model is not None else DEFAULT_MIN_MODEL_UPDATES
        )
        self.encoder = (
            ZoneFeatureEncoder(dict(building_meta_data), feature_version=loaded_model.feature_version)
            if loaded_model is not None
            else None
        )
        self._current_obs: np.ndarray | None = None
        self.prediction_steps = 0
        self.fallback_steps = 0

        super().__init__(
            building_meta_data,
            action_spec,
            config=config,
            v7_options=v7_options,
            economic_overrides=economic_overrides,
        )
        self.policy_zone_ids = tuple(z["vav_id"] for z in self.zones)
        if self.encoder is not None:
            enc_pos = {vav_id: idx for idx, vav_id in enumerate(self.encoder.zones)}
            self._policy_to_encoder = np.array(
                [enc_pos[vav_id] for vav_id in self.policy_zone_ids], dtype=int
            )
        else:
            self._policy_to_encoder = None

    def reset(self) -> None:
        super().reset()
        if self.encoder is not None:
            self.encoder.reset()
        self._current_obs = None
        self.prediction_steps = 0
        self.fallback_steps = 0

    def _update(self, temperature):
        now, free = super()._update(temperature)
        if self.residual_model is None or self.encoder is None or self._current_obs is None:
            return now, free
        try:
            feats = self.encoder.transform_step(self._current_obs)
            if self.residual_scale <= 0.0 or self.model_updates < self.min_model_updates:
                return now, free
            pred_enc = self.residual_model.predict(feats)
            pred_pol = pred_enc[self._policy_to_encoder]
            delta = self.residual_scale * np.clip(pred_pol, -self.max_delta_k, self.max_delta_k)
            if not np.isfinite(delta).all():
                raise FloatingPointError("Nonfinite residual delta")
            self.prediction_steps += 1
            return now, np.clip(free + delta, temperature - 10.0, temperature + 10.0)
        except (ValueError, FloatingPointError):
            self.fallback_steps += 1
            return now, free

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        self._current_obs = np.asarray(obs, dtype=np.float64)
        try:
            return super().get_action(self._current_obs)
        finally:
            self._current_obs = None


# Clean single-factor + combined ablation specs for Gen-4A (Zero-Shot on v6op Ridge)
DEFAULT_V7_ECON_ABLATION_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "v6_baseline_ref",
        "use_model": True,
        "residual_scale": 1.00,
        "max_delta_k": 0.75,
        "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        "v7_options": V7EconOptions.v22_parity().to_dict(),
    },
    {
        "name": "v7a_m1_reward_cost",
        "use_model": True,
        "residual_scale": 1.00,
        "max_delta_k": 0.75,
        "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        "v7_options": V7EconOptions(
            use_reward_aligned_cost=True,
            use_2d_pressure_opt=False,
            use_dynamic_boiler=False,
            use_winter_pulse_coast=False,
            use_asymmetric_vacancy=False,
            use_end_of_day_coasting=False,
        ).to_dict(),
    },
    {
        "name": "v7a_m1_m2_press2d",
        "use_model": True,
        "residual_scale": 1.00,
        "max_delta_k": 0.75,
        "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        "v7_options": V7EconOptions(
            use_reward_aligned_cost=True,
            use_2d_pressure_opt=True,
            use_dynamic_boiler=False,
            use_winter_pulse_coast=False,
            use_asymmetric_vacancy=False,
            use_end_of_day_coasting=False,
        ).to_dict(),
    },
    {
        "name": "v7a_m3_dyn_boiler",
        "use_model": True,
        "residual_scale": 1.00,
        "max_delta_k": 0.75,
        "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        "v7_options": V7EconOptions(
            use_reward_aligned_cost=False,
            use_2d_pressure_opt=False,
            use_dynamic_boiler=True,
            use_winter_pulse_coast=False,
            use_asymmetric_vacancy=False,
            use_end_of_day_coasting=False,
        ).to_dict(),
    },
    {
        "name": "v7a_m4_winter_pulse",
        "use_model": True,
        "residual_scale": 1.00,
        "max_delta_k": 0.75,
        "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        "v7_options": V7EconOptions(
            use_reward_aligned_cost=True,
            use_2d_pressure_opt=False,
            use_dynamic_boiler=False,
            use_winter_pulse_coast=True,
            use_asymmetric_vacancy=False,
            use_end_of_day_coasting=False,
        ).to_dict(),
    },
    {
        "name": "v7a_m5_m6_occ_eod",
        "use_model": True,
        "residual_scale": 1.00,
        "max_delta_k": 0.75,
        "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        "v7_options": V7EconOptions(
            use_reward_aligned_cost=False,
            use_2d_pressure_opt=False,
            use_dynamic_boiler=False,
            use_winter_pulse_coast=False,
            use_asymmetric_vacancy=True,
            use_end_of_day_coasting=True,
        ).to_dict(),
    },
    {
        "name": "v7a_full_no_ridge",
        "use_model": False,
        "residual_scale": 0.0,
        "max_delta_k": None,
        "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        "v7_options": V7EconOptions().to_dict(),
    },
    {
        "name": "v7a_full_econ_ridge",
        "use_model": True,
        "residual_scale": 1.00,
        "max_delta_k": 0.75,
        "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        "v7_options": V7EconOptions().to_dict(),
    },
    {
        "name": "v7a_full_econ_scale13",
        "use_model": True,
        "residual_scale": 1.00,
        "max_delta_k": 0.75,
        "economic_overrides": {"comfort_margin": 0.05, "vacancy_grace_steps": 6},
        "v7_options": V7EconOptions(energy_cost_scale=1.30).to_dict(),
    },
)


def build_v7_econ_policy_class(
    *,
    model_path: str | Path | None = None,
    expected_model_sha256: str | None = None,
    config: AdaptivePlantConfig | Mapping[str, Any] | str | Path | None = None,
    v7_options: V7EconOptions | Mapping[str, Any] | None = None,
    economic_overrides: Mapping[str, Any] | None = None,
    residual_scale_override: float | None = None,
    max_delta_k_override: float | None = None,
    policy_name: str = "ridge_v7_econ",
) -> type[ResidualV7EconPolicy]:
    """Build a zero-extra-arg policy class compatible with `evaluate.py` & Kaggle gateway."""
    resolved_cfg = resolve_vacancy_config(config)
    resolved_v7 = resolve_v7_econ_options(v7_options)
    resolved_econ = dict(economic_overrides or {})
    resolved_model = Path(model_path).resolve() if model_path is not None else None

    class BoundV7EconPolicy(ResidualV7EconPolicy):
        name = policy_name

        def __init__(self, building_meta_data, action_spec):
            super().__init__(
                building_meta_data,
                action_spec,
                model_path=resolved_model,
                expected_model_sha256=expected_model_sha256,
                config=resolved_cfg,
                v7_options=resolved_v7,
                economic_overrides=resolved_econ,
                residual_scale_override=residual_scale_override,
                max_delta_k_override=max_delta_k_override,
            )

    BoundV7EconPolicy.__name__ = f"BoundV7Econ_{policy_name}"
    return BoundV7EconPolicy


def _run_v7_econ_episode_worker(task: dict[str, Any]) -> dict[str, Any]:
    import sys

    comp_dir = Path(task["comp_dir"])
    if str(comp_dir) not in sys.path:
        sys.path.insert(0, str(comp_dir))
    from smart_buildings import evaluate as eval_mod

    receipt_path = Path(task["receipt_path"])
    if task["resume"] and receipt_path.is_file():
        cached = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            cached.get("policy") == task["policy"]
            and cached.get("building") == task["building"]
            and cached.get("weather") == task["weather"]
            and int(cached.get("steps", -1)) == int(task["steps"])
            and int(cached.get("seed", -1)) == int(task["seed"])
            and cached.get("v7_sha256") == task["v7_sha256"]
            and cached.get("model_sha256") == task["model_sha256"]
        ):
            cached["cached"] = True
            return cached

    t0 = time.time()
    prev_cwd = Path.cwd()
    try:
        os.chdir(comp_dir)
        scenario_dir = comp_dir / "smart_buildings/training_scenarios" / task["building"] / task["weather"]
        gin_config_path = scenario_dir / "config.gin"
        if not gin_config_path.is_file():
            raise FileNotFoundError(f"Missing scenario config.gin at {scenario_dir}")

        random.seed(int(task["seed"]))
        np.random.seed(int(task["seed"]))
        env = eval_mod.load_hybrid_environment(gin_config_path)
        tracker = eval_mod.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0

        building_meta_data = eval_mod.create_building_meta_data(env, scenario_dir)
        action_spec = env.action_spec()
        policy_cls = build_v7_econ_policy_class(
            model_path=task["model_path"],
            expected_model_sha256=task["model_sha256"],
            v7_options=task["v7_options"],
            economic_overrides=task["economic_overrides"],
            residual_scale_override=task["residual_scale"],
            max_delta_k_override=task["max_delta_k"],
            policy_name=task["policy"],
        )
        policy = policy_cls(building_meta_data, action_spec)
        tracker.reset()
        obs = tracker.last_obs
        n_steps = int(task["steps"])
        for _ in range(n_steps):
            action = eval_mod.validate_action(policy.get_action(obs), action_spec)
            obs, _reward, terminated, truncated, _ = tracker.step(action)
            if terminated or truncated:
                break

        tmp_save = receipt_path.parent / f"_tmp_{task['policy']}_{task['building']}_{task['weather']}"
        summary = eval_mod.save_data(tracker, tmp_save, task["policy"])
        metrics = _extract_metrics(summary, n_steps)
        shutil.rmtree(tmp_save, ignore_errors=True)
    finally:
        os.chdir(prev_cwd)

    row = {
        "policy": task["policy"],
        "building": task["building"],
        "weather": task["weather"],
        "steps": int(task["steps"]),
        "seed": int(task["seed"]),
        "score": metrics["score"],
        "comfort_regret": metrics["comfort_regret"],
        "energy_cost": metrics["energy_cost"],
        "carbon_emission": metrics["carbon_emission"],
        "fallback_steps": int(getattr(policy, "fallback_steps", 0)),
        "prediction_steps": int(getattr(policy, "prediction_steps", 0)),
        "residual_scale": float(task["residual_scale"]),
        "v7_sha256": task["v7_sha256"],
        "model_sha256": task["model_sha256"],
        "elapsed_s": round(time.time() - t0, 2),
        "cached": False,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    return row


def run_v7_econ_evaluation(
    *,
    comp_dir: str | Path,
    model_path: str | Path | None,
    output_dir: str | Path,
    specs: Sequence[Mapping[str, Any]] = DEFAULT_V7_ECON_ABLATION_SPECS,
    scenarios: Sequence[tuple[str, str]] = HOLDOUT_10_SCENARIOS,
    steps: int = 8640,
    seed: int = 42,
    resume: bool = True,
    num_workers: int = 4,
    expected_model_sha256: str | None = None,
    episode_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate Gen-4A ablation/candidate specs in parallel with receipt caching."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipts_dir = out / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    resolved_model = Path(model_path).resolve() if model_path is not None else None
    model_sha = sha256_file(resolved_model) if resolved_model is not None else None
    if expected_model_sha256 is not None and model_sha is not None and model_sha != expected_model_sha256:
        raise ValueError(f"Model SHA mismatch: expected {expected_model_sha256}, got {model_sha}")

    tasks: list[dict[str, Any]] = []
    for spec in specs:
        name = str(spec["name"])
        use_model = bool(spec.get("use_model", True))
        v7_opts = resolve_v7_econ_options(spec.get("v7_options"))
        econ_ov = dict(spec.get("economic_overrides") or {})
        r_scale = float(spec.get("residual_scale", 1.0 if use_model else 0.0))
        max_d = spec.get("max_delta_k", 0.75 if use_model else None)
        for building, weather in scenarios:
            receipt = receipts_dir / f"{name}__{building}__{weather}.json"
            tasks.append(
                {
                    "comp_dir": str(Path(comp_dir).resolve()),
                    "policy": name,
                    "building": building,
                    "weather": weather,
                    "steps": int(steps),
                    "seed": int(seed),
                    "resume": bool(resume),
                    "receipt_path": str(receipt),
                    "model_path": str(resolved_model) if (use_model and resolved_model is not None) else None,
                    "model_sha256": model_sha if (use_model and resolved_model is not None) else None,
                    "v7_options": v7_opts.to_dict(),
                    "v7_sha256": v7_opts.sha256(),
                    "economic_overrides": econ_ov,
                    "residual_scale": r_scale,
                    "max_delta_k": None if max_d is None else float(max_d),
                }
            )

    runner = episode_runner or _run_v7_econ_episode_worker
    rows: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for t in tasks:
        rp = Path(t["receipt_path"])
        if t["resume"] and rp.is_file():
            cached = json.loads(rp.read_text(encoding="utf-8"))
            if (
                cached.get("policy") == t["policy"]
                and cached.get("building") == t["building"]
                and cached.get("weather") == t["weather"]
                and int(cached.get("steps", -1)) == int(t["steps"])
                and int(cached.get("seed", -1)) == int(t["seed"])
                and cached.get("v7_sha256") == t["v7_sha256"]
                and cached.get("model_sha256") == t["model_sha256"]
            ):
                cached["cached"] = True
                rows.append(cached)
                print(
                    f"[CACHE] {cached['policy']:24s} | {cached['building']}/{cached['weather']:12s} | "
                    f"score={cached['score']:.6f}",
                    flush=True,
                )
                continue
        pending.append(t)

    use_pool = int(num_workers) > 1 and len(pending) > 1 and episode_runner is None
    if use_pool:
        start_method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        workers = min(int(num_workers), len(pending), os.cpu_count() or int(num_workers))
        print(
            f"Evaluating {len(pending)} uncached Gen-4A episodes across {workers} CPU workers ({start_method})...",
            flush=True,
        )
        ctx = multiprocessing.get_context(start_method)
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = [ex.submit(runner, t) for t in pending]
            for fut in as_completed(futs):
                row = fut.result()
                rows.append(row)
                tag = "CACHE" if row.get("cached") else "V7A  "
                print(
                    f"[{tag}] {row['policy']:24s} | {row['building']}/{row['weather']:12s} | "
                    f"score={row['score']:.6f} (C={row['comfort_regret']:.5f} "
                    f"E={row['energy_cost']:.5f} Cb={row['carbon_emission']:.5f} fb={row['fallback_steps']})",
                    flush=True,
                )
    else:
        for t in pending:
            row = runner(t)
            rows.append(row)
            tag = "CACHE" if row.get("cached") else "V7A  "
            print(
                f"[{tag}] {row['policy']:24s} | {row['building']}/{row['weather']:12s} | "
                f"score={row['score']:.6f} (C={row['comfort_regret']:.5f} "
                f"E={row['energy_cost']:.5f} Cb={row['carbon_emission']:.5f} fb={row['fallback_steps']})",
                flush=True,
            )

    rows.sort(key=lambda r: (r["policy"], r["building"], r["weather"]))

    # Aggregate summaries vs reference spec (first spec in list)
    ref_name = str(specs[0]["name"])
    by_policy: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_policy.setdefault(r["policy"], []).append(r)
    ref_map = {(r["building"], r["weather"]): float(r["score"]) for r in by_policy.get(ref_name, [])}
    ref_mean = float(np.mean(list(ref_map.values()))) if ref_map else None

    summaries: list[dict[str, Any]] = []
    for spec in specs:
        name = str(spec["name"])
        grp = by_policy.get(name, [])
        if not grp:
            continue
        mean_score = float(np.mean([r["score"] for r in grp]))
        delta_pct = (
            None
            if (ref_mean is None or name == ref_name or ref_mean <= 0.0)
            else 100.0 * (mean_score - ref_mean) / ref_mean
        )
        wins = (
            None
            if name == ref_name or not ref_map
            else sum(1 for r in grp if float(r["score"]) < ref_map.get((r["building"], r["weather"]), np.inf))
        )
        summaries.append(
            {
                "policy": name,
                "num_scenarios": len(grp),
                "mean_score": mean_score,
                "delta_vs_ref_pct": delta_pct,
                "wins_vs_ref": wins,
                "mean_comfort_regret": float(np.mean([r["comfort_regret"] for r in grp])),
                "mean_energy_cost": float(np.mean([r["energy_cost"] for r in grp])),
                "mean_carbon_emission": float(np.mean([r["carbon_emission"] for r in grp])),
                "total_fallback_steps": int(sum(r["fallback_steps"] for r in grp)),
                "residual_scale": float(spec.get("residual_scale", 0.0)),
                "v7_sha256": resolve_v7_econ_options(spec.get("v7_options")).sha256(),
            }
        )
    summaries.sort(key=lambda s: s["mean_score"])

    # Write CSV & JSON artifacts
    with (out / "evaluation_results.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = [
            "policy", "building", "weather", "steps", "seed", "score",
            "comfort_regret", "energy_cost", "carbon_emission",
            "fallback_steps", "prediction_steps", "residual_scale",
            "v7_sha256", "model_sha256", "elapsed_s",
        ]
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    with (out / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = [
            "policy", "num_scenarios", "mean_score", "delta_vs_ref_pct", "wins_vs_ref",
            "mean_comfort_regret", "mean_energy_cost", "mean_carbon_emission",
            "total_fallback_steps", "residual_scale", "v7_sha256",
        ]
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_policy": ref_name,
        "steps": int(steps),
        "seed": int(seed),
        "model_path": str(resolved_model) if resolved_model is not None else None,
        "model_sha256": model_sha,
        "summaries": summaries,
        "rows": rows,
    }
    (out / "evaluation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _collect_v7_econ_episode_worker(task: dict[str, Any]) -> dict[str, Any]:
    import sys

    comp_dir = Path(task["comp_dir"])
    if str(comp_dir) not in sys.path:
        sys.path.insert(0, str(comp_dir))
    from smart_buildings import evaluate as eval_mod

    policy_dir = Path(task["policy_dir"])
    summary_path = policy_dir / "summary.json"
    rollout_path = policy_dir / "rollout.npz"
    res_path = policy_dir / "thermal_residuals.npz"
    if task["resume"] and summary_path.is_file() and rollout_path.is_file() and res_path.is_file():
        cached = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            cached.get("policy_key") == V7_ECON_POLICY_KEY
            and int(cached.get("total_steps", cached.get("steps", -1))) == int(task["steps"])
            and cached.get("v7_sha256") == task["v7_sha256"]
        ):
            with np.load(res_path, allow_pickle=False) as res:
                valid = res["valid_mask"]
                r_mae = float(np.mean(np.abs(res["r_free_target"][valid]))) if np.any(valid) else 0.0
                valid_cnt = int(valid.sum())
            metrics = _extract_metrics(cached, int(task["steps"]))
            return {
                "policy_key": V7_ECON_POLICY_KEY,
                "building": task["building"],
                "weather": task["weather"],
                "steps": int(task["steps"]),
                "seed": int(task["seed"]),
                "score": metrics["score"],
                "valid_residual_steps": valid_cnt,
                "r_free_mae_k": r_mae,
                "v7_sha256": task["v7_sha256"],
                "cached": True,
            }

    t0 = time.time()
    prev_cwd = Path.cwd()
    try:
        os.chdir(comp_dir)
        scenario_dir = comp_dir / "smart_buildings/training_scenarios" / task["building"] / task["weather"]
        gin_config_path = scenario_dir / "config.gin"
        if not gin_config_path.is_file():
            raise FileNotFoundError(f"Missing scenario config.gin at {scenario_dir}")

        random.seed(int(task["seed"]))
        np.random.seed(int(task["seed"]))
        env = eval_mod.load_hybrid_environment(gin_config_path)
        tracker = eval_mod.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0

        building_meta_data = eval_mod.create_building_meta_data(env, scenario_dir)
        action_spec = env.action_spec()
        teacher = InstrumentedV7EconTeacher(
            building_meta_data,
            action_spec,
            v7_options=task["v7_options"],
            economic_overrides=task["economic_overrides"],
        )
        tracker.reset()
        obs = tracker.last_obs
        rollout_records: list[dict[str, Any]] = []
        n_steps = int(task["steps"])
        for _ in range(n_steps):
            observation = np.asarray(obs).copy()
            action = eval_mod.validate_action(teacher.get_action(obs), action_spec)
            obs, reward, terminated, truncated, _ = tracker.step(action)
            rollout_records.append(
                {
                    "observation": observation,
                    "continuous_action": action["continuous_action"].copy(),
                    "discrete_action": action["discrete_action"].copy(),
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
            )
            if terminated or truncated:
                break

        policy_dir.mkdir(parents=True, exist_ok=True)
        metadata_keys = (
            "observation_field_names", "n_discrete_action", "n_continuous_action",
            "temp_indices", "pressure_indices", "water_indices", "recirculation_indices",
            "zone_action_indices", "zone_temp_indices", "ahu_zone_assignments",
            "observation_normalization_metadata", "action_normalization_metadata",
        )
        action_fields: dict[str, list[dict[str, str]]] = {"continuous_actions": [], "discrete_actions": []}
        for device, field in env._device_action_tuples:
            key = "discrete_actions" if "run_command" in field else "continuous_actions"
            action_fields[key].append({"device": str(device), "setpoint": str(field)})

        metadata = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "building": task["building"],
            "weather": task["weather"],
            "episode_id": f"{task['building']}/{task['weather']}/{V7_ECON_POLICY_KEY}",
            "policy_key": V7_ECON_POLICY_KEY,
            "policy_name": V7_ECON_POLICY_KEY,
            "requested_steps": n_steps,
            "stopped_by_step_limit": not (rollout_records[-1]["terminated"] or rollout_records[-1]["truncated"]),
            "v7_sha256": task["v7_sha256"],
            "building_metadata": {k: building_meta_data[k] for k in metadata_keys},
            "action_fields": action_fields,
        }
        _save_rollout_files(rollout_records, policy_dir, metadata)
        residuals = teacher.build_residual_arrays()
        np.savez_compressed(res_path, **residuals)

        summary = eval_mod.save_data(tracker, policy_dir.parent, V7_ECON_POLICY_KEY)
        summary["policy_key"] = V7_ECON_POLICY_KEY
        summary["v7_sha256"] = task["v7_sha256"]
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        metrics = _extract_metrics(summary, len(rollout_records))
    finally:
        os.chdir(prev_cwd)

    valid = residuals["valid_mask"]
    r_mae = float(np.mean(np.abs(residuals["r_free_target"][valid]))) if np.any(valid) else 0.0
    return {
        "policy_key": V7_ECON_POLICY_KEY,
        "building": task["building"],
        "weather": task["weather"],
        "steps": len(rollout_records),
        "seed": int(task["seed"]),
        "score": metrics["score"],
        "valid_residual_steps": int(np.sum(valid)),
        "r_free_mae_k": r_mae,
        "v7_sha256": task["v7_sha256"],
        "elapsed_s": round(time.time() - t0, 2),
        "cached": False,
    }


def collect_v7_econ_rollouts(
    *,
    comp_dir: str | Path,
    output_dir: str | Path,
    v7_options: V7EconOptions | Mapping[str, Any] | None = None,
    economic_overrides: Mapping[str, Any] | None = None,
    scenarios: Sequence[tuple[str, str]] = TRAIN_20_SCENARIOS,
    steps: int = 8640,
    seed: int = 42,
    resume: bool = True,
    num_workers: int = 4,
    episode_collector: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect on-policy Gen-4A rollouts strictly on training buildings (0% leakage)."""
    for building, _weather in scenarios:
        if building not in TRAIN_BUILDINGS:
            raise ValueError(
                f"Holdout leakage blocked: {building!r} not in TRAIN_BUILDINGS {sorted(TRAIN_BUILDINGS)}"
            )
    v7_opts = resolve_v7_econ_options(v7_options)
    econ_ov = dict(economic_overrides or {"comfort_margin": 0.05, "vacancy_grace_steps": 6})
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rollouts_root = out / "collected_v7_econ_train"
    rollouts_root.mkdir(parents=True, exist_ok=True)

    tasks = [
        {
            "comp_dir": str(Path(comp_dir).resolve()),
            "building": b,
            "weather": w,
            "steps": int(steps),
            "seed": int(seed),
            "resume": bool(resume),
            "policy_dir": str(rollouts_root / b / w / V7_ECON_POLICY_KEY),
            "v7_options": v7_opts.to_dict(),
            "v7_sha256": v7_opts.sha256(),
            "economic_overrides": econ_ov,
        }
        for b, w in scenarios
    ]
    runner = episode_collector or _collect_v7_econ_episode_worker
    summaries: list[dict[str, Any]] = []
    use_pool = int(num_workers) > 1 and len(tasks) > 1 and episode_collector is None
    if use_pool:
        start_method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        workers = min(int(num_workers), len(tasks), os.cpu_count() or int(num_workers))
        print(
            f"Collecting {len(tasks)} Gen-4A rollout episodes across {workers} CPU workers ({start_method})...",
            flush=True,
        )
        ctx = multiprocessing.get_context(start_method)
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for fut in as_completed([ex.submit(runner, t) for t in tasks]):
                s = fut.result()
                summaries.append(s)
                tag = "CACHE " if s.get("cached") else "V7-COL"
                print(
                    f"[{tag}] {s['building']}/{s['weather']:12s} | score={s['score']:.5f} | "
                    f"r_free MAE={s['r_free_mae_k']:.4f}K",
                    flush=True,
                )
    else:
        for t in tasks:
            s = runner(t)
            summaries.append(s)
            tag = "CACHE " if s.get("cached") else "V7-COL"
            print(
                f"[{tag}] {s['building']}/{s['weather']:12s} | score={s['score']:.5f} | "
                f"r_free MAE={s['r_free_mae_k']:.4f}K",
                flush=True,
            )

    summaries.sort(key=lambda s: (s["building"], s["weather"]))
    # Write standard collection_manifest.json compatible with `rollout_dataset.load_collection`
    manifest_entries = [
        {
            "building": s["building"],
            "weather": s["weather"],
            "policy": V7_ECON_POLICY_KEY,
            "relative_directory": f"{s['building']}/{s['weather']}/{V7_ECON_POLICY_KEY}",
            "num_steps": int(s["steps"]),
        }
        for s in summaries
    ]
    manifest = {
        "schema_version": 1,
        "policy": V7_ECON_POLICY_KEY,
        "v7_sha256": v7_opts.sha256(),
        "episodes": manifest_entries,
    }
    (rollouts_root / "collection_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy_key": V7_ECON_POLICY_KEY,
        "v7_options": v7_opts.to_dict(),
        "v7_sha256": v7_opts.sha256(),
        "economic_overrides": econ_ov,
        "rollouts_root": str(rollouts_root),
        "num_scenarios": len(summaries),
        "mean_train_score": float(np.mean([s["score"] for s in summaries])) if summaries else None,
        "mean_r_free_mae_k": float(np.mean([s["r_free_mae_k"] for s in summaries])) if summaries else None,
        "episodes": summaries,
    }
    (out / "collection_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def train_v7_econ_residual_ridge(
    *,
    rollouts_dir: str | Path,
    output_dir: str | Path,
    expected_steps: int = 8640,
    feature_version: str = "zone-v2-linear",
    regime_mode: str = "comfort_hc",
    alpha: float = 50000.0,
    residual_scale: float = 1.0,
    max_delta_k: float = 0.75,
    train_fraction: float = 0.8,
    purge_steps: int = 288,
    stride: int = 1,
) -> dict[str, Any]:
    """Train an on-policy 4-Way Residual-Load Ridge model on collected V7-Econ rollouts."""
    if feature_version not in FEATURE_SCHEMAS:
        raise ValueError(f"Unsupported feature_version: {feature_version}")
    root = Path(rollouts_dir).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    _manifest, episodes = load_collection(
        root, expected_steps=int(expected_steps), expected_policy=V7_ECON_POLICY_KEY
    )

    x_fit_parts: list[np.ndarray] = []
    y_fit_parts: list[np.ndarray] = []
    x_val_parts: list[np.ndarray] = []
    y_val_parts: list[np.ndarray] = []

    for ep in episodes:
        enc = ZoneFeatureEncoder(ep["metadata"]["building_metadata"], feature_version=feature_version)
        targets_full, valid_mask = _load_episode_residuals(root, ep, enc)
        feats = enc.transform(ep["observations"]).astype(np.float32, copy=False)
        fit_idx, val_idx = temporal_indices(
            len(ep["rewards"]),
            train_fraction=train_fraction,
            purge_steps=purge_steps,
            stride=stride,
        )
        fit_idx = fit_idx[valid_mask[fit_idx]]
        val_idx = val_idx[valid_mask[val_idx]]
        if len(fit_idx):
            x_fit_parts.append(feats[fit_idx].reshape(-1, feats.shape[-1]))
            y_fit_parts.append(targets_full[fit_idx].reshape(-1, 1))
        if len(val_idx):
            x_val_parts.append(feats[val_idx].reshape(-1, feats.shape[-1]))
            y_val_parts.append(targets_full[val_idx].reshape(-1, 1))

    x_fit = np.concatenate(x_fit_parts, axis=0)
    y_fit = np.concatenate(y_fit_parts, axis=0)
    x_val = np.concatenate(x_val_parts, axis=0)
    y_val = np.concatenate(y_val_parts, axis=0)
    del x_fit_parts, y_fit_parts, x_val_parts, y_val_parts
    gc.collect()

    model = ResidualLoadRidgeModel.fit(
        x_fit,
        y_fit,
        alpha=float(alpha),
        feature_version=feature_version,
        regime_mode=regime_mode,
        max_delta_k=float(max_delta_k),
        residual_scale=float(residual_scale),
        min_model_updates=DEFAULT_MIN_MODEL_UPDATES,
    )
    val_pred = model.predict(x_val)
    metrics = _regression_metrics(y_val, val_pred)
    model_path = out / "thermal_residual_ridge.npz"
    model.save(model_path)
    model_sha = sha256_file(model_path)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_kind": RESIDUAL_MODEL_KIND,
        "feature_version": feature_version,
        "regime_mode": regime_mode,
        "alpha": float(alpha),
        "residual_scale": float(residual_scale),
        "max_delta_k": float(max_delta_k),
        "fit_rows": int(len(x_fit)),
        "val_rows": int(len(x_val)),
        "val_metrics": metrics,
        "regime_counts": list(model.regime_counts),
        "model_path": str(model_path),
        "model_sha256": model_sha,
    }
    (out / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
