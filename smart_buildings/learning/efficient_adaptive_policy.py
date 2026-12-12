"""Causal temperature lead and airflow-preserving fan reset for the frozen plant.

No simulator state or building/weather identifiers enter inference. The original
AdaptivePlantPolicy is deliberately unchanged so the champion stays reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantPolicy


@dataclass(frozen=True)
class EfficiencyConfig:
    pressure_reset: bool = True
    lead_steps: float = 0.0
    trend_alpha: float = 0.5
    max_prediction_k: float = 1.0
    # Explicit simulator ventilation constraints, not action-normalizer bounds.
    min_static_pressure_pa: float = 200.0
    min_damper: float = 0.1

    def __post_init__(self):
        values = (self.lead_steps, self.trend_alpha, self.max_prediction_k,
                  self.min_static_pressure_pa, self.min_damper)
        if not all(np.isfinite(v) for v in values):
            raise ValueError("Efficiency parameters must be finite")
        if not (0 <= self.lead_steps <= 6 and 0 < self.trend_alpha <= 1
                and 0 <= self.max_prediction_k <= 3
                and 0 < self.min_static_pressure_pa <= 2000
                and 0 < self.min_damper <= 1):
            raise ValueError("Invalid efficiency parameters")


class EfficientAdaptivePolicy(AdaptivePlantPolicy):
    """Wrap the same adaptive controller with independently measurable mechanisms."""

    name = "efficient_adaptive"

    def __init__(self, building_meta_data, action_spec, config=None, efficiency=None):
        self.efficiency = efficiency if isinstance(efficiency, EfficiencyConfig) else EfficiencyConfig(**(efficiency or {}))
        super().__init__(building_meta_data, action_spec, config=config)
        self._temperature_indices = np.array([
            z["temp_idx"] for ctrl in self.ahu_controllers for z in ctrl["zones"]
        ], dtype=int)
        self._pressure_ranges = []
        normalizers = building_meta_data["action_normalization_metadata"]
        for ctrl in self.ahu_controllers:
            key = ctrl["ahu_id"] + "_supply_air_static_pressure_setpoint"
            limits = normalizers.get(key, normalizers.get("supply_air_static_pressure_setpoint"))
            if limits is None:
                raise ValueError(f"Missing pressure action normalization for {key}")
            lo, hi = float(limits["min_native_value"]), float(limits["max_native_value"])
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi
                    and lo <= self.efficiency.min_static_pressure_pa <= hi):
                raise ValueError("Unsupported pressure action range")
            self._pressure_ranges.append((lo, hi))

    def reset(self):
        super().reset()
        self._previous_temperatures = None
        self._temperature_trend = None

    def _reset_pressure(self, action):
        """Minimize P subject to each original damper * sqrt(P) staying fixed.

        The 0 Pa lower action bound is distinct from the 200 Pa running floor.
        Using 200 as the normalizer bound silently changes the airflow.
        """
        continuous, discrete = action["continuous_action"], action["discrete_action"]
        for ctrl, (lo, hi) in zip(self.ahu_controllers, self._pressure_ranges):
            idx = ctrl["pressure_idx"]
            if idx is None or not discrete[ctrl["run_discrete_idx"]] or not ctrl["zones"]:
                continue
            dampers = [z["damper_idx"] for z in ctrl["zones"]]
            if any(j is None for j in dampers):
                continue  # Cannot preserve a zone whose damper is not controllable.
            physical = np.maximum(self.efficiency.min_damper, (continuous[dampers].astype(float) + 1) / 2)
            old_pa = max(self.efficiency.min_static_pressure_pa, lo + (float(continuous[idx]) + 1) * (hi - lo) / 2)
            new_pa = max(self.efficiency.min_static_pressure_pa, old_pa * float(physical.max()) ** 2)
            if new_pa >= old_pa - 1e-6:
                continue
            continuous[dampers] = (2 * np.minimum(1., physical * np.sqrt(old_pa / new_pa)) - 1).astype(np.float32)
            continuous[idx] = np.float32(2 * (new_pa - lo) / (hi - lo) - 1)
        return action

    def get_action(self, obs):
        current = np.asarray(obs, dtype=np.float64)
        if not np.isfinite(current).all():
            raise ValueError("Nonfinite observation")
        temperatures = current[self._temperature_indices] * self._zone_std + self._zone_mean
        if self._previous_temperatures is None:
            self._temperature_trend = np.zeros_like(temperatures)
        else:
            delta = temperatures - self._previous_temperatures
            alpha = self.efficiency.trend_alpha
            self._temperature_trend = (1 - alpha) * self._temperature_trend + alpha * delta
        self._previous_temperatures = temperatures.copy()
        adjusted = current.copy()
        prediction = np.clip(self.efficiency.lead_steps * self._temperature_trend,
                             -self.efficiency.max_prediction_k, self.efficiency.max_prediction_k)
        adjusted[self._temperature_indices] += prediction / self._zone_std
        action = super().get_action(adjusted)
        if self.efficiency.pressure_reset:
            self._reset_pressure(action)
        return action
