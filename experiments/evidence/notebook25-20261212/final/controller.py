from __future__ import annotations

import re
from collections import deque
from types import SimpleNamespace
from typing import Any

import numpy as np


class AdaptivePlantPolicy:
    """Lớp điều khiển nền cho các nhóm AHU và VAV."""

    name = "adaptive_plant"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        config=None,
    ):
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.cfg = SimpleNamespace(**(config or FROZEN_CONFIG))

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
                zones.append(
                    {
                        "vav_id": vav_id,
                        "temp_idx": t_idx,
                        "lo_idx": self._name_to_idx.get(
                            f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"
                        ),
                        "hi_idx": self._name_to_idx.get(
                            f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"
                        ),
                        "damper_idx": act_map.get("supply_air_damper_percentage_command"),
                        "reheat_idx": act_map.get("reheat_valve_percentage_command"),
                    }
                )

            self.ahu_controllers.append(
                {
                    "ahu_id": ahu_id,
                    "temp_idx": self.temp_indices[i],
                    "pressure_idx": self.pressure_indices[i]
                    if i < len(self.pressure_indices)
                    else None,
                    "recirc_idx": self.recirculation_indices[i]
                    if i < len(self.recirculation_indices)
                    else None,
                    "oat_idx": self._name_to_idx.get(
                        f"ahs_{ahu_id}_outside_air_temperature_sensor"
                    ),
                    "supply_idx": self._name_to_idx.get(
                        f"ahs_{ahu_id}_supply_air_temperature_sensor"
                    ),
                    "run_discrete_idx": i,
                    "zones": zones,
                }
            )

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        )
        self.water_discrete_idx = self.n_discrete - 1

    def reset(self):
        """Các lớp con xóa lịch sử cảm biến và lệnh khi bắt đầu một kỳ mới."""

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
        obs: np.ndarray, zone: dict[str, Any], lo: float, hi: float
    ) -> tuple[float, float]:
        lo_idx, hi_idx = zone["lo_idx"], zone["hi_idx"]
        z_lo = float(obs[lo_idx]) if lo_idx is not None else lo
        z_hi = float(obs[hi_idx]) if hi_idx is not None else hi
        if not np.isfinite(z_lo) or not np.isfinite(z_hi) or z_hi <= z_lo:
            return lo, hi
        return z_lo, z_hi

class ThermalLoadPolicy(AdaptivePlantPolicy):
    name = "thermal_load"

    def __init__(self, building_meta_data, action_spec, config=None):
        super().__init__(building_meta_data, action_spec, config)
        self.zones = [z for c in self.ahu_controllers for z in c["zones"]]
        self.t_indices = np.array([z["temp_idx"] for z in self.zones])
        self.groups = []
        start = 0
        for ctrl in self.ahu_controllers:
            self.groups.append(np.arange(start, start + len(ctrl["zones"])))
            start += len(ctrl["zones"])
        self.tw_idx = self._name_to_idx.get("hws_supply_water_temperature_sensor")
        self.reset()

    def reset(self):
        super().reset()
        n = sum(len(c["zones"]) for c in self.ahu_controllers)
        self.theta = np.tile([0.55, 0.35, 0.0], (n, 1))
        self.covariance = np.tile(np.diag([0.1, 1.0, 0.002]), (n, 1, 1))
        self.history = deque(maxlen=2)
        self.previous_temperature = None
        self.previous_delta = None
        self.previous_q = None
        self.model_updates = 0
        self.diagnostic = {}
        self.last_tick = None
        self.closing_steps = 0

    def _closing_interval(self, obs):
        """Cờ soon nhìn trước một giờ, tương ứng 12 lần lấy mẫu."""
        tick = (
            int(
                np.rint(
                    np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx]) * 288 / (2 * np.pi)
                )
            )
            % 288
        )
        if self.last_tick is None or (tick - self.last_tick) % 288 != 1:
            self.closing_steps = 0
        self.last_tick = tick
        in_last_hour = obs[self.comfort_now_idx] > 0.5 and obs[self.comfort_soon_idx] <= 0.5
        self.closing_steps = self.closing_steps + 1 if in_last_hour else 0
        return self.closing_steps == 12

    def _physical(self, action, obs_at_action, start_temperature):
        """Ước lượng nhiệt cấp từ lệnh trước: q = coil + g * (supply - T_end)."""
        n = len(self.zones)
        g, supply, coil = np.zeros(n), np.zeros(n), np.zeros(n)
        a, d = action["continuous_action"], action["discrete_action"]
        tw = float(obs_at_action[self.tw_idx]) if self.tw_idx is not None else 310.0
        wp = (
            max(0.0, 10 * (float(a[self.water_pressure_idx]) + 1))
            if self.water_pressure_idx is not None
            else 20.0
        )
        if not d[self.water_discrete_idx]:
            wp = 0.0
        for ctrl, inds in zip(self.ahu_controllers, self.groups):
            if not d[ctrl["run_discrete_idx"]] or not len(inds):
                continue
            dampers = np.maximum(
                0.1, (a[[z["damper_idx"] for z in ctrl["zones"]]].astype(float) + 1) / 2
            )
            pressure = max(200.0, 1000 * (float(a[ctrl["pressure_idx"]]) + 1))
            flow = 2 * dampers * np.sqrt(pressure / 2000)
            if flow.sum() > 20:
                flow *= 20 / flow.sum()
            recirc = min(0.7, (float(a[ctrl["recirc_idx"]]) + 1) / 2)
            oat = float(obs_at_action[ctrl["oat_idx"]])
            mixed = (
                recirc * np.dot(flow, start_temperature[inds]) / max(flow.sum(), 1e-8)
                + (1 - recirc) * oat
            )
            ts = min(295 + 10 * float(a[ctrl["temp_idx"]]), mixed)
            g[inds] = 1206 * flow
            supply[inds] = ts
            valve = (a[[z["reheat_idx"] for z in ctrl["zones"]]].astype(float) + 1) / 2
            water_duty = 125.4 * valve * np.sqrt(wp) * (tw - ts)
            limit = g[inds] * max(0.0, min(tw, 308.15) - ts)
            coil[inds] = np.minimum(np.maximum(water_duty, 0.0), limit)
        return g, supply, coil

    def _update(self, temperature):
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
                        (observed_q - self.previous_q) / 1000,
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
            now = (temperature + aa * delta + bb * (coil + g * ts - observed_q) / 1000 + cc) / (
                1 + bb * g / 1000
            )
            last_q = coil + g * (ts - now)
            free = now + aa * (now - temperature) - bb * last_q / 1000 + cc
        else:
            now = temperature.copy()
            free = temperature.copy()
        self.previous_delta = delta.copy()
        self.previous_q = None if observed_q is None else observed_q.copy()
        self.previous_temperature = temperature.copy()
        return now, np.clip(free, temperature - 10, temperature + 10)

    @staticmethod
    def _cost(pred, lo, hi, electricity=0.0, heat=0.0):
        deviation = np.maximum(lo - pred, 0.0) + np.maximum(pred - hi, 0.0)
        return float(
            (deviation + np.maximum(deviation - 5, 0.0) ** 2 / 5).sum()
            + electricity / 6000
            + heat / 10000
        )

    def get_action(self, obs):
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
        bands = np.asarray(bands)
        a = np.full(self.n_continuous, -1.0, np.float32)
        d = np.zeros(self.n_discrete, np.int32)
        for j in self.recirculation_indices:
            a[j] = 1.0
        tw = float(obs[self.tw_idx]) if self.tw_idx is not None else 310.0
        need_water = False
        closing = self._closing_interval(obs)
        for ctrl, inds in zip(self.ahu_controllers, self.groups):
            if closing or not len(inds):
                continue
            result = self._allocate(
                ctrl,
                inds,
                now[inds],
                free[inds],
                bands[inds, 0],
                bands[inds, 1],
                tw,
                float(obs[ctrl["oat_idx"]]),
            )
            if result is None:
                continue
            setpoint, pressure, recirc, damper, valve, pred = result

            # Cùng nhiệt độ gió cấp, tăng gió ngoài nếu điện máy nén giảm
            # nhiều hơn điện quạt thải tăng thêm. Chừa biên cho sai số dự báo.
            outdoor = float(obs[ctrl["oat_idx"]])
            if recirc > 0.0 and setpoint + 0.05 <= outdoor:
                weights = damper / damper.sum()
                return_now = float(weights @ now[inds])
                return_end = float(weights @ pred)
                fan_gap = pressure * 3.5 / (1207.2 * 0.9)
                if return_now > setpoint + 0.1 and return_end > outdoor + fan_gap + 0.15:
                    recirc = 0.0
            d[ctrl["run_discrete_idx"]] = 1
            a[ctrl["temp_idx"]] = (setpoint - 295) / 10
            a[ctrl["pressure_idx"]] = pressure / 1000 - 1
            a[ctrl["recirc_idx"]] = 2 * recirc - 1
            a[[z["damper_idx"] for z in ctrl["zones"]]] = 2 * damper - 1
            a[[z["reheat_idx"] for z in ctrl["zones"]]] = 2 * valve - 1
            need_water |= bool(np.max(valve, initial=0) > 1e-6)
        if self.water_temp_idx is not None:
            a[self.water_temp_idx] = -1.0
        if self.water_pressure_idx is not None:
            a[self.water_pressure_idx] = 1.0 if need_water else -1.0
        d[self.water_discrete_idx] = int(need_water)
        action = {"continuous_action": np.clip(a, -1, 1), "discrete_action": d}
        self.history.append(({k: v.copy() for k, v in action.items()}, obs.copy()))
        self.diagnostic = {"now": now, "free": free, "theta": self.theta.copy()}
        return action

class FastThermalLoadPolicy(ThermalLoadPolicy):
    def _grid(self, inds, now, free, lower, upper, tw, oat, zonal):
        """So sánh sáu mức nhiệt độ gió cấp với phương án tắt AHU."""
        b = self.theta[inds, 1] / 1000
        target = np.clip(free, lower, upper)
        request = (target - free) / b
        setpoints = np.array([285.0, 288.0, 291.0, 294.0, 297.0, 305.0])
        flow = np.full((6, len(inds)), 0.0632455532)
        recirc = np.full(6, 0.7)

        if zonal:
            heat_gap = np.maximum(0.5, min(tw, 308.15) - lower)
        else:
            heat_gap = max(0.5, min(tw, 308.15) - float(np.max(lower)))
        for _ in range(2):
            # Tính gió hồi theo từng phương án lưu lượng.
            ret = np.array([float(np.dot(row, now) / max(row.sum(), 1e-8)) for row in flow])
            mixed = recirc * ret + (1 - recirc) * oat
            ts = np.minimum(setpoints, mixed)
            mask = (oat < ret) & (oat <= setpoints) & (setpoints < 0.7 * ret + 0.3 * oat)
            if np.any(mask):
                recirc[mask] = np.clip((setpoints[mask] - oat) / (ret[mask] - oat), 0.0, 0.7)
                mixed[mask] = recirc[mask] * ret[mask] + (1 - recirc[mask]) * oat
                ts[mask] = np.minimum(setpoints[mask], mixed[mask])
            heat_flow = np.maximum(request, 0) / (1206 * heat_gap)
            water_max = 125.4 * np.sqrt(20) * np.maximum(tw - ts, 0.0)
            peak_flow = water_max / (1206 * np.maximum(min(tw, 308.15) - ts, 0.1))
            heat_flow = np.minimum(heat_flow[None, :], peak_flow[:, None])
            cool_gap = np.maximum(upper[None, :] - ts[:, None], 0.1)
            cool_flow = np.maximum(-request, 0)[None, :] / (1206 * cool_gap)
            wanted = np.maximum(heat_flow, cool_flow)
            pressure = np.array(
                [float(np.clip(2000 * (row.max(initial=0) / 2) ** 2, 200, 2000)) for row in wanted]
            )
            maximum = 2 * np.sqrt(pressure / 2000)
            flow = np.clip(wanted, 0.1 * maximum[:, None], maximum[:, None])
        g = 1206 * flow
        coil = np.maximum(
            (lower - free)[None, :] / b[None, :] + g * (lower[None, :] - ts[:, None]), 0.0
        )
        coil_cap = np.minimum(
            125.4 * np.sqrt(20) * np.maximum(tw - ts, 0)[:, None],
            g * np.maximum(min(tw, 308.15) - ts, 0)[:, None],
        )
        coil = np.minimum(coil, coil_cap)
        pred = (free[None, :] + b[None, :] * (coil + g * ts[:, None])) / (1 + b[None, :] * g)
        fan = flow.sum(axis=1) * pressure * (2 - recirc) / 0.9
        cooling = np.maximum(mixed - ts, 0) * g.sum(axis=1) / 3.0
        deviation = np.maximum(lower[None, :] - pred, 0.0) + np.maximum(pred - upper[None, :], 0.0)
        costs = (
            (deviation + np.maximum(deviation - 5, 0.0) ** 2 / 5).sum(axis=1)
            + (fan + cooling) / 6000
            + coil.sum(axis=1) / 10000
        )
        choice = int(np.argmin(np.r_[self._cost(free, lower, upper), costs])) - 1
        if choice < 0:
            return None
        valve = coil[choice] / max(125.4 * np.sqrt(20) * max(tw - ts[choice], 0), 1e-8)
        return (
            float(setpoints[choice]),
            float(pressure[choice]),
            float(recirc[choice]),
            flow[choice] / maximum[choice],
            valve,
            pred[choice],
        )

    def _physical_solution(self, solution, b, now, free, lower, upper, tw, oat):
        if solution is None:
            return self._cost(free, lower, upper), free
        setpoint, pressure, recirc, dampers, valves, _ = solution
        flow = 2.0 * np.sqrt(pressure / 2000.0) * dampers
        if flow.sum() > 20.0:
            flow = flow * (20.0 / flow.sum())
        ret = float(np.dot(flow, now) / max(flow.sum(), 1e-8))
        mixed = recirc * ret + (1.0 - recirc) * oat
        ts = min(setpoint, mixed)
        g = 1206.0 * flow
        coil = np.minimum(
            125.4 * np.sqrt(20.0) * max(tw - ts, 0.0) * valves, g * max(min(tw, 308.15) - ts, 0.0)
        )
        pred = (free + b * (coil + g * ts)) / (1.0 + b * g)
        fan = flow.sum() * pressure * (2.0 - recirc) / 0.9
        # Chi phí làm mát trong bước chọn lệnh dùng COP xấp xỉ bằng 3.

        cooling = max(mixed - ts, 0.0) * g.sum() / 3.0
        return self._cost(pred, lower, upper, fan + cooling, coil.sum()), pred

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        args = (inds, now, free, lower, upper, tw, oat)
        original = self._grid(*args, zonal=False)
        if not np.any(free < lower) or np.all(lower == lower[0]):
            return original
        candidate = self._grid(*args, zonal=True)
        if candidate is None:
            return original
        b = self.theta[inds, 1] / 1000.0
        old_cost, _ = self._physical_solution(original, b, now, free, lower, upper, tw, oat)
        new_cost, prediction = self._physical_solution(
            candidate, b, now, free, lower, upper, tw, oat
        )
        if new_cost < old_cost - 1.0e-10:
            return (*candidate[:5], prediction)
        return original

class EconomicThermalPolicy(FastThermalLoadPolicy):
    def __init__(
        self,
        building_meta_data,
        action_spec,
        config=None,
        *,
        setback_k=0.0,
        pump_reset=True,
        full_precondition=False,
        comfort_margin=0.25,
        water_temperature=310.0,
    ):
        self.setback_k = float(setback_k)
        self.pump_reset = bool(pump_reset)
        self.full_precondition = bool(full_precondition)
        self.comfort_margin = float(comfort_margin)
        self.water_temperature = float(water_temperature)
        super().__init__(building_meta_data, action_spec, config)
        self.valve_indices = np.array([z["reheat_idx"] for z in self.zones])

    def _effective_schedule_band(self, obs):
        lo, hi, comfort, soon = super()._effective_schedule_band(obs)
        if self.full_precondition and soon and not comfort:
            lo, hi = map(float, self.comfort_temp_window)
        return lo, hi, comfort, soon

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        comfort = bool(obs[self.comfort_now_idx] > 0.5)
        soon = bool(obs[self.comfort_soon_idx] > 0.5)
        # Ngoài giờ, mở rộng dải nhiệt từ setpoint riêng của phòng.
        if not comfort and not soon:
            zlo -= self.setback_k
            zhi += self.setback_k
        # Bù lại biên 0,25 K đã được cộng ở lớp cha.
        if comfort or soon:
            zlo += self.comfort_margin - 0.25
            zhi -= self.comfort_margin - 0.25
        return zlo, zhi

    def get_action(self, obs):
        action = super().get_action(obs)
        action["continuous_action"][self.water_temp_idx] = (self.water_temperature - 330.0) / 20.0
        if self.pump_reset and action["discrete_action"][self.water_discrete_idx]:
            a = action["continuous_action"]
            valve = np.clip((a[self.valve_indices].astype(float) + 1) / 2, 0.0, 1.0)
            peak = float(valve.max(initial=0.0))
            if peak > 1e-6:
                # Theo Q = Kv * sqrt(dP), có thể mở van thêm và giảm áp suất bơm.

                pressure = max(0.001, 20.0 * peak**2)
                scale = np.sqrt(pressure / 20.0)
                a[self.valve_indices] = 2.0 * valve / scale - 1.0
                a[self.water_pressure_idx] = pressure / 10.0 - 1.0
                # Mô hình nhiệt phải cập nhật bằng lệnh thực tế đã gửi.
        self.history[-1] = (
            {k: v.copy() for k, v in action.items()},
            np.asarray(obs, dtype=float).copy(),
        )
        return action


class NightBandThermalPolicy(EconomicThermalPolicy):
    def __init__(
        self,
        building_meta_data,
        action_spec,
        config=None,
        *,
        cooling_setback_k=2.0,
        demand_water=False,
        **options,
    ):
        self.cooling_setback_k = float(cooling_setback_k)
        self.demand_water = bool(demand_water)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.cold_water_demand = False
        self.warm_outside_steps = 0
        self.water_steps = 0
        self.water_limits = deque(maxlen=6)
        self.tank_conductance = 4 * np.pi / (np.log(0.56 / 0.50) / 0.067 + 1 / 5.6 / 0.56)

    def _water_target(self, obs, action, target):
        """Cân bằng tổn thất qua vỏ bình với điện bơm khi mở các van sưởi."""
        self.water_steps += 1
        if self.tw_idx is None or self.water_pressure_idx is None:
            return target
        a = action["continuous_action"]
        pressure = 0.0
        if action["discrete_action"][self.water_discrete_idx]:
            pressure = max(0.0, 10.0 * (float(a[self.water_pressure_idx]) + 1.0))
        valves = (a[self.valve_indices].astype(float) + 1.0) * 0.5
        pump_w = 3.0 * pressure**1.5 * valves.sum() / 0.98
        # Với cùng công suất sưởi, lưu lượng nước tỉ lệ nghịch với chênh nhiệt.
        gap = max(0.0, float(obs[self.tw_idx]) - 290.0)
        economic = (6.0 * pump_w * gap**3 / self.tank_conductance) ** 0.25
        reserve = gap * np.sqrt(pressure / 10.0)
        # Cuối kỳ 30 ngày, vẫn giữ dự phòng nếu tải sưởi đang cao.
        # Nếu môi trường yêu cầu thêm một lệnh tại biên, dùng phần nhiệt còn lại.
        if self.water_steps == 30 * 288:
            return min(target, max(310.0, 290.0 + reserve))
        if self.water_steps == 30 * 288 + 1:
            return 310.0
        self.water_limits.append(290.0 + max(economic, reserve))

        # Dành đủ nước nóng để phục hồi nhiệt độ phòng sau một đêm lạnh.
        coldest = min(self.outside_history)
        near_open = self.opening_phase is None
        if not near_open:
            phase = round(self.opening_phase * 12)
            offset = (self.last_tick - phase + 144) % 288 - 144
            near_open = -36 <= offset < 24
        if coldest < 269.0 or (coldest < 282.0 and near_open):
            return target
        return min(target, max(310.0, max(self.water_limits)))

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        if not bool(obs[self.comfort_now_idx] > 0.5) and not bool(obs[self.comfort_soon_idx] > 0.5):
            zhi += self.cooling_setback_k - self.setback_k
        return zlo, zhi

    def get_action(self, obs):
        action = super().get_action(obs)
        if self.demand_water:
            outside = min(float(obs[c["oat_idx"]]) for c in self.ahu_controllers)
            if outside < float(self.comfort_temp_window[0]) - 2:
                self.cold_water_demand = True
                self.warm_outside_steps = 0
            elif outside > float(self.comfort_temp_window[1]) + 3:
                self.warm_outside_steps += 1
                if self.warm_outside_steps >= 288:
                    self.cold_water_demand = False
            else:
                self.warm_outside_steps = 0
            target = self.water_temperature if self.cold_water_demand else 310.0
            target = self._water_target(obs, action, target)
            action["continuous_action"][self.water_temp_idx] = (target - 330.0) / 20.0
            self.history[-1] = (
                {k: v.copy() for k, v in action.items()},
                np.asarray(obs, dtype=float).copy(),
            )
        return action

class RampedThermalPolicy(NightBandThermalPolicy):
    def __init__(
        self, building_meta_data, action_spec, config=None, *, recovery_hours=3.0, **options
    ):
        self.recovery_hours = float(recovery_hours)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.opening_phase = None
        self.previous_soon = False
        self.preparing = False
        self.remaining_hours = 0.0
        self.zone_recovery = {}

    def _effective_schedule_band(self, obs):
        result = super()._effective_schedule_band(obs)
        _, _, comfort, soon = result
        hour = (
            float(np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx]) % (2 * np.pi))
            * 24
            / (2 * np.pi)
        )
        if soon and not comfort and not self.previous_soon:
            self.opening_phase = (hour + 1.0) % 24
        self.previous_soon = soon
        self.preparing = False
        if not comfort and self.opening_phase is not None:
            remaining = (self.opening_phase - hour) % 24
            offset = (self.opening_phase - self.morning_start_hour + 12) % 24 - 12
            angle = np.arctan2(obs[self.dow_sin_idx], obs[self.dow_cos_idx]) % (2 * np.pi)
            day = (int(np.rint(angle * 7 / (2 * np.pi))) + int(np.floor((hour - offset) / 24))) % 7
            self.preparing = bool(soon or (day < 5 and 0 < remaining <= self.recovery_hours + 1e-5))
            self.remaining_hours = remaining
        if not self.preparing:
            self.zone_recovery.clear()
            return result
        # Trong giai đoạn chuẩn bị, mỗi phòng có một quỹ đạo nhiệt độ riêng.

        return float(self.eco_temp_window[0]), float(self.eco_temp_window[1]), False, False

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        if not self.preparing:
            return zlo, zhi
        final = float(self.comfort_temp_window[1]) - self.comfort_margin
        if zone["vav_id"] not in self.zone_recovery:
            current = float(obs[zone["temp_idx"]]) * self._zone_std + self._zone_mean
            self.zone_recovery[zone["vav_id"]] = (
                max(current, final),
                max(self.remaining_hours, 1 / 12),
            )
        initial, duration = self.zone_recovery[zone["vav_id"]]
        target = final + (initial - final) * (
            float(np.clip(self.remaining_hours / duration, 0.0, 1.0)) ** 0.5
        )
        zhi = target + 0.1  # Phần phân phối tải phía dưới sẽ trừ biên ngoài giờ 0,1 K.
        if bool(obs[self.comfort_soon_idx] > 0.5):
            zlo = max(zlo, float(self.comfort_temp_window[0]) + self.comfort_margin - 0.1)
        return zlo, zhi


class StoredCoolingPolicy(RampedThermalPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *, storage_k=2.5, **options):
        self.storage_k = float(storage_k)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.outside_history = deque(maxlen=288)
        self.storage_targets = {}

    def get_action(self, obs):
        outside = float(obs[self.ahu_controllers[0]["oat_idx"]])
        self.outside_history.append(outside)
        return super().get_action(obs)

    def _effective_schedule_band(self, obs):
        result = super()._effective_schedule_band(obs)
        if not self.preparing:
            self.storage_targets.clear()
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        if not self.preparing:
            return zlo, zhi
        if zone["vav_id"] not in self.storage_targets and len(self.outside_history) == 288:
            swing = max(self.outside_history) - min(self.outside_history)
            outside = float(obs[self.ahu_controllers[0]["oat_idx"]])
            depth = self.storage_k * float(np.clip((swing - 4.0) / 6.0, 0.0, 1.0))
            if outside > float(self.comfort_temp_window[1]) and depth > 0.05:
                self.storage_targets[zone["vav_id"]] = max(
                    float(self.comfort_temp_window[0]) + self.comfort_margin + 0.2,
                    float(self.comfort_temp_window[1]) - depth,
                )
        if zone["vav_id"] in self.storage_targets:
            initial, duration = self.zone_recovery[zone["vav_id"]]
            final = self.storage_targets[zone["vav_id"]]
            target = final + (max(initial, final) - final) * (
                float(np.clip(self.remaining_hours / duration, 0.0, 1.0)) ** 0.5
            )
            zhi = target + 0.1
        return zlo, zhi


class VacancyAwareThermalPolicy(StoredCoolingPolicy):
    def __init__(
        self, building_meta_data, action_spec, config=None, *, vacancy_grace_steps=12, **options
    ):
        self.vacancy_grace_steps = int(vacancy_grace_steps)
        if self.vacancy_grace_steps < 1:
            raise ValueError("Vacancy grace must be positive")
        super().__init__(building_meta_data, action_spec, config, **options)
        self.occupancy_index = self._name_to_idx.get("num_occupants")
        normalization = building_meta_data["observation_normalization_metadata"].get(
            "num_occupants", {}
        )
        self.occupancy_mean = float(normalization.get("sample_mean", 0.0))
        self.occupancy_std = float(normalization.get("sample_std", 1.0))

    def reset(self):
        super().reset()
        self.empty_comfort_steps = 0
        self.observed_vacant = False

    def get_action(self, obs):
        occupied_schedule = bool(obs[self.comfort_now_idx] > 0.5)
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
        # Chuyển sang dải nhiệt khi vắng, có tính đến offset setpoint từng phòng.

        offsets = []
        for key, reference in [
            ("lo_idx", self.comfort_temp_window[0]),
            ("hi_idx", self.comfort_temp_window[1]),
        ]:
            index = zone[key]
            value = float(obs[index]) if index is not None else float(reference)
            offsets.append(value - float(reference))
        return (
            float(self.eco_temp_window[0]) + offsets[0] - self.setback_k,
            float(self.eco_temp_window[1]) + offsets[1] + self.cooling_setback_k,
        )


class AlignedBandPolicy(VacancyAwareThermalPolicy):
    def __init__(
        self, building_meta_data, action_spec, config=None, *, align_bands=True, **options
    ):
        self.align_bands = bool(align_bands)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.previous_comfort_flag = None
        self.band_transition = None
        self.observed_windows = {False: {}, True: {}}
        self.band_corrections = 0

    def get_action(self, obs):
        current = bool(obs[self.comfort_now_idx] > 0.5)
        self.band_transition = (
            current
            if (self.previous_comfort_flag is not None and current != self.previous_comfort_flag)
            else None
        )
        if current == self.previous_comfort_flag:
            for zone in self.zones:
                if zone["lo_idx"] is None or zone["hi_idx"] is None:
                    continue
                window = np.array([obs[zone["lo_idx"]], obs[zone["hi_idx"]]], dtype=float)
                if np.isfinite(window).all() and window[1] > window[0]:
                    self.observed_windows[current][zone["vav_id"]] = window
        action = super().get_action(obs)
        self.previous_comfort_flag = current
        return action

    def _zone_sensor_band(self, obs, zone, lo, hi):
        current = self.band_transition
        if (
            not self.align_bands
            or current is None
            or zone["lo_idx"] is None
            or zone["hi_idx"] is None
        ):
            return super()._zone_sensor_band(obs, zone, lo, hi)
        previous_window = self.observed_windows[not current].get(zone["vav_id"])
        raw = np.array([obs[zone["lo_idx"]], obs[zone["hi_idx"]]], dtype=float)
        if previous_window is None or not np.allclose(raw, previous_window, atol=1e-5, rtol=0.0):
            return super()._zone_sensor_band(obs, zone, lo, hi)
        target = self.observed_windows[current].get(zone["vav_id"])
        if target is None:
            previous_global = self.eco_temp_window if current else self.comfort_temp_window
            target_global = self.comfort_temp_window if current else self.eco_temp_window
            target = (
                np.asarray(target_global, dtype=float)
                + previous_window
                - np.asarray(previous_global)
            )
        if target[1] <= target[0]:
            return super()._zone_sensor_band(obs, zone, lo, hi)
        local = np.asarray(obs, dtype=float).copy()
        local[zone["lo_idx"]], local[zone["hi_idx"]] = target
        self.band_corrections += 1
        return super()._zone_sensor_band(local, zone, lo, hi)

class CalibratedMarginPolicy(AlignedBandPolicy):
    def __init__(
        self,
        building_meta_data,
        action_spec,
        config=None,
        *,
        calibrate_margins=True,
        margin_history=144,
        margin_min_samples=72,
        margin_recent_samples=12,
        margin_settle_steps=36,
        minimum_margin_k=0.01,
        margin_padding_k=0.01,
        **options,
    ):
        self.calibrate_margins = bool(calibrate_margins)
        self.margin_history = int(margin_history)
        self.margin_min_samples = int(margin_min_samples)
        self.margin_recent_samples = int(margin_recent_samples)
        self.margin_settle_steps = int(margin_settle_steps)
        self.minimum_margin_k = float(minimum_margin_k)
        self.margin_padding_k = float(margin_padding_k)
        if not 1 <= self.margin_min_samples <= self.margin_history:
            raise ValueError("Invalid margin history/minimum samples")
        if min(self.margin_recent_samples, self.margin_settle_steps) < 1:
            raise ValueError("Need positive context sample counts")
        super().__init__(building_meta_data, action_spec, config, **options)
        if self.calibrate_margins and not 0.0 <= self.minimum_margin_k <= self.comfort_margin:
            raise ValueError("Minimum margin must be within the baseline margin")
        self.margin_zone_index = {z["vav_id"]: i for i, z in enumerate(self.zones)}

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
            if (
                len(self.margin_predictions) == 2
                and self.margin_predictions[0][1]
                and self.margin_context
                and not self.observed_vacant
            ):
                self.margin_errors.append(temperature - self.margin_predictions[0][0])
                self.margin_session_samples += 1
            self.heating_margins = np.full(len(temperature), self.comfort_margin)
            self.cooling_margins = np.full(len(temperature), self.comfort_margin)
            if (
                len(self.margin_errors) >= self.margin_min_samples
                and self.margin_session_samples >= self.margin_recent_samples
            ):
                errors = np.asarray(self.margin_errors)
                self.heating_margins = np.clip(
                    np.quantile(-errors, 0.95, axis=0) + self.margin_padding_k,
                    self.minimum_margin_k,
                    self.comfort_margin,
                )
                self.cooling_margins = np.clip(
                    np.quantile(errors, 0.95, axis=0) + self.margin_padding_k,
                    self.minimum_margin_k,
                    self.comfort_margin,
                )
        return super()._update(temperature)

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        if (
            self.calibrate_margins
            and self.margin_context
            and not self.observed_vacant
            and not self.preparing
            and self.heating_margins is not None
            and self.margin_session_samples >= self.margin_recent_samples
        ):
            index = self.margin_zone_index[zone["vav_id"]]
            zlo += self.heating_margins[index] - self.comfort_margin
            zhi -= self.cooling_margins[index] - self.comfort_margin
            if min(self.heating_margins[index], self.cooling_margins[index]) < self.comfort_margin:
                self.calibrated_zone_calls += 1
        return zlo, zhi

    def get_action(self, obs):
        if not self.calibrate_margins:
            return super().get_action(obs)
        comfortable = bool(obs[self.comfort_now_idx] > 0.5)
        if comfortable and self.previous_margin_comfort:
            self.margin_steady_steps += 1
        else:
            self.margin_steady_steps = int(comfortable)
            self.margin_session_samples = 0
        count = (
            float(obs[self.occupancy_index]) * self.occupancy_std + self.occupancy_mean
            if self.occupancy_index is not None
            else 1.0
        )
        self.margin_context = bool(
            comfortable and self.margin_steady_steps >= self.margin_settle_steps and count > 1e-8
        )
        if not self.margin_context:
            self.margin_session_samples = 0
        action = super().get_action(obs)
        now, free = self.diagnostic["now"], self.diagnostic["free"]
        g, supply, coil = self._physical(action, np.asarray(obs, dtype=float), now)
        b = self.theta[:, 1] / 1000.0
        prediction = (free + b * (coil + g * supply)) / (1.0 + b * g)
        valid = self.margin_context and not self.observed_vacant and not self.preparing
        self.margin_predictions.append((prediction.copy(), valid))
        self.previous_margin_comfort = comfortable
        return action


class HeatingTimingPolicy(AlignedBandPolicy):
    def __init__(
        self, building_meta_data, action_spec, config=None, *, heating_timing="baseline", **options
    ):
        if heating_timing not in ("baseline", "late_half_hour", "ramp_one_hour"):
            raise ValueError("Unknown fixed heating timing")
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
        if (
            not self.preparing
            or self.remaining_hours > 1.0 + 1e-5
            or bool(obs[self.comfort_now_idx] > 0.5)
        ):
            self.heating_timing_origins.clear()
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        zlo, zhi = super()._zone_sensor_band(obs, zone, lo, hi)
        if (
            self.heating_timing == "baseline"
            or not self.preparing
            or self.opening_phase is None
            or self.observed_vacant
            or bool(obs[self.comfort_now_idx] > 0.5)
            or not bool(obs[self.comfort_soon_idx] > 0.5)
        ):
            return zlo, zhi
        key = zone["vav_id"]
        final_window = self.observed_windows[True].get(key)
        eco_window = self.observed_windows[False].get(key)
        if final_window is None:
            # Nếu chưa có dải giờ làm việc, ước lượng offset từ dải ngoài giờ.
            offset = (
                0.0 if eco_window is None else float(eco_window[0]) - float(self.eco_temp_window[0])
            )
            final_lower = float(self.comfort_temp_window[0]) + offset
        else:
            final_lower = float(final_window[0])
        eco_lower = (
            float(eco_window[0])
            if eco_window is not None
            else float(self.eco_temp_window[0]) + final_lower - float(self.comfort_temp_window[0])
        )
        floor = eco_lower - self.setback_k
        # Điểm cuối của quỹ đạo là nhiệt độ đích trước khi phân phối tải.

        final = zlo + 0.1
        if self.heating_timing == "late_half_hour":
            if self.remaining_hours <= 0.5 + 1e-5:
                return zlo, zhi
            new_lower = floor
        else:
            if key not in self.heating_timing_origins:
                current = float(obs[zone["temp_idx"]]) * self._zone_std + self._zone_mean
                self.heating_timing_origins[key] = (
                    min(current, final),
                    max(self.remaining_hours, 1.0 / 12.0),
                )
            initial, duration = self.heating_timing_origins[key]
            target = final + (initial - final) * float(
                np.clip(self.remaining_hours / duration, 0.0, 1.0)
            )
            new_lower = max(floor, target - 0.1)
        if new_lower < zlo - 1e-8:
            self.heating_timing_zone_calls += 1
            self.heating_timing_days.add((self.heating_timing_calls - 1) // 288)
        return min(zlo, new_lower), zhi


class JointEnergyPolicy(CalibratedMarginPolicy, HeatingTimingPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, **options):
        options.setdefault("calibrate_margins", True)
        options.setdefault("heating_timing", "ramp_one_hour")
        options.setdefault("vacancy_grace_steps", 3)
        super().__init__(building_meta_data, action_spec, config, **options)


class TimedVacantFloorPolicy(JointEnergyPolicy):
    def __init__(
        self, building_meta_data, action_spec, config=None, *, timed_floor=True, **options
    ):
        self.timed_floor = bool(timed_floor)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.floor_reduction = 0.0
        self.floor_zone_calls = 0
        self.floor_call = 0
        self.floor_active_days = set()

    def get_action(self, obs):
        self.floor_call += 1
        return super().get_action(obs)

    def _effective_schedule_band(self, obs):
        result = super()._effective_schedule_band(obs)
        self.floor_reduction = 0.0
        if (
            not self.timed_floor
            or self.opening_phase is None
            or self.preparing
            or obs[self.comfort_now_idx] > 0.5
            or obs[self.comfort_soon_idx] > 0.5
            or self.occupancy_index is None
        ):
            return result
        count = float(obs[self.occupancy_index]) * self.occupancy_std + self.occupancy_mean
        if abs(count) > 1.0e-8:
            return result
        hour = (
            float(np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx]) % (2 * np.pi))
            * 24
            / (2 * np.pi)
        )
        offset = (self.opening_phase - self.morning_start_hour + 12) % 24 - 12
        weekday_angle = np.arctan2(obs[self.dow_sin_idx], obs[self.dow_cos_idx]) % (2 * np.pi)
        day = (
            int(np.rint(weekday_angle * 7 / (2 * np.pi))) + int(np.floor((hour - offset) / 24))
        ) % 7
        local_hour = (hour - offset) % 24
        days_forward = int(local_hour >= self.morning_start_hour)
        while (day + days_forward) % 7 >= 5:
            days_forward += 1
        hours_to_open = 24 * days_forward + self.morning_start_hour - local_hour
        self.floor_reduction = 15.0 * float(np.clip((hours_to_open - 3.0) / 3.0, 0.0, 1.0))
        return result

    def _zone_sensor_band(self, obs, zone, lo, hi):
        lower, upper = super()._zone_sensor_band(obs, zone, lo, hi)
        if self.floor_reduction > 0:
            self.floor_zone_calls += 1
            self.floor_active_days.add((self.floor_call - 1) // 288)
        return lower - self.floor_reduction, upper

def recovery_features(policy, obs, commands, switches, window, age):
    """Đặc trưng hồi nhiệt từ 24 giờ quan sát và lệnh điều khiển."""
    temp = obs[:, policy.t_indices].astype(float) * policy._zone_std + policy._zone_mean
    oat = obs[:, policy.ahu_controllers[0]["oat_idx"]].astype(float)
    debt = np.maximum(window - temp, 0.0)
    heat = (
        (commands[:, policy.valve_indices].astype(float) + 1)
        / 2
        * np.sqrt(np.maximum(0.0, (commands[:, policy.water_pressure_idx].astype(float) + 1) / 2))[
            :, None
        ]
        * switches[:, policy.water_discrete_idx, None]
    )
    flow = np.zeros_like(heat)
    relative = np.zeros(len(window))
    coldest = np.zeros(len(window))
    for ctrl, idx in zip(policy.ahu_controllers, policy.groups):
        pos = (commands[:, [z["damper_idx"] for z in ctrl["zones"]]].astype(float) + 1) / 2
        pressure = np.maximum(0.1, (commands[:, ctrl["pressure_idx"]].astype(float) + 1) / 2)
        flow[:, idx] = (
            np.maximum(0.1, pos)
            * np.sqrt(pressure[:, None])
            * switches[:, ctrl["run_discrete_idx"], None]
        )
        relative[idx] = debt[-1, idx] - np.median(debt[-1, idx])
        coldest[idx] = debt[-1, idx].max() - debt[-1, idx]
    holding = (abs(temp[1:] - temp[:-1]) < 0.10) & (heat > 0)
    cols = [
        window - temp[-1],
        temp[-1] - temp[-13],
        window - oat[-1],
        np.full(len(window), age / 12.0),
    ]
    for length in (12, 72, 288):
        cols.extend((debt[-length:].mean(0), heat[-length:].mean(0)))
    cols.extend(
        (
            np.mean(holding[-72:] * heat[-72:], axis=0),
            flow[-72:].mean(0),
            relative,
            coldest,
            np.full(len(window), oat[-72:].mean()),
            np.full(len(window), oat.min()),
        )
    )
    return np.column_stack(cols)


def recovery_prediction(model, features):
    # So sánh ngưỡng cây bằng float32, cùng kiểu dữ liệu khi huấn luyện.
    x = features.astype(np.float32)
    result = np.full(len(x), model["init"], dtype=float)
    for tree in model["trees"]:
        node = np.zeros(len(x), int)
        for _ in range(2):
            active = tree["left"][node] >= 0
            nodes = node[active]
            if len(nodes):
                left = x[np.flatnonzero(active), tree["feature"][nodes]] <= tree["threshold"][nodes]
                node[active] = np.where(left, tree["left"][nodes], tree["right"][nodes])
        result += 0.05 * tree["value"][node]
    return np.maximum(result, 0.0)


class SelectiveRecoveryPolicy(TimedVacantFloorPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, *, recovery_model, **options):
        self.recovery_model = {
            "init": float(recovery_model["init"]),
            "trees": [
                {k: np.asarray(v) for k, v in tree.items()} for tree in recovery_model["trees"]
            ],
        }
        self.enable_recovery = True
        super().__init__(building_meta_data, action_spec, config, **options)
        self.recovery_lower_idx = [z["lo_idx"] for z in self.zones]

    def reset(self):
        super().reset()
        self.saved_obs = deque(maxlen=289)
        self.saved_actions = deque(maxlen=288)
        self.saved_discrete = deque(maxlen=288)
        self.recovery_phase = None
        self.last_closing = None
        self.recovery_window = None
        self.prior_mode = None
        self.risk_origins = {}
        self.risk_step = 0
        self.risk_changes = 0
        self.risk_issues = []
        self.current_issue = None

    def _zone_sensor_band(self, obs, zone, lo, hi):
        lower, upper = super()._zone_sensor_band(obs, zone, lo, hi)
        values = self.risk_origins.get(zone["vav_id"])
        if values is not None and self.preparing and not self.observed_vacant:
            initial, final = values
            # Quỹ đạo kết thúc tại giờ hoạt động, có bù biên ngoài giờ 0,1 K.
            target = final + (initial - final) * np.clip(self.remaining_hours / 2.0, 0.0, 1.0) - 0.1
            if target > lower:
                lower = target
                self.risk_changes += 1
        return lower, upper


def room_labels(mask):
    """Đánh số vùng liên thông theo lân cận bốn hướng."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    parents = [0]

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for row, interior in enumerate(mask):
        ends = np.flatnonzero(np.diff(np.r_[False, interior, False])).reshape(-1, 2)
        for a, b in ends:
            touching = np.unique(labels[row - 1, a:b]) if row else ()
            neighbors = [root(v) for v in touching if v]
            if neighbors:
                number = min(neighbors)
                for v in neighbors:
                    parents[v] = number
            else:
                number = len(parents)
                parents.append(number)
            labels[row, a:b] = number
    roots = np.array([root(i) for i in range(len(parents))])
    _, renumber = np.unique(roots, return_inverse=True)
    return renumber[labels]


def room_layout(meta, names):
    if meta.get("floor_plan") is None or meta.get("zone_map") is None:
        return None
    plan, zones = np.asarray(meta["floor_plan"]), np.asarray(meta["zone_map"])
    if (
        plan.ndim != 2
        or zones.shape != plan.shape
        or not all(n.startswith("VAV_") and n[4:].isdigit() for n in names)
    ):
        return None
    if not np.isin(plan, [0, 1, 2]).all() or not np.isin(zones, [0, 1, 2]).all():
        return None
    labels = room_labels(np.pad(zones, 1, constant_values=2) == 0)
    ids = np.array([int(n[4:]) for n in names])
    count = labels.max()
    if not np.array_equal(np.sort(ids), np.arange(1, count + 1)) or not count:
        return None
    area = np.bincount(labels.ravel())[1:]
    near = np.pad(plan, 1, constant_values=2) == 2
    for _ in range(2):
        expanded = near.copy()
        expanded[1:] |= near[:-1]
        expanded[:-1] |= near[1:]
        expanded[:, 1:] |= near[:, :-1]
        expanded[:, :-1] |= near[:, 1:]
        near = expanded
    exposed = np.bincount(labels[near], minlength=count + 1)[1:] / area
    perimeter = np.zeros(count + 1)
    for start, end in [(labels[:-1], labels[1:]), (labels[:, :-1], labels[:, 1:])]:
        edge = start != end
        perimeter += np.bincount(start[edge], minlength=count + 1) + np.bincount(
            end[edge], minlength=count + 1
        )
    y, x = np.nonzero(labels)
    idx = labels[y, x]
    lengths = []
    for pos in (y, x):
        lo = np.full(count + 1, len(labels.ravel()))
        hi = np.zeros(count + 1, int)
        np.minimum.at(lo, idx, pos)
        np.maximum.at(hi, idx, pos)
        lengths.append((hi - lo + 1)[1:])
    aspect = np.maximum(*lengths) / np.minimum(*lengths)
    shape = np.column_stack((np.log(area), perimeter[1:] / area, exposed, np.log(aspect)))
    return shape[ids - 1], area[ids - 1] / np.median(area)


def layout_inputs(telemetry, layout):
    shape, rel_area = layout
    return np.column_stack(
        (telemetry, shape, telemetry[:, 6] * shape[:, 2], telemetry[:, 7] / rel_area)
    )


class LayoutRecoveryPolicy(SelectiveRecoveryPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, **options):
        super().__init__(building_meta_data, action_spec, config, **options)
        self.layout = room_layout(building_meta_data, [z["vav_id"] for z in self.zones])
        if self.layout is None:
            self.timed_floor = False

    def reset(self):
        super().reset()
        self.last_presence = None

    def get_action(self, obs):
        self.saved_obs.append(np.asarray(obs).copy())
        t = self.risk_step
        mode = obs[self.comfort_now_idx] > 0.5
        tick = (
            int(
                np.rint(
                    np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx]) * 288 / (2 * np.pi)
                )
            )
            % 288
        )
        if (
            self.occupancy_index is not None
            and obs[self.occupancy_index] * self.occupancy_std + self.occupancy_mean > 1e-8
        ):
            self.last_presence = t
        if mode and self.prior_mode is False:
            self.recovery_phase = tick
        if mode and self.prior_mode is True and all(i is not None for i in self.recovery_lower_idx):
            self.recovery_window = np.asarray(obs)[self.recovery_lower_idx].astype(float)
        if not mode and self.prior_mode is True:
            self.last_closing = t
        if (
            mode
            or not self.enable_recovery
            or (self.current_issue is not None and t - self.current_issue >= 24)
        ):
            self.risk_origins.clear()
            self.current_issue = None
        if (
            self.layout is not None
            and self.enable_recovery
            and not mode
            and len(self.saved_actions) == 288
            and self.last_closing is not None
            and self.last_presence is not None
            and t - self.last_presence >= 432
            and self.recovery_phase is not None
            and (self.recovery_phase - tick) % 288 == 24
            and self.recovery_window is not None
            and obs[self.ahu_controllers[0]["oat_idx"]] < np.median(self.recovery_window) - 4
        ):
            offset = (self.recovery_phase / 12 - self.morning_start_hour + 12) % 24 - 12
            dow = (
                int(
                    np.rint(
                        (np.arctan2(obs[self.dow_sin_idx], obs[self.dow_cos_idx]) % (2 * np.pi))
                        * 7
                        / (2 * np.pi)
                    )
                )
                % 7
            )
            if (dow + int(np.floor((tick / 12 - offset + 2) / 24))) % 7 < 5:
                raw = recovery_features(
                    self,
                    np.stack(self.saved_obs),
                    np.stack(self.saved_actions),
                    np.stack(self.saved_discrete),
                    self.recovery_window,
                    t - self.last_closing,
                )
                pred = recovery_prediction(self.recovery_model, layout_inputs(raw, self.layout))
                selected = pred >= 0.5
                for group in self.groups:
                    if np.median(pred[group]) < 0.5:
                        selected[group] = False
                self.current_issue = t
                self.risk_issues.append((t, int(selected.sum()), float(pred.max())))
                for j in np.flatnonzero(selected):
                    initial = float(obs[self.t_indices[j]]) * self._zone_std + self._zone_mean
                    final = float(self.recovery_window[j]) + self.comfort_margin
                    if initial < final:
                        self.risk_origins[self.zones[j]["vav_id"]] = (initial, final)
        self.prior_mode = bool(mode)
        cmd = super().get_action(obs)
        self.saved_actions.append(cmd["continuous_action"].copy())
        self.saved_discrete.append(cmd["discrete_action"].copy())
        self.risk_step += 1
        return cmd

class StartupCoolingGuardPolicy(LayoutRecoveryPolicy):
    """Giữ dải làm mát đầu buổi khi cảm biến chưa ghi nhận người."""

    def __init__(
        self, building_meta_data, action_spec, config=None, *, startup_cooling_guard=True, **options
    ):
        self.startup_cooling_guard = bool(startup_cooling_guard)
        super().__init__(building_meta_data, action_spec, config, **options)

    def reset(self):
        super().reset()
        self.startup_previous_comfort = False
        self.startup_session_steps = 0
        self.startup_guard_zone_calls = 0

    def get_action(self, obs):
        comfortable = bool(obs[self.comfort_now_idx] > 0.5)
        if comfortable:
            self.startup_session_steps = (
                self.startup_session_steps + 1 if self.startup_previous_comfort else 1
            )
        else:
            self.startup_session_steps = 0
        self.startup_previous_comfort = comfortable
        return super().get_action(obs)

    def _zone_sensor_band(self, obs, zone, lo, hi):
        lower, upper = super()._zone_sensor_band(obs, zone, lo, hi)
        if (
            not self.startup_cooling_guard
            or not self.observed_vacant
            or not 1 <= self.startup_session_steps <= 12
        ):
            return lower, upper

        lower_index, upper_index = zone["lo_idx"], zone["hi_idx"]
        if lower_index is None or upper_index is None:
            return lower, upper
        raw_lower, raw_upper = float(obs[lower_index]), float(obs[upper_index])
        if not np.isfinite(raw_lower) or not np.isfinite(raw_upper) or raw_upper <= raw_lower:
            return lower, upper

        # Bù biên 0,1 K mà bước phân phối tải áp dụng cho chế độ vắng.
        protected_upper = raw_upper + 0.1 - self.comfort_margin
        if protected_upper < upper:
            self.startup_guard_zone_calls += 1
        return lower, min(upper, protected_upper)


class CausalOpeningLoadPolicy(StartupCoolingGuardPolicy):
    def __init__(self, *args, opening_load_compensation=True, **options):
        self.opening_load_compensation = bool(opening_load_compensation)
        super().__init__(*args, **options)

    def reset(self):
        super().reset()
        self.opening_load_samples = {1: deque(maxlen=3), 2: deque(maxlen=3)}
        self.opening_load_pending = deque(maxlen=2)
        self.opening_load_tick = 0
        self.opening_load_zone_calls = 0
        self.opening_load_matured = []
        self.opening_load_raw_free = None
        self.opening_load_recommended = None
        self.opening_load_ready = False

    def _update(self, temperature):
        if len(self.opening_load_pending) == 2:
            packet = self.opening_load_pending[0]
            assert self.opening_load_tick - packet["tick"] == 2
            if packet["phase"] in (1, 2):
                raw_error = temperature - packet["raw_prediction"]
                residual = raw_error * packet["factor"]
                if packet["ready"]:
                    self.opening_load_matured.append(
                        dict(
                            phase=packet["phase"],
                            raw_error=raw_error.copy(),
                            corrected_error=raw_error - packet["recommended"] / packet["factor"],
                        )
                    )
                self.opening_load_samples[packet["phase"]].append(np.clip(residual, -2.0, 2.0))
        now, free = super()._update(temperature)
        self.opening_load_raw_free = free.copy()
        phase = self.startup_session_steps
        self.opening_load_ready = phase in (1, 2) and len(self.opening_load_samples[phase]) >= 2
        self.opening_load_recommended = np.zeros_like(free)
        if self.opening_load_ready:
            self.opening_load_recommended = np.clip(
                np.median(np.asarray(self.opening_load_samples[phase]), axis=0), 0.0, 2.0
            )
        if self.opening_load_compensation and self.opening_load_ready:
            free = free + self.opening_load_recommended
            self.opening_load_zone_calls += int((self.opening_load_recommended > 0).sum())
        return now, free

    def get_action(self, obs):
        command = super().get_action(obs)
        now = self.diagnostic["now"]
        g, supply, coil = self._physical(command, np.asarray(obs, dtype=float), now)
        b = self.theta[:, 1] / 1000.0
        factor = 1 + b * g
        raw_prediction = (self.opening_load_raw_free + b * (coil + g * supply)) / factor
        self.opening_load_pending.append(
            dict(
                tick=self.opening_load_tick,
                phase=self.startup_session_steps,
                raw_prediction=raw_prediction.copy(),
                factor=factor.copy(),
                ready=self.opening_load_ready,
                recommended=self.opening_load_recommended.copy(),
            )
        )
        self.opening_load_tick += 1
        return command


class ObservedPresenceHeatingPolicy(StartupCoolingGuardPolicy):
    def __init__(self, *args, startup_heating_guard=True, **kwargs):
        self.startup_heating_guard = bool(startup_heating_guard)
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self.heating_guard_zone_calls = 0

    def _zone_sensor_band(self, observation, zone, lo, hi):
        lower, upper = super()._zone_sensor_band(observation, zone, lo, hi)
        if (
            not self.startup_heating_guard
            or self.last_presence is None
            or not self.observed_vacant
            or not 1 <= self.startup_session_steps <= 12
        ):
            return lower, upper
        lower_index, upper_index = zone["lo_idx"], zone["hi_idx"]
        if lower_index is None or upper_index is None:
            return lower, upper
        raw_lower, raw_upper = float(observation[lower_index]), float(observation[upper_index])
        if not np.isfinite([raw_lower, raw_upper]).all() or raw_upper <= raw_lower:
            return lower, upper
        protected_lower = raw_lower - 0.1 + self.comfort_margin
        if protected_lower > lower:
            self.heating_guard_zone_calls += 1
        return max(lower, protected_lower), upper


class SubmissionThermalPolicy(ObservedPresenceHeatingPolicy, CausalOpeningLoadPolicy):
    """Ghép phần bù tải với giới hạn sưởi và làm mát đầu giờ."""

class PhaseCalibratedThermalPolicy(SubmissionThermalPolicy):
    def __init__(self, *args, phase_load_compensation=True, **options):
        self.phase_load_compensation = bool(phase_load_compensation)
        super().__init__(*args, **options)

    def reset(self):
        super().reset()
        self.phase_load_history = {}
        self.phase_load_pending = deque(maxlen=2)
        self.phase_load_tick = 0
        self.phase_previous_mode = False
        self.phase_session_gap = 0
        self.phase_current_mode = False
        self.phase_issue_key = None
        self.phase_raw_free = None
        self.phase_correction = None
        self.phase_load_zone_calls = 0
        self.phase_load_matured_calls = 0
        self.phase_raw_squared_error = 0.0
        self.phase_corrected_squared_error = 0.0

    def _presence_gap(self):
        if self.last_presence is None:
            return 0
        return 2 if self.risk_step - self.last_presence >= 432 else 1

    def _update(self, temperature):
        if len(self.phase_load_pending) == 2:
            packet = self.phase_load_pending[0]
            if packet["key"] is not None:
                # Ghép dự báo với phản hồi nhiệt độ sau hai lần gọi điều khiển.
                assert self.phase_load_tick - packet["tick"] == 2
                error = temperature - packet["raw_prediction"]
                sample = np.clip(error * packet["factor"], -2.0, 2.0)
                self.phase_load_history.setdefault(packet["key"], deque(maxlen=3)).append(
                    sample.copy()
                )
                used = np.abs(packet["correction"]) > 1.0e-8
                if np.any(used):
                    corrected = error - packet["correction"] / packet["factor"]
                    self.phase_raw_squared_error += float(np.square(error[used]).sum())
                    self.phase_corrected_squared_error += float(np.square(corrected[used]).sum())
                    self.phase_load_matured_calls += int(used.sum())
        now, free = super()._update(temperature)
        self.phase_raw_free = free.copy()
        return now, free

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        key = None
        if self.preparing:
            steps = int(np.rint(self.remaining_hours * 12.0))
            if 1 <= steps <= 36:
                key = ("preparation", steps, self._presence_gap())
        elif (
            self.phase_current_mode
            and not self.observed_vacant
            and 3 <= self.startup_session_steps <= 36
        ):
            # Hai bước đầu giờ dùng phần bù của lớp điều khiển bên dưới.
            key = ("opening", self.startup_session_steps, self.phase_session_gap)
        if key is not None:
            self.phase_issue_key = key
            history = self.phase_load_history.get(key, ())
            if self.phase_load_compensation and len(history) >= 2:
                samples = np.asarray(history)
                center = np.median(samples, axis=0)
                spread = np.median(np.abs(samples - center), axis=0)
                # Giảm mức bù khi các mẫu phân tán hoặc lịch sử còn ngắn.

                reliability = np.abs(center) / (np.abs(center) + spread + 0.005)
                estimate = center * reliability * (len(history) / (len(history) + 1.0))
                correction = np.clip(estimate[inds], -1.0, 1.0)
                self.phase_correction[inds] = correction
                self.phase_load_zone_calls += int((np.abs(correction) > 1.0e-8).sum())
                free = free + correction
        return super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float)
        mode = bool(obs[self.comfort_now_idx] > 0.5)
        if mode and not self.phase_previous_mode:
            self.phase_session_gap = self._presence_gap()
        self.phase_current_mode = mode
        self.phase_issue_key = None
        self.phase_correction = np.zeros(len(self.zones))
        command = super().get_action(obs)
        now = self.diagnostic["now"]
        g, supply, coil = self._physical(command, obs, now)
        b = self.theta[:, 1] / 1000.0
        factor = 1.0 + b * g
        raw_prediction = (self.phase_raw_free + b * (coil + g * supply)) / factor
        self.phase_load_pending.append(
            dict(
                tick=self.phase_load_tick,
                key=self.phase_issue_key,
                raw_prediction=raw_prediction.copy(),
                factor=factor.copy(),
                correction=self.phase_correction.copy(),
            )
        )
        self.phase_load_tick += 1
        self.phase_previous_mode = mode
        return command


class OpeningReservePolicy(PhaseCalibratedThermalPolicy):
    def __init__(self, *args, opening_reserve=True, **options):
        self.opening_reserve = bool(opening_reserve)
        super().__init__(*args, **options)

    def reset(self):
        super().reset()
        self.reserve_zone_calls = 0

    def _zone_sensor_band(self, obs, zone, lo, hi):
        lower, upper = super()._zone_sensor_band(obs, zone, lo, hi)
        if (
            not self.opening_reserve
            or not self.preparing
            or not 0.0 < self.remaining_hours <= 1.0 / 6.0 + 1.0e-5
            or min(len(self.opening_load_samples[1]), len(self.opening_load_samples[2])) >= 3
        ):
            return lower, upper
        learned = self.observed_windows[True].get(zone["vav_id"])
        comfort_upper = float(self.comfort_temp_window[1]) if learned is None else float(learned[1])
        outside = float(obs[self.ahu_controllers[0]["oat_idx"]])
        if outside < comfort_upper - 2.0:
            return lower, upper
        # Dự trữ lạnh bổ sung 0,25 K ở hai bước chuẩn bị cuối khi chưa đủ mẫu đầu giờ.

        reserve_upper = max(lower + 0.2, comfort_upper - self.comfort_margin - 0.25 + 0.1)
        if reserve_upper < upper:
            self.reserve_zone_calls += 1
        return lower, min(upper, reserve_upper)


class AdaptiveOpeningPolicy(PhaseCalibratedThermalPolicy):
    def __init__(self, *args, adaptive_opening_guard=True, **options):
        self.adaptive_opening_guard = bool(adaptive_opening_guard)
        super().__init__(*args, **options)

    def reset(self):
        super().reset()
        self.arrival_first_phases = deque(maxlen=5)
        self.arrival_seen_in_session = False
        self.arrival_previous_mode = False
        self.arrival_expired_calls = 0
        self.arrival_current_limit = 12

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float)
        mode = bool(obs[self.comfort_now_idx] > 0.5)
        phase = (self.startup_session_steps + 1 if self.arrival_previous_mode else 1) if mode else 0
        if not mode or not self.arrival_previous_mode:
            self.arrival_seen_in_session = False
        count = (
            float(obs[self.occupancy_index]) * self.occupancy_std + self.occupancy_mean
            if self.occupancy_index is not None
            else 1.0
        )
        # Chừa thêm hai bước để tính đến độ trễ của tín hiệu.
        self.arrival_current_limit = (
            min(12, max(3, max(self.arrival_first_phases) + 2))
            if len(self.arrival_first_phases) >= 3
            else 12
        )
        expired = (
            self.adaptive_opening_guard
            and mode
            and abs(count) < 1.0e-8
            and self.arrival_current_limit < phase <= 12
        )
        cooling, heating = self.startup_cooling_guard, self.startup_heating_guard
        if expired:
            self.startup_cooling_guard = False
            self.startup_heating_guard = False
            self.arrival_expired_calls += 1
        try:
            command = super().get_action(obs)
        finally:
            self.startup_cooling_guard, self.startup_heating_guard = cooling, heating
        if mode and count > 1.0e-8 and not self.arrival_seen_in_session:
            self.arrival_first_phases.append(phase)
            self.arrival_seen_in_session = True
        self.arrival_previous_mode = mode
        return command


class AdaptiveReserveThermalPolicy(AdaptiveOpeningPolicy, OpeningReservePolicy):
    """Kết hợp bù tải, dự trữ lạnh và thời điểm bắt đầu có người."""

FROZEN_CONFIG = {
    "preheat_blend": 0.676479234925745,
    "precool_blend": 0.23012289397698413,
    "end_coast_k": 0.013922858175435267,
}
FROZEN_OPTIONS = {
    "setback_k": 15,
    "pump_reset": True,
    "full_precondition": True,
    "water_temperature": 350,
    "comfort_margin": 0.1,
    "cooling_setback_k": 15,
    "demand_water": True,
    "recovery_hours": 3,
    "storage_k": 2.5,
    "vacancy_grace_steps": 3,
    "align_bands": True,
    "calibrate_margins": True,
    "margin_history": 144,
    "margin_min_samples": 72,
    "margin_recent_samples": 12,
    "margin_settle_steps": 36,
    "minimum_margin_k": 0.01,
    "margin_padding_k": 0.01,
    "heating_timing": "ramp_one_hour",
}

RECOVERY_MODEL = {'init': 0.20431170420063047, 'trees': [{'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 4, -2, -2, 16, -2, -2], 'threshold': [9.850433349609375, 3.8190702199935913, -2.0, -2.0, 8.499391078948975, -2.0, -2.0], 'value': [-7.816804636005553e-16, -0.12190277790886746, -0.18373843455382377, 0.13829431026338626, 0.8576833368405506, 0.6629916433427214, 2.5128264380584566]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 0, -2, -2, 16, -2, -2], 'threshold': [8.327377319335938, 3.536956787109375, -2.0, -2.0, 8.499391078948975, -2.0, -2.0], 'value': [1.612277003595767e-16, -0.12875822672900397, -0.177720604716606, 0.08501213243501878, 0.7339355816282142, 0.573096695074989, 2.1478057521670717]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 4, -2, -2, 16, -2, -2], 'threshold': [10.295745849609375, 4.610547304153442, -2.0, -2.0, 8.499391078948975, -2.0, -2.0], 'value': [3.782212906230043e-15, -0.10603267267271034, -0.15966523686256137, 0.1663453377042893, 0.8129796885029261, 0.6217195473504351, 2.5169431426555273]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 4, -2, -2, 16, -2, -2], 'threshold': [10.295745849609375, 4.8775506019592285, -2.0, -2.0, 8.499391078948975, -2.0, -2.0], 'value': [-4.3556405979465737e-16, -0.10073103903907428, -0.14951678424573825, 0.1696250442465428, 0.7723307040777798, 0.5906335699829133, 2.3910959855227496]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 4, -2, -2, 16, -2, -2], 'threshold': [14.79498291015625, 5.714459657669067, -2.0, -2.0, 8.495055675506592, -2.0, -2.0], 'value': [-1.165366914579857e-15, -0.06681830350496834, -0.13422992339084946, 0.26763795976569327, 1.0656861283412127, 0.7750938089120071, 3.258870006881904]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 4, -2, -2, 16, -2, -2], 'threshold': [13.442291259765625, 5.23834228515625, -2.0, -2.0, 8.499391078948975, -2.0, -2.0], 'value': [3.5242313947013544e-15, -0.07070709111928558, -0.13217676719247154, 0.21532396431022216, 0.9092801151776166, 0.6706239990115126, 2.846480622214469]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 0, -2, -2, 16, -2, -2], 'threshold': [14.79498291015625, 5.9589385986328125, -2.0, -2.0, 8.495055675506592, -2.0, -2.0], 'value': [1.4768357332844917e-15, -0.06057692424966987, -0.12080102914658118, 0.24389105473285727, 0.9661422766540849, 0.7028079185158307, 2.953602475427086]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [6, 0, -2, -2, 16, -2, -2], 'threshold': [16.65235137939453, 6.769134521484375, -2.0, -2.0, 8.584607124328613, -2.0, -2.0], 'value': [-5.429864203410252e-15, -0.048215619533807465, -0.10875953336166547, 0.28942790265126633, 1.0992825495407872, 0.8099341074163514, 3.6413673279392915]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 4, -2, -2, 16, -2, -2], 'threshold': [9.850433349609375, 2.694753050804138, -2.0, -2.0, 8.499391078948975, -2.0, -2.0], 'value': [-3.169925845837693e-15, -0.08279080393132818, -0.13473497740357715, 0.07469286742277492, 0.5824993834727703, 0.4484085192067056, 1.7224533534596853]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [6, 0, -2, -2, 16, -2, -2], 'threshold': [16.65235137939453, 6.4300384521484375, -2.0, -2.0, 8.329532146453857, -2.0, -2.0], 'value': [-4.825188046917007e-15, -0.04447448636728626, -0.10083731166640277, 0.2455780112124435, 1.0139873185507302, 0.5603906694109849, 2.4532741759672865]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [6, 4, -2, -2, 16, -2, -2], 'threshold': [16.65235137939453, 4.973286867141724, -2.0, -2.0, 8.584607124328613, -2.0, -2.0], 'value': [1.0641981540236878e-16, -0.0422507620489191, -0.1061557732067473, 0.19156522227781234, 0.9632879526231936, 0.7029485297167968, 3.250512585070978]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 20, -2, -2, 16, -2, -2], 'threshold': [14.79498291015625, 0.10498036816716194, -2.0, -2.0, 8.258934020996094, -2.0, -2.0], 'value': [-1.6364771774926124e-15, -0.048150586386837405, -0.10022683454794373, 0.17795073516911536, 0.7679544270400811, 0.3919039214227153, 1.7023998253801018]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [6, 0, -2, -2, 16, -2, -2], 'threshold': [16.65235137939453, 7.31402587890625, -2.0, -2.0, 8.329532146453857, -2.0, -2.0], 'value': [-2.665855836881382e-15, -0.03843596156800855, -0.08246643489876927, 0.24504265780603157, 0.8763131581645645, 0.4730079549345012, 2.156022520298564]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 20, -2, -2, 16, -2, -2], 'threshold': [10.65203857421875, 0.04703499376773834, -2.0, -2.0, 8.593005657196045, -2.0, -2.0], 'value': [-5.407336240431691e-16, -0.06127573572978866, -0.10938642601619061, 0.07396682679920795, 0.4969307904640889, 0.3764627764541665, 1.7508873710233466]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [6, 20, -2, -2, 16, -2, -2], 'threshold': [16.65235137939453, 0.11600039154291153, -2.0, -2.0, 8.002907752990723, -2.0, -2.0], 'value': [-1.0740282537208888e-15, -0.035380538286952694, -0.08358763316320049, 0.18194241873085573, 0.806651635056513, 0.24921472547944415, 1.645169530326]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 0, -2, -2, 16, -2, -2], 'threshold': [16.349822998046875, 3.5931854248046875, -2.0, -2.0, 8.584607124328613, -2.0, -2.0], 'value': [-1.4594181718973208e-15, -0.03618454016709787, -0.09424172355611107, 0.12055990049076139, 0.7119903096181358, 0.5101543087980575, 2.618081016502033]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [6, 4, -2, -2, 16, -2, -2], 'threshold': [16.65235137939453, 4.2458813190460205, -2.0, -2.0, 8.002907752990723, -2.0, -2.0], 'value': [2.074334666747626e-15, -0.03202030811019545, -0.08514043874940855, 0.13317458838028493, 0.730040726984358, 0.21124627376556887, 1.5104311631335463]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 20, -2, -2, 16, -2, -2], 'threshold': [13.442291259765625, 0.054590240120887756, -2.0, -2.0, 8.499391078948975, -2.0, -2.0], 'value': [-2.706520255660582e-16, -0.04070502201007846, -0.08929440860483774, 0.0883935147610961, 0.5234590550357843, 0.36894384755015114, 1.7776776482762022]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 4, -2, -2, 5, -2, -2], 'threshold': [7.737030029296875, 1.9264348149299622, -2.0, -2.0, 0.06371289491653442, -2.0, -2.0], 'value': [-2.9505536527540526e-15, -0.06111801107198814, -0.09156706794901164, 0.023833896398652105, 0.3199419163075093, 0.2656381202111767, 1.6951146383314066]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [6, 20, -2, -2, 16, -2, -2], 'threshold': [16.65235137939453, 0.11600039154291153, -2.0, -2.0, 8.002907752990723, -2.0, -2.0], 'value': [-1.8514656774680417e-15, -0.028189383221213674, -0.06684139088703486, 0.1460581756116572, 0.6426983072501906, 0.16045080652785687, 1.3681134212430235]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [6, 0, -2, -2, 16, -2, -2], 'threshold': [16.66451644897461, 7.3212738037109375, -2.0, -2.0, 8.584607124328613, -2.0, -2.0], 'value': [-1.8563299358635167e-15, -0.026745817701348706, -0.0575534009974839, 0.17162605569558373, 0.6113956978970116, 0.41579997915715966, 2.3733014546227307]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 20, -2, -2, 16, -2, -2], 'threshold': [10.729705810546875, 0.023280778899788857, -2.0, -2.0, 8.593005657196045, -2.0, -2.0], 'value': [-2.2944335683144463e-15, -0.04244084400095645, -0.08257558083326039, 0.04085826059115781, 0.3498268915896098, 0.253017176494511, 1.396545333407456]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [6, 20, -2, -2, 16, -2, -2], 'threshold': [16.66451644897461, 0.08845088630914688, -2.0, -2.0, 8.002907752990723, -2.0, -2.0], 'value': [-4.8448638744508326e-15, -0.02460518472283209, -0.06343672429257508, 0.10903742390025713, 0.5624619240839462, 0.11898740841888063, 1.2337939109463316]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 2, -2, -2, -2], 'threshold': [0.06371289491653442, 39.19999694824219, -2.0, -2.0, -2.0], 'value': [-1.7416819050548264e-15, -0.008971058972585075, -0.043703511397801896, 0.24313078234290741, 1.4633909904686935]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [5, 4, -2, -2, 16, -2, -2], 'threshold': [0.030293701216578484, 7.121187925338745, -2.0, -2.0, 7.984557151794434, -2.0, -2.0], 'value': [-1.821315089485808e-15, -0.015020581609337344, -0.0488701165431171, 0.16949752964071704, 0.7984984516375456, 0.26820952867032405, 1.6749970892479489]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 2, -2, -2, -2], 'threshold': [0.06371289491653442, 39.19999694824219, -2.0, -2.0, -2.0], 'value': [-2.664640749041227e-15, -0.00822161665965081, -0.040317377840855644, 0.22474207945788957, 1.341139299561324]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [6, 20, -2, -2, 16, -2, -2], 'threshold': [18.02531147003174, 0.11804645135998726, -2.0, -2.0, 8.002907752990723, -2.0, -2.0], 'value': [-2.4076906947144708e-15, -0.01947529663413455, -0.05091189545521459, 0.12020148433720357, 0.5253859895184607, 0.09245897901098174, 1.277973116570515]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 0, -2, -2, -2], 'threshold': [0.06965790688991547, 7.4915618896484375, -2.0, -2.0, -2.0], 'value': [-3.605755584002545e-15, -0.006863586171699009, -0.04283778511904527, 0.1790409597606892, 1.3830976057206175]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [2, 20, -2, -2, 8, -2, -2], 'threshold': [39.19999694824219, 0.0307658975943923, -2.0, -2.0, 14.885714054107666, -2.0, -2.0], 'value': [-3.7170670070443796e-15, -0.03571806915891173, -0.06416927768280101, 0.028135027147666754, 0.247475193458169, 0.12952814760325312, 0.7149743933921978]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 20, -2, -2, -2], 'threshold': [0.06965790688991547, 0.13057079166173935, -2.0, -2.0, -2.0], 'value': [-3.973376307654784e-15, -0.006353978497133185, -0.043329856166562576, 0.1464318478919501, 1.280405348798841]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [2, 20, -2, -2, 8, -2, -2], 'threshold': [39.19999694824219, 0.022936946712434292, -2.0, -2.0, 14.885714054107666, -2.0, -2.0], 'value': [-2.0447466917846282e-16, -0.03317246261010424, -0.06010385168731021, 0.021977526218438685, 0.22983777665573685, 0.12086462027168465, 0.6617677419597988]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 2, -2, -2, -2], 'threshold': [0.06965790688991547, 39.19999694824219, -2.0, -2.0, -2.0], 'value': [-3.6307879563236766e-15, -0.0058823013268812525, -0.03192838592945561, 0.18137337620572397, 1.1853565581916115]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [20, 20, -2, -2, 16, -2, -2], 'threshold': [0.28496111929416656, 0.023106170818209648, -2.0, -2.0, 8.680841445922852, -2.0, -2.0], 'value': [-2.585406082165537e-15, -0.029162441512807228, -0.05502945088590586, 0.02920339901134327, 0.22139878461547868, 0.16892023937220593, 1.7788721205929534]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 15, -2, -2, -2], 'threshold': [0.06371289491653442, 249.79999542236328, -2.0, -2.0, -2.0], 'value': [-2.725125555643917e-15, -0.00608651473316688, 0.15839783208836442, -0.030697922612208613, 0.9928538928444214]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 20, -2, -2, 16, -2, -2], 'threshold': [13.442291259765625, 0.03840871341526508, -2.0, -2.0, 8.680841445922852, -2.0, -2.0], 'value': [-3.388895614331186e-15, -0.020930830007252668, -0.04947090729138513, 0.04386785094721371, 0.2691666029316134, 0.1836076047542725, 1.5594468512036288]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 20, -2, -2, -2], 'threshold': [0.06965790688991547, 0.13057079166173935, -2.0, -2.0, -2.0], 'value': [-1.7607072112851602e-15, -0.0051185910337993145, -0.03467103501870061, 0.11699330625277145, 1.0314594770737133]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [2, 20, -2, -2, 4, -2, -2], 'threshold': [39.19999694824219, 0.018093627877533436, -2.0, -2.0, 13.910624980926514, -2.0, -2.0], 'value': [-3.3686161499121392e-15, -0.02651872003360154, -0.047939257812433224, 0.014447327138576792, 0.1837368459470836, 0.06230943603142163, 0.4712381127737395]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 15, -2, -2, -2], 'threshold': [0.06965790688991547, 249.79999542236328, -2.0, -2.0, -2.0], 'value': [-3.090577874951185e-15, -0.004753034346498753, 0.13868066529974962, -0.026406305016995996, 0.9577952778763135]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [20, 20, -2, -2, 17, -2, -2], 'threshold': [0.30956993997097015, 0.020082741975784302, -2.0, -2.0, 0.07217402011156082, -2.0, -2.0], 'value': [-2.525855056893384e-15, -0.022705022463089565, -0.04464317941538999, 0.023614971061924325, 0.18571726204650874, 0.9933034435178218, 0.09214759674389554]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 0, -2, -2, -2], 'threshold': [0.06965790688991547, 7.737030029296875, -2.0, -2.0, -2.0], 'value': [-3.06069882589143e-15, -0.004430619968418719, -0.026635744425492852, 0.11550165513605774, 0.8928247882199511]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [5, 20, -2, -2, 16, -2, -2], 'threshold': [0.030293701216578484, 0.07107210531830788, -2.0, -2.0, 7.984557151794434, -2.0, -2.0], 'value': [-3.529589893006089e-15, -0.00823749758239767, -0.03437485262134038, 0.06255458291962294, 0.4379077479145681, 0.008744526436260688, 1.147258750069066]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [15, 8, -2, -2, 20, -2, -2], 'threshold': [247.0, 14.885714054107666, -2.0, -2.0, 0.018093627877533436, -2.0, -2.0], 'value': [-2.5237784678675244e-15, 0.17625955357379244, 0.0866523664094273, 0.5671709075783339, -0.019388550893118014, -0.03948423295426857, 0.017181130161922516]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 2, -2, -2, -2], 'threshold': [0.06965790688991547, 39.19999694824219, -2.0, -2.0, -2.0], 'value': [-1.8217272816630953e-15, -0.003937404496541599, -0.021375740813782323, 0.12143374176026367, 0.7934357631254387]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [20, 9, -2, -2, 17, -2, -2], 'threshold': [0.30956993997097015, 0.323357492685318, -2.0, -2.0, 0.07217402011156082, -2.0, -2.0], 'value': [-2.1406546299074585e-15, -0.018790901835979316, -0.02077235399719266, 0.3431929649363301, 0.15370144848065076, 0.8880807228614815, 0.06861378293416999]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 15, -2, -2, -2], 'threshold': [0.06965790688991547, 249.79999542236328, -2.0, -2.0, -2.0], 'value': [-2.308598523184161e-15, -0.0036672219616149158, 0.1072732621101146, -0.020415199151394222, 0.7389906366539543]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [20, 20, -2, -2, 16, -2, -2], 'threshold': [0.30956993997097015, 0.019564222544431686, -2.0, -2.0, 8.584607124328613, -2.0, -2.0], 'value': [-1.5892665218125138e-15, -0.017416757631203098, -0.035357776763874506, 0.02002992823971086, 0.14246154331065866, 0.0879780088561819, 1.167555164595079]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [15, 16, -2, -2, 20, -2, -2], 'threshold': [247.0, 8.670892715454102, -2.0, -2.0, 0.01377128716558218, -2.0, -2.0], 'value': [-1.3393315485693524e-15, 0.14559941647119207, 0.09633707324726662, 0.7367475351582997, -0.016015935811831156, -0.033441125752311, 0.01364549385382919]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 20, -2, -2, -2], 'threshold': [0.06371289491653442, 0.13057079166173935, -2.0, -2.0, -2.0], 'value': [-2.889041295984286e-15, -0.0037201364684984364, -0.02235091052148171, 0.07372430861797072, 0.6068418687189951]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 2, -2, -2, -2], 'threshold': [0.06965790688991547, 39.19999694824219, -2.0, -2.0, -2.0], 'value': [-1.495634431493189e-15, -0.0031943424620282735, -0.017049390100817022, 0.0964151141006523, 0.6436995617975241]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [5, 9, -2, -2, 16, -2, -2], 'threshold': [0.041196953505277634, 0.32685521245002747, -2.0, -2.0, 7.984557151794434, -2.0, -2.0], 'value': [-1.1447924690291972e-15, -0.005341320390853933, -0.008708912844439202, 0.3266093248122332, 0.357081500486879, -0.03568567862374903, 0.9800398398869486]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [20, 20, -2, -2, 16, -2, -2], 'threshold': [0.3247312009334564, 0.034116534516215324, -2.0, -2.0, 8.680841445922852, -2.0, -2.0], 'value': [-9.596439477649652e-16, -0.014540891098308913, -0.028637463502544258, 0.020798801632759344, 0.12448791350982501, 0.08279299222501597, 1.3442974563876786]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [2, 20, -2, -2, 16, -2, -2], 'threshold': [43.349998474121094, 0.01372611103579402, -2.0, -2.0, 8.679651737213135, -2.0, -2.0], 'value': [-1.2503292945541544e-15, -0.013664676516299722, -0.027659161685407323, 0.009812407880050092, 0.1242243319663547, 0.07352461675346945, 0.7470273909749093]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [0, 9, -2, -2, 16, -2, -2], 'threshold': [15.108978271484375, 0.32685521245002747, -2.0, -2.0, 8.258934020996094, -2.0, -2.0], 'value': [-2.1679208494073952e-15, -0.009889825629335408, -0.012396611580572014, 0.247348413261991, 0.16209304113420156, -0.04072922784589941, 0.665859493230091]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 20, -2, -2, -2], 'threshold': [0.06965790688991547, 0.25070081651210785, -2.0, -2.0, -2.0], 'value': [-1.979415208443314e-15, -0.0027500546648106384, -0.014696137282740726, 0.08132287886423928, 0.5541700690205934]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [5, 9, -2, -2, 16, -2, -2], 'threshold': [0.041196953505277634, 0.32685521245002747, -2.0, -2.0, 7.908315420150757, -2.0, -2.0], 'value': [-1.601058929766042e-15, -0.004568427491465839, -0.007444211734635777, 0.27890365178842846, 0.30541155073027304, -0.061986838745122855, 0.8511210742361193]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [2, 9, -2, -2, 16, -2, -2], 'threshold': [43.349998474121094, 0.01246999716386199, -2.0, -2.0, 8.679651737213135, -2.0, -2.0], 'value': [-9.639407093476348e-16, -0.012077117235613931, -0.02179538184740947, 0.016452985319298067, 0.10979197486920912, 0.06300554119131452, 0.6845236847484806]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [20, 20, -2, -2, 17, -2, -2], 'threshold': [0.33756163716316223, 0.034116534516215324, -2.0, -2.0, 0.07654457166790962, -2.0, -2.0], 'value': [-1.3129795752256733e-15, -0.01178122300318685, -0.023870344657483167, 0.017935641935214314, 0.10660152889906777, 0.6812485679191287, 0.02820274051689676]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 0, -2, -2, -2], 'threshold': [0.06965790688991547, 7.7977447509765625, -2.0, -2.0, -2.0], 'value': [-1.621491745303179e-15, -0.0024165726970468925, -0.01422578354901002, 0.062234512319180105, 0.486969322992772]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [15, 6, -2, -2, 9, -2, -2], 'threshold': [247.0, 12.622644901275635, -2.0, -2.0, 0.20626702904701233, -2.0, -2.0], 'value': [-1.336816394880929e-15, 0.09939407314921524, 0.013263034013101777, 0.3237690490500149, -0.010933348046414234, -0.012713523367443533, 0.12542508124897106]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 20, -2, -2, -2], 'threshold': [0.06965790688991547, 0.040479751303792, -2.0, -2.0, -2.0], 'value': [-1.302799795908878e-15, -0.002228596643139613, -0.020978110106711592, 0.033838537471126695, 0.44908982041385237]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [15, 16, -2, -2, 9, -2, -2], 'threshold': [247.0, 8.670892715454102, -2.0, -2.0, 0.20782454311847687, -2.0, -2.0], 'value': [-2.3607486476807085e-15, 0.09244267476698785, 0.053733711965533525, 0.5569502283844363, -0.010168694224369773, -0.011819631141566193, 0.1188910419061037]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [20, 9, -2, -2, 17, -2, -2], 'threshold': [0.33756163716316223, 0.323357492685318, -2.0, -2.0, 0.07654457166790962, -2.0, -2.0], 'value': [-2.830031395039662e-16, -0.0099701762102429, -0.011243519500513253, 0.19238437318010138, 0.09021440533953493, 0.6244526162558706, 0.017328571776861097]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 20, -2, -2, -2], 'threshold': [0.06371289491653442, 0.034116534516215324, -2.0, -2.0, -2.0], 'value': [-1.6418366525560605e-15, -0.002271167869791841, -0.019534370257459226, 0.028959364264614398, 0.37048096647790324]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [2, 9, -2, -2, 16, -2, -2], 'threshold': [43.349998474121094, 0.007578115677461028, -2.0, -2.0, 8.679651737213135, -2.0, -2.0], 'value': [-2.2408905858918044e-15, -0.009232827089730432, -0.017705083046950097, 0.010848647313223374, 0.083934791724809, 0.04245225891079887, 0.5935125718663076]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [5, 9, -2, -2, 16, -2, -2], 'threshold': [0.041196953505277634, 0.32685521245002747, -2.0, -2.0, 7.908315420150757, -2.0, -2.0], 'value': [-2.1170268366169883e-15, -0.003341386160297682, -0.005568172439915422, 0.2161576038262572, 0.22338056819590676, -0.10076290143808857, 0.70484206456794]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [20, 20, -2, -2, 16, -2, -2], 'threshold': [0.33756163716316223, 0.034116534516215324, -2.0, -2.0, 8.680841445922852, -2.0, -2.0], 'value': [-6.961662149528756e-16, -0.008848094886676807, -0.017740774355158428, 0.01301143819292244, 0.0800613351015076, 0.04599882162625677, 1.0906729070833636]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [2, 9, -2, -2, 16, -2, -2], 'threshold': [43.349998474121094, 0.006710726302117109, -2.0, -2.0, 8.679651737213135, -2.0, -2.0], 'value': [-7.439492512393493e-16, -0.008390541380247, -0.016166688692807542, 0.009234400380216874, 0.07627764891132914, 0.038066096766025584, 0.5456742020405219]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [20, 12, -2, -2, 17, -2, -2], 'threshold': [0.33756163716316223, 7.7756195068359375, -2.0, -2.0, 0.07654457166790962, -2.0, -2.0], 'value': [-4.144924440585965e-16, -0.008283670166679295, -0.009153264228751777, 0.20814414841010812, 0.07495417958090511, 0.5527983961972153, 0.009762148517749121]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 9, -2, -2, -2], 'threshold': [0.06965790688991547, 0.32685521245002747, -2.0, -2.0, -2.0], 'value': [-1.8631086413383355e-15, -0.0017103336867872365, -0.003672660028199659, 0.19366374899558664, 0.34465341703319363]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [20, 12, -2, -2, 16, -2, -2], 'threshold': [0.30956993997097015, 7.7756195068359375, -2.0, -2.0, 8.680841445922852, -2.0, -2.0], 'value': [-1.0016543400519895e-15, -0.008147135171136763, -0.008905973611218485, 0.20375024784441423, 0.0666400414254667, 0.03729376914684788, 0.9345873203919092]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [16, 0, -2, -2, 8, -2, -2], 'threshold': [9.038370609283447, 19.887680053710938, -2.0, -2.0, 1.798064410686493, -2.0, -2.0], 'value': [-7.43617153276606e-16, -0.0028688661279116616, -0.004780935574073191, 0.17991470556356468, 0.17932166885092346, -0.012273715013987517, 0.6791602144043822]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [15, 6, -2, -2, 4, -2, -2], 'threshold': [247.0, 12.622644901275635, -2.0, -2.0, 17.2786922454834, -2.0, -2.0], 'value': [-1.193289515935569e-15, 0.06711594378558114, -0.005038723476724818, 0.2550818837125965, -0.00738275381641466, -0.00524024908016783, -0.09102669941525025]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [16, 0, -2, -2, 8, -2, -2], 'threshold': [9.038370609283447, 19.887680053710938, -2.0, -2.0, 1.798064410686493, -2.0, -2.0], 'value': [-1.0834183236174549e-15, -0.00272143789868467, -0.004474664977317175, 0.16487765640299398, 0.1701065033737275, -0.011398016809279734, 0.6436197663217489]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [20, 12, -2, -2, 17, -2, -2], 'threshold': [0.30956993997097015, 7.7756195068359375, -2.0, -2.0, 0.07217402011156082, -2.0, -2.0], 'value': [-7.108747360469039e-16, -0.007379403929453795, -0.00810160548670415, 0.19428752793377146, 0.060360331972424554, 0.501747286025217, 0.009219747218465597]}, {'left': [1, 2, -1, -1, -1], 'right': [4, 3, -1, -1, -1], 'feature': [5, 20, -2, -2, -2], 'threshold': [0.06965790688991547, 0.034116534516215324, -2.0, -2.0, -2.0], 'value': [-8.073360079811873e-16, -0.001445436061697564, -0.014260697095632657, 0.02166297502868567, 0.29127326533745745]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [16, 4, -2, -2, 8, -2, -2], 'threshold': [9.038370609283447, 19.895241737365723, -2.0, -2.0, 1.798064410686493, -2.0, -2.0], 'value': [-7.33272301737153e-16, -0.0025674227937315633, -0.003711904268719343, 0.21861178152516236, 0.1604796179015261, -0.009855801538286907, 0.6048546680283319]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [15, 6, -2, -2, 0, -2, -2], 'threshold': [247.0, 12.622644901275635, -2.0, -2.0, 17.359329223632812, -2.0, -2.0], 'value': [-1.1329058038597728e-15, 0.05874752840941893, -0.006666339296818414, 0.22915340226600356, -0.00646222812503673, -0.004216699170465149, -0.09412826616881223]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [16, 9, -2, -2, 8, -2, -2], 'threshold': [9.038370609283447, 0.0915045402944088, -2.0, -2.0, 1.798064410686493, -2.0, -2.0], 'value': [-4.71889716366488e-16, -0.002435494095396132, -0.007502246724405095, 0.0414761491518083, 0.15223326784543742, -0.009152176502849305, 0.5732594123658203]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [20, 12, -2, -2, 17, -2, -2], 'threshold': [0.33756163716316223, 7.7756195068359375, -2.0, -2.0, 0.07654457166790962, -2.0, -2.0], 'value': [-1.6486910568312102e-15, -0.006194288908004377, -0.006920448664778289, 0.17453506396061544, 0.05604856710183294, 0.4615489102062172, 0.0007263720337948874]}, {'left': [1, 2, -1, -1, 5, -1, -1], 'right': [4, 3, -1, -1, 6, -1, -1], 'feature': [16, 9, -2, -2, 20, -2, -2], 'threshold': [9.038370609283447, 0.323357492685318, -2.0, -2.0, 0.04874321073293686, -2.0, -2.0], 'value': [-9.01384197512655e-16, -0.002297265643102268, -0.0036635410531506204, 0.15019998625405484, 0.1435931446598881, -0.016192645509516893, 0.5284105893178713]}]}

def make_policy(metadata, action_spec=None, **overrides):
    return AdaptiveReserveThermalPolicy(
        metadata,
        action_spec,
        FROZEN_CONFIG,
        recovery_model=RECOVERY_MODEL,
        **dict(FROZEN_OPTIONS, **overrides),
    )
