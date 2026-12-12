"""Prospective joint hypothesis, evaluated by the official weighted reward.

Each standalone component retains its recorded failed gate. The joint
controller combines distinct operating mechanisms; no sum of standalone
percentages qualifies it. It must pass new paired total-reward and robustness
checks plus the unchanged final10% development target before any export.
"""
from __future__ import annotations

from smart_buildings.learning.calibrated_margin_policy import CalibratedMarginPolicy
from smart_buildings.learning.heating_timing_policy import HeatingTimingPolicy
from smart_buildings.learning.pressure_frontier_policy import PressureFrontierPolicy


class JointEnergyPolicy(CalibratedMarginPolicy, HeatingTimingPolicy, PressureFrontierPolicy):
    def __init__(self, building_meta_data, action_spec, config=None, **options):
        options.setdefault('calibrate_margins', True)
        options.setdefault('heating_timing', 'ramp_one_hour')
        options.setdefault('pressure_frontier', True)
        options.setdefault('vacancy_grace_steps', 3)
        super().__init__(building_meta_data, action_spec, config, **options)
