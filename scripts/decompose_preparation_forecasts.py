#!/usr/bin/env python3
"""Diagnose forcing error only after all intervention inputs are observed.

Oracle weather/count values are retrospective diagnostic interventions and
never enter the original guard decisions or controller. Compare original
causal predictions with independently substituted exogenous histories.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
from dataclasses import replace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assess_predictive_trials import write
import smart_buildings.learning.rolling_forecast_guard as guard_module
import diagnose_preparation_forecasts


class ForcingDiagnosticValidation(guard_module.OnlineThermalValidation):
    records = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observed = {}

    def update(self, step, obs, *args, **kwargs):
        self.observed[step] = obs.copy()
        return super().update(step, obs, *args, **kwargs)

    def replay(self, snapshot, horizon, *, parts=False):
        causal = super().replay(snapshot, horizon, parts=True)
        if snapshot.decision['phase'] != 'preparation' or snapshot.origin < 2016:
            return causal if parts else causal['hybrid']
        truth_obs = self.observed[self.last_step]
        truth = truth_obs[self.fast.t_indices]*self.fast._zone_std+self.fast._zone_mean
        result = {'origin': snapshot.origin, 'horizon': horizon,
                  'causal_error': causal['hybrid']-truth}
        for mode in ('weather', 'occupancy', 'all'):
            forcing = {k: v.copy() for k, v in snapshot.forcing.items()}
            for j in range(horizon):
                actual = self.observed[snapshot.origin+j]
                if mode in ('weather', 'all'):
                    forcing['outside'][j] = actual[self.forecaster.oat_indices]
                if mode in ('occupancy', 'all'):
                    forcing['occupants'][j] = actual[self.forecaster.count_index]
                    forcing['comfort'][j] = actual[self.forecaster.now_index] > .5
                    forcing['soon'][j] = actual[self.forecaster.soon_index] > .5
                if mode == 'all':
                    forcing['water'][j] = actual[self.forecaster.water_index]
            intervention = replace(snapshot, forcing=forcing)
            prediction = super().replay(intervention, horizon)
            result[mode+'_oracle_error'] = prediction-truth
        self.records.append(result)
        return causal if parts else causal['hybrid']


def main():
    guard_module.OnlineThermalValidation = ForcingDiagnosticValidation
    diagnose_preparation_forecasts.main()
    directory = ROOT/'experiments/evidence/v28-preparation-diagnosis-20261210'
    rows = ForcingDiagnosticValidation.records
    np.savez_compressed(directory/'forcing_intervention_errors.npz',
        origin=[r['origin'] for r in rows], horizon=[r['horizon'] for r in rows],
        **{k: [r[k] for r in rows] for k in
           ['causal_error', 'weather_oracle_error', 'occupancy_oracle_error', 'all_oracle_error']})
    summary = []
    for row in rows:
        summary.append({'origin': row['origin'], 'horizon': row['horizon'],
                        **{k: {'rmse_k': float(np.sqrt(np.mean(v*v))),
                               'max_error_k': float(np.max(abs(v)))}
                           for k, v in row.items() if k.endswith('_error')}})
    write(directory/'forcing_decomposition.json', {'scope': __doc__, 'rows': summary})


if __name__ == '__main__':
    main()
