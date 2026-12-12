#!/usr/bin/env python3
"""Capture matured diagnostic residuals; never alter predictions or guard state."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assess_predictive_trials import write
import smart_buildings.learning.rolling_forecast_guard as guard_module
import diagnose_preparation_forecasts


class TracedValidation(guard_module.OnlineThermalValidation):
    records = []

    def update(self, *args, **kwargs):
        issued, matured = super().update(*args, **kwargs)
        self.records.extend(r for r in matured if r['phase'] == 'preparation')
        return issued, matured


def main():
    guard_module.OnlineThermalValidation = TracedValidation
    diagnose_preparation_forecasts.main()
    directory = ROOT/'experiments/evidence/v28-preparation-diagnosis-20261210'
    rows = TracedValidation.records
    np.savez_compressed(directory/'matured_preparation_errors.npz',
        origin=[r['origin'] for r in rows], horizon=[r['horizon'] for r in rows],
        error=[r['error'] for r in rows], legacy_error=[r['legacy_error'] for r in rows])
    summary = []
    for r in rows:
        if r['origin'] < 2016:
            continue
        summary.append({'origin': r['origin'], 'horizon': r['horizon'],
                        'mean_error_k': float(np.mean(r['error'])),
                        'absolute_error_p95_k': float(np.quantile(abs(r['error']), .95)),
                        'maximum_error_k': float(np.max(abs(r['error']))),
                        'largest_zone_index': int(np.argmax(abs(r['error'])))})
    write(directory/'tail_time_trace.json', {'matured_errors_only': True, 'rows': summary})


if __name__ == '__main__':
    main()
