#!/usr/bin/env python3
"""Apply the fixed causal thermal/optional weather gates without changing them."""
import argparse
import json
from pathlib import Path

from assess_predictive_trials import ROOT, read, write, sha


def assess(protocol, report):
    import numpy as np
    assert len(report['rows']) == 5
    for sources in (protocol['sources'], report['sources']):
        for name, digest in sources.items():
            assert sha(ROOT/name) == digest, name
    gate = protocol['gate']
    metrics = {}
    passed = True
    for horizon, required in gate['minimum_mean_rmse_reduction_vs_legacy'].items():
        old = np.array([r['metrics']['legacy'][horizon]['all']['rmse_k'] for r in report['rows']])
        new = np.array([r['metrics']['hybrid_filtered'][horizon]['all']['rmse_k'] for r in report['rows']])
        gain, worst = float(1-new.mean()/old.mean()), float(np.max(new/old-1))
        metrics[horizon] = {'mean_rmse_reduction_vs_legacy': gain,
                            'worst_pair_relative_regression': worst}
        passed &= gain >= required and worst <= gate['maximum_pair_relative_regression']
    exact = all(r['metrics']['legacy']['1']['all'] == r['metrics']['hybrid_filtered']['1']['all']
                for r in report['rows'])
    passed &= exact
    cold_pair = protocol.get('cold_pair', ['building_train_1', 'fairbanks_1'])
    cold = next(r for r in report['rows'] if r['pair'] == cold_pair)
    cold95 = {h: cold['metrics']['hybrid_filtered'][h]['all']['absolute_error_p95_k']
              for h in gate['cold_pair_max_p95_k']}
    passed &= all(cold95[h] <= threshold for h, threshold in gate['cold_pair_max_p95_k'].items())
    weather = None
    if 'additional_weather_gate' in protocol:
        reference = read(ROOT/protocol['reference_report'])
        rows = []
        for row in report['rows']:
            old = next(r for r in reference['rows'] if r['pair'] == row['pair'])
            assert old['reference_trajectory_sha256'] == row['reference_trajectory_sha256']
            before, after = (r['forcing_metrics']['12']['weather_rmse_k'] for r in [old, row])
            rows.append({'pair': row['pair'], 'baseline_rmse_k': before,
                         'candidate_rmse_k': after, 'relative_reduction': 1-after/before})
        wg = protocol['additional_weather_gate']
        cold_gain = next(r['relative_reduction'] for r in rows if r['pair'] == cold_pair)
        weather_pass = (cold_gain >= wg['minimum_cold_one_hour_weather_rmse_reduction']
                        and all(r['relative_reduction'] >= -wg['maximum_pair_one_hour_weather_relative_regression']
                                for r in rows))
        weather = {'rows': rows, 'passes_gate': weather_pass}
        passed &= weather_pass
    return {'metrics': metrics, 'one_step_exact_to_legacy': exact,
            'cold_pair_p95_k': cold95, 'weather': weather,
            'passes_causal3h_model_gate': bool(passed), 'scope': protocol['scope'],
            'reward_improvement_proven': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    result = assess(read(args.directory/'protocol.json'), read(args.directory/'forecast_report.json'))
    write(args.directory/'assessment.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
