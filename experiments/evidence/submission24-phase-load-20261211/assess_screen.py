"""Aggregate only complete paired reward runs, retaining their actual horizons."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PLAN = json.loads((OUT / 'screen-plan.json').read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows = []
    for case in PLAN['cases']:
        b, w, horizon = case['building'], case['weather'], case['steps']
        reports, tapes = [], []
        for variant in ('23', '24'):
            path = OUT / f'screen-{variant}-{b}-{w}.json'
            report = json.loads(path.read_text())
            assert report['steps'] == horizon and report['seed'] == PLAN['seed']
            assert report['raw_sha256'] == sha(path.with_suffix('.npz'))
            with np.load(path.with_suffix('.npz'), allow_pickle=False) as data:
                obs, rewards = data['observations'], data['reward']
            assert len(obs) == horizon + 1 and len(rewards) == horizon
            assert np.isfinite(rewards).all() and report['score'] == float(-rewards[:, 0].mean())
            reports.append(report)
            tapes.append((obs, rewards))
        assert reports[0]['scenario_sha256'] == reports[1]['scenario_sha256']
        meta = json.loads((ROOT / f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json').read_text())
        exogenous = [i for i, name in enumerate(meta['meta']['observation_field_names'])
                     if name.startswith(('hod_', 'dow_'))
                     or name in ('num_occupants', 'comfort_mode_now', 'comfort_mode_soon')
                     or 'outside_air_temperature' in name]
        np.testing.assert_array_equal(tapes[0][0][0], tapes[1][0][0])
        np.testing.assert_array_equal(tapes[0][0][:, exogenous], tapes[1][0][:, exogenous])
        weights = np.asarray([meta['weights'][k] for k in
                              ('productivity_weight', 'energy_cost_weight', 'carbon_emission_weight')])
        weights /= weights.sum()
        for report, (_, reward) in zip(reports, tapes):
            components = reward[:, 1:].mean(axis=0) * weights
            assert np.allclose(components, report['components'], rtol=1.e-12, atol=1.e-12)
            assert np.isclose(components.sum(), report['score'], rtol=2.e-6, atol=1.e-7)
        baseline, candidate = reports
        rows.append(dict(pair=[b, w], steps=horizon, days=horizon/288,
                         baseline23=baseline['score'], candidate24=candidate['score'],
                         gain=1.-candidate['score']/baseline['score'],
                         component_deltas=(np.asarray(candidate['components'])-baseline['components']).tolist(),
                         candidate_phase_zone_calls=candidate['phase_zone_calls'],
                         identical_initial_and_exogenous_inputs=True))
    full = [row for row in rows if row['steps'] == 8640]
    result = dict(rows=rows,
                  full_month_pooled_gain=1.-sum(r['candidate24'] for r in full)/sum(r['baseline23'] for r in full),
                  all_pairs_improved=all(r['gain'] > 0 for r in rows),
                  minimum_pair_gain=min(r['gain'] for r in rows),
                  scope='Coarse same-seed official physical reward comparison. '
                        'Two full-month cases are pooled; the 14-day transfer case is separate. '
                        'Previously examined local scenarios, not hidden Kaggle scores.',
                  kaggle_target_verified=False,
                  notebook_sha256=sha(ROOT / 'notebooks/24_candidate_phase_load.ipynb'))
    (OUT / 'screen-assessment.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
