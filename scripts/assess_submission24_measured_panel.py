"""Report the fixed controller's real monthly development panel without proxies."""
import json
from pathlib import Path
import numpy as np

from study_submission24_economics import ROOT, sha, write

OUT = ROOT / 'experiments/evidence/v111-measured-panel-20261211'


def main():
    plan = json.loads((OUT/'protocol.json').read_text())
    assert sha(ROOT/plan['controller']) == plan['controller_sha256']
    paths = [ROOT/p for p in plan['existing_actual_months']]
    paths += [OUT/plan.get('retry_outputs', {}).get(weather, f'{weather}.json')
              for _, weather in plan['cases']]
    rows, pending = [], []
    for path in paths:
        if not path.exists():
            pending.append(str(path.relative_to(ROOT)))
            continue
        row = json.loads(path.read_text())
        assert row['steps'] == plan['steps'] and row['seed'] == plan['seed']
        assert row['controller_sha256'] == plan['controller_sha256']
        assert row['identical_initial_and_exogenous']
        assert sha(path.with_suffix('.npz')) == row['raw_sha256']
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as z:
            assert len(z['reward']) == plan['steps']
            assert float(-z['reward'][:, 0].mean()) == row['score']
        rows.append(dict(pair=row['pair'], score=row['score'], baseline_v22=row['baseline_v22'],
                         gain_vs_v22=row['gain_vs_v22'], components=row['components'],
                         receipt=str(path.relative_to(ROOT)), raw_sha256=row['raw_sha256']))
    report = dict(rows=rows, pending=pending, actual_months=len(rows),
                  controller_sha256=plan['controller_sha256'],
                  complete=len(rows) == 10 and not pending,
                  uses_proxy_scores=False, public_score=False, notebook_exported=False)
    if report['complete']:
        anchors = json.loads((ROOT/'experiments/evidence/v104-notebook24-panel-fill-20261211/updated-projection.json').read_text())['anchors']
        old = np.array([r['baseline_v22'] for r in rows])
        new = np.array([r['score'] for r in rows])
        np.testing.assert_allclose(old.mean(), anchors['local22_development10'], rtol=1.e-12)
        ratio = float(new.mean()/old.mean())
        report.update(anchors=anchors, local_mean=float(new.mean()), baseline_v22_mean=float(old.mean()),
                      pooled_gain_vs_v22=1.-ratio,
                      direct_projection=anchors['public22']*ratio,
                      historical_adjusted_projection=anchors['public22']*ratio**anchors['historical_log_elasticity'],
                      per_weather={}, per_building={})
        for field, key_fn in [('per_weather', lambda r:r['pair'][1].split('_')[0]),
                              ('per_building', lambda r:r['pair'][0])]:
            for key in sorted({key_fn(r) for r in rows}):
                chosen = [r for r in rows if key_fn(r) == key]
                report[field][key] = dict(cases=len(chosen),
                    gain_vs_v22=1.-sum(r['score'] for r in chosen)/sum(r['baseline_v22'] for r in chosen))
        report['projection_scope'] = 'A rough forecast anchored to the actual0.01028 Kaggle22 score and one historical local/public elasticity. Ten actual monthly scenario scores remove proxy rows but do not establish a calibrated Kaggle probability or confidence interval.'
        report['point_estimates_below_target'] = bool(max(report['direct_projection'], report['historical_adjusted_projection']) < .0095)
        report['point_estimates_with_1p5percent_margin'] = bool(max(report['direct_projection'], report['historical_adjusted_projection']) < .0095*.985)
        report['target_evidence_complete'] = False
        report['remaining_review'] = 'Assess transfer, material per-case/comfort regressions and one separate stochastic trial before any source/notebook handoff. No automatic qualification from a point forecast.'
    write(OUT/'assessment.json', report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['rows','anchors']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
