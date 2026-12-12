"""Rough Kaggle prediction anchored to recorded Public scores and full-month local runs."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
E = ROOT / 'experiments/evidence'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    public21_path = E / 'economic-thermal-20261208/public_observation.json'
    public22_path = E / 'vacancy-thermal-20261208/public_observation.json'
    local21_path = E / 'thermal-controller/development_report.json'
    local22_path = E / 'vacancy-thermal-20261208/development_report.json'
    parent_path = E / 'v78-startup-cooling-guard-20261211/transfer/dev-panel.json'
    p21 = read(public21_path)['public_score']
    p22 = read(public22_path)['public_score']
    l21 = read(local21_path)['comparisons']['load_v2']['mean_score']
    l22 = read(local22_path)['comparison']['candidate_mean']
    elasticity = math.log(p22/p21)/math.log(l22/l21)
    old_panel = read(parent_path)['rows']
    rows, proxy = [], []
    source_paths = [public21_path, public22_path, local21_path, local22_path, parent_path]
    for old in old_panel:
        building, weather = old['pair']
        fresh_path = OUT / f'{building}-{weather}.json'
        if fresh_path.exists():
            fresh = read(fresh_path)
            assert fresh['steps'] == 8640 and fresh['seed'] == 42
            assert fresh['identical_initial_and_exogenous']
            assert fresh['notebook_sha256'] == sha(ROOT/'notebooks/24_submit_adaptive_opening.ipynb')
            assert fresh['raw_sha256'] == sha(fresh_path.with_suffix('.npz'))
            assert math.isclose(fresh['baseline_v22'], old['baseline'], rel_tol=1.e-13)
            score = fresh['score']
            rows.append(dict(pair=old['pair'], local_final24=score,
                             local_v22=fresh['baseline_v22'], relative_gain_vs_v22=fresh['relative_gain_vs_v22'],
                             local_v78=old['score'], relative_gain_vs_v78=1-score/old['score'],
                             components=fresh['components'], component_deltas=fresh['component_deltas'],
                             steps=8640, python=fresh['python'], packages=fresh['packages']))
            source_paths.append(fresh_path)
            kind = 'Measured final24 full30days in isolated Python3.12 runtime'
        else:
            score = old['score']
            kind = 'Older V78 proxy, NOT a measured final24 result'
        proxy.append(dict(pair=old['pair'], score=score, kind=kind))
    assert len(rows) == 2 and len(proxy) == 10
    proxy_mean = sum(row['score'] for row in proxy)/len(proxy)
    direct = p22*proxy_mean/l22
    adjusted = p22*(proxy_mean/l22)**elasticity
    center = round((direct+adjusted)/2, 4)
    result = dict(
        measured_full_month_cases=rows,
        anchors=dict(public21=p21, public22=p22, local21_development10=l21,
                     local22_development10=l22, historical_log_elasticity=elasticity),
        proxy_development_panel=proxy, proxy_mean=proxy_mean,
        direct_kaggle_projection=direct, historical_adjusted_projection=adjusted,
        rough_central_prediction=center,
        informal_plausible_range=[round(center-.0003, 4), round(center+.0004, 4)],
        method='Replace two matched full-month V78 development cases with the new final24 measurements. '
               'Scale by the known V22 Public score; also attenuate using the V21-to-V22 historical transfer. '
               'Central value is the midpoint of these two projections rounded to four decimals.',
        limitations=['Eight proxy rows remain V78, not newly measured final24.',
                     'Historical calibration uses only two displayed Public scores and is approximate.',
                     'Plausible range is judgment, not a statistical confidence interval.',
                     'Known local scenarios cannot establish hidden Kaggle performance.',
                     'Earlier7/14day scores are not mixed into this full-month proxy.'],
        notebook_sha256=sha(ROOT/'notebooks/24_submit_adaptive_opening.ipynb'),
        evidence_sources={str(path.relative_to(ROOT)):sha(path) for path in source_paths},
        actual_kaggle_score_verified=False)
    (OUT/'prediction.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
