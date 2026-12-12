#!/usr/bin/env python3
"""Verify completed raw episodes and adjudicate the fixed v24/v25 gates."""
import hashlib
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def assert_reward_reconstruction(reward, weights):
    # RewardResponse stores each component and the total as separate protobuf
    # float32 fields. Their independent rounding permits half an ULP per
    # field; use that bound instead of an arbitrary relative tolerance.
    serialized = reward.astype(np.float32)
    np.testing.assert_array_equal(serialized.astype(np.float64), reward)
    ulp = np.abs(np.spacing(serialized).astype(np.float64))
    reconstructed = reward[:, 1:] @ weights
    bound = .5 * (ulp[:, 0] + ulp[:, 1:] @ np.abs(weights))
    bound += 8*np.finfo(np.float64).eps*(np.abs(reconstructed)+np.abs(reward[:, 0]))
    assert np.all(np.abs(reconstructed+reward[:, 0]) <= bound), 'Reward exceeds float32 rounding bound'


def episode(folder, options, steps):
    summary, meta = read(folder/'summary.json'), read(folder/'metadata.json')
    for field in ('building', 'weather', 'seed', 'steps', 'baseline', 'options'):
        assert summary[field] == meta[field], field
    assert summary['steps'] == steps and summary['seed'] == 42
    assert summary['options'] == options and meta['options'] == options
    for key, suffix in [('metadata','.json'),('trajectory','.npz')]:
        assert sha(folder/(key+suffix)) == summary[key+'_sha256']
    for path, digest in meta['sources'].items():
        assert sha(ROOT/path) == digest, path
    with np.load(folder/'trajectory.npz', allow_pickle=False) as z:
        observations, actions, discrete, reward = [z[k] for k in ['observations','actions','discrete','reward']]
    assert len(reward) == steps and len(observations) == steps+1
    assert len(actions) == steps and len(discrete) == steps
    assert np.isfinite(observations).all()
    assert np.isfinite(actions).all() and (abs(actions) <= 1).all() and np.isin(discrete,[0,1]).all()
    assert np.isfinite(reward).all() and (reward[:,0] <= 1e-12).all()
    assert -reward[:,0].mean() == summary['score']
    weights = np.array([meta['weights'][k] for k in ['productivity_weight','energy_cost_weight','carbon_emission_weight']])
    weights /= weights.sum()
    np.testing.assert_allclose(reward[:,1:].mean(0)*weights,
        [summary['comfort_loss'],summary['energy_loss'],summary['carbon_loss']], rtol=1e-12, atol=1e-15)
    assert_reward_reconstruction(reward, weights)
    return summary, meta, observations, reward


def compare_inputs(meta, obs, baseline_folder):
    base_meta = read(baseline_folder/'metadata.json')
    base_summary = read(baseline_folder/'summary.json')
    assert sha(baseline_folder/'trajectory.npz') == base_summary['trajectory_sha256']
    assert sha(baseline_folder/'metadata.json') == base_summary['metadata_sha256']
    for field in ('building', 'weather', 'seed'):
        assert meta[field] == base_meta[field] == base_summary[field], field
    # A reference is comparable only under the same simulator and reward.
    physical_sources = {p: v for p, v in meta['sources'].items()
                        if p.startswith('smart_buildings/') and '/learning/' not in p}
    for path, digest in physical_sources.items():
        assert base_meta['sources'].get(path) == digest, path
        assert sha(ROOT/path) == digest, path
    assert meta['meta'] == base_meta['meta']
    assert meta['packages'] == base_meta['packages'] and meta['python'] == base_meta['python']
    assert meta['config'] == base_meta['config'] and meta['weights'] == base_meta['weights']
    names = meta['meta']['observation_field_names']
    indices = [i for i,n in enumerate(names) if 'outside_air_temperature' in n or n.startswith(('hod_','dow_')) or n in ('comfort_mode_now','comfort_mode_soon','num_occupants')]
    with np.load(baseline_folder/'trajectory.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(obs[:,indices], z['observations'][:len(obs),indices])
        reward = z['reward'][:len(obs)-1]
    weights = base_meta['weights']
    comfort_weight = weights['productivity_weight'] / sum(weights.values())
    return float(-reward[:,0].mean()), float(reward[:,1].mean()*comfort_weight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aligned-root', type=Path,
                        default=ROOT/'results/v24-aligned-band-detached-20261210')
    parser.add_argument('--report-root', type=Path,
                        default=ROOT/'experiments/evidence/v25-detached-20261210')
    args = parser.parse_args()
    aligned_protocol = read(ROOT/'experiments/evidence/v24-aligned-band-20261209/full_protocol.json')
    aligned_root = args.aligned_root.resolve()
    report_root = args.report_root.resolve()
    missing, rows = [], []
    for b,w in aligned_protocol['train_pairs']:
        folder = aligned_root/f'full-{b}-{w}'
        if not (folder/'summary.json').exists():
            missing.append(str(folder.relative_to(ROOT)))
            continue
        s,m,o,r = episode(folder, aligned_protocol['options'], 8640)
        baseline, comfort = compare_inputs(m,o,ROOT/'results/vacancy-thermal-20261208'/f'full-{b}-{w}')
        rows.append({'pair':[b,w], 'baseline_score':baseline, 'candidate_score':s['score'],
                     'relative_reduction':1-s['score']/baseline,'comfort_delta':s['comfort_loss']-comfort,
                     'trajectory_sha256':s['trajectory_sha256']})
    if not missing:
        gain = 1-sum(r['candidate_score'] for r in rows)/sum(r['baseline_score'] for r in rows)
        g = aligned_protocol['gate']
        passed = bool(gain>=g['minimum_mean_score_reduction'] and all(
            r['relative_reduction']>=-g['maximum_pair_relative_regression'] and r['comfort_delta']<=g['maximum_absolute_comfort_increase'] for r in rows))
        write(report_root/'aligned_train_assessment.json', {'rows':rows,'mean_score_reduction':gain,'passes_gate':passed,'not_public_qualification':True})
    predictive_folder = ROOT/'results/v25-predictive-storage-detached-20261210/screen-phoenix5'
    aligned_reference = aligned_root/'full-building_train_1-phoenix_5'
    if (predictive_folder/'summary.json').exists() and (aligned_reference/'summary.json').exists():
        p = read(ROOT/'experiments/evidence/v25-predictive-storage-20261210/screen_protocol.json')
        s,m,o,r = episode(predictive_folder,p['options'],p['steps'])
        base, comfort = compare_inputs(m,o,ROOT/'results/vacancy-thermal-20261208/full-building_train_1-phoenix_5')
        _,_,_,aligned_r = episode(aligned_reference,aligned_protocol['options'],8640)
        aligned_score = float(-aligned_r[:p['steps'],0].mean())
        v22_gain, aligned_gain = 1-s['score']/base, 1-s['score']/aligned_score
        g = p['gate']
        passed = bool(v22_gain>=g['minimum_score_reduction_vs_v22'] and aligned_gain>=g['minimum_score_reduction_vs_aligned']
            and s['comfort_loss']-comfort<=g['maximum_absolute_comfort_increase'] and s['nonbaseline_plans']>=g['minimum_nonbaseline_choices']
            and s['planning_first_action_checks']==s['planning_calls'])
        write(report_root/'predictive_screen_assessment.json',{'baseline_v22_score':base,'aligned_score':aligned_score,'predictive_score':s['score'],
            'relative_reduction_vs_v22':v22_gain,'relative_reduction_vs_aligned':aligned_gain,'comfort_delta':s['comfort_loss']-comfort,
            'planning_calls':s['planning_calls'],'nonbaseline_plans':s['nonbaseline_plans'],'policy_cpu_s':s['policy_cpu_s'],
            'passes_gate':passed,'not_public_qualification':True,'trajectory_sha256':s['trajectory_sha256']})
    else:
        missing.append('predictive episode and/or full aligned Phoenix reference')
    write(report_root/'assessment_status.json',{'pending':missing,'verified_completed_aligned_rows':len(rows)})
    print(json.dumps({'pending':missing,'verified_aligned_rows':len(rows)}))


if __name__ == '__main__':
    main()
