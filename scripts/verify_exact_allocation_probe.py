#!/usr/bin/env python3
"""Independent artifact/reward/selection verification of the privileged probe."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from assess_predictive_trials import read, write, sha, assert_reward_reconstruction
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


def main():
    directory = ROOT/'experiments/evidence/v30-exact-allocation-headroom-20261210'
    protocol, report = read(directory/'protocol.json'), read(directory/'report.json')
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    reference = ROOT/protocol['reference_profile']
    summary, meta = read(reference/'summary.json'), read(reference/'metadata.json')
    assert sha(reference/'metadata.json') == summary['metadata_sha256']
    assert sha(reference/'trajectory.npz') == summary['trajectory_sha256']
    assert all(sha(ROOT/p) == h for p, h in meta['sources'].items())
    with np.load(reference/'trajectory.npz', allow_pickle=False) as z:
        obs, baseline_rewards = z['observations'], z['reward']
    p = AlignedBandPolicy(meta['meta'], None, meta['config'], **protocol['options'])
    indices = [p.comfort_now_idx, p.comfort_soon_idx, p.occupancy_index, p.hod_sin_idx,
               p.hod_cos_idx, p.dow_sin_idx, p.dow_cos_idx]
    indices += [ctrl['oat_idx'] for ctrl in p.ahu_controllers]
    indices += [zone[k] for zone in p.zones for k in ('lo_idx', 'hi_idx') if zone[k] is not None]
    weights = np.array([meta['weights'][key] for key in
                       ('productivity_weight', 'energy_cost_weight', 'carbon_emission_weight')])
    weights /= weights.sum()
    rows, prediction_errors = [], []
    assert [r['step'] for r in report['rows']] == protocol['sample_steps']
    for row in report['rows']:
        step = row['step']
        base_loss = -float(baseline_rewards[step, 0])
        base_comfort = float(baseline_rewards[step, 1]*weights[0])
        assert row['baseline_loss'] == base_loss
        np.testing.assert_array_equal(row['baseline_component_losses'], baseline_rewards[step, 1:]*weights)
        allowed, baseline = [base_loss], []
        for scale in protocol['gain_scales']:
            folder = ROOT/protocol['result_root']/f'step-{step}-gain-{scale:g}'
            s = read(folder/'summary.json')
            assert sha(folder/'trajectory.npz') == s['trajectory_sha256']
            with np.load(folder/'trajectory.npz', allow_pickle=False) as z:
                a, d, reward, observations = z['actions'], z['discrete'], z['reward'], z['observations']
                assert a.shape == (1, p.n_continuous) and d.shape == (1, p.n_discrete)
                assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1.
                assert np.isin(d, [0, 1]).all() and reward.shape == (1, 4)
                np.testing.assert_array_equal(observations[0], obs[step])
                np.testing.assert_array_equal(observations[1, indices], obs[step+1, indices])
                assert_reward_reconstruction(reward, weights)
                assert s['loss'] == -float(reward[0, 0])
                components = reward[0, 1:]*weights
                np.testing.assert_array_equal(s['component_losses'], components)
                if components[0] <= base_comfort+1e-12: allowed.append(s['loss'])
                g, supply, coil = p._physical({'continuous_action': a[0], 'discrete_action': d[0]},
                                              observations[0], z['true_start_k'])
                b = np.clip(z['effective_b_k_per_w']*scale, .00003, .003)
                forecast = (z['no_hvac_end_k']+b*(coil+g*supply))/(1.+b*g)
                prediction_errors.extend((forecast-z['true_end_k']).tolist())
                baseline.append({'gain_scale': scale, 'actual_loss': s['loss'],
                                 'comfort_loss': float(components[0]), 'mass_delta_k': s['end_mass_mean_k_delta']})
            reported = next(b for b in row['branches'] if b['gain_scale'] == scale)
            assert reported == s
        best = min(allowed)
        assert row['best_comfort_nonregressing_oracle_loss'] == best
        rows.append({'step': step, 'comfortable': bool(obs[step, p.comfort_now_idx] > .5),
                     'occupants_positive': bool(obs[step, p.occupancy_index]*p.occupancy_std+p.occupancy_mean > 1e-8),
                     'baseline_loss': base_loss, 'best_allowed_loss': best,
                     'local_reduction': 1.-best/max(base_loss, 1e-12), 'variants': baseline})
    gain = 1.-sum(r['best_allowed_loss'] for r in rows)/sum(r['baseline_loss'] for r in rows)
    assert gain == report['sampled_actual_oracle_reduction']
    assert report['passes_research_headroom_gate'] == (gain >= protocol['minimum_sampled_headroom'])
    phases = {}
    for comfortable in (False, True):
        selected = [r for r in rows if r['comfortable'] == comfortable]
        phases['comfort' if comfortable else 'off_hours'] = {
            'samples': len(selected), 'baseline_loss_sum': sum(r['baseline_loss'] for r in selected),
            'best_loss_sum': sum(r['best_allowed_loss'] for r in selected)}
    write(directory/'independent_verification.json', {
        'all60_branches_raw_sources_actions_exogenous_reward_verified': True,
        'all20_baseline_rows_exact_to_reference': True, 'all_oracle_choices_reconstructed': True,
        'sampled_actual_oracle_reduction': gain, 'phases': phases,
        'local_reduced_model_prediction_rmse_k': float(np.sqrt(np.mean(np.square(prediction_errors)))),
        'local_reduced_model_absolute_error_p95_k': float(np.quantile(np.abs(prediction_errors), .95)),
        'passes_research_headroom_gate': report['passes_research_headroom_gate'],
        'rows': rows, 'scope': '20matched single-step origins; privileged inputs, unequal terminal storage, no full-month/deployable/global-bound claim.',
        'public_target_verified': False, 'submission_exported': False})
    print({'sampled_oracle_gain': gain, 'phases': phases,
           'passes_research_headroom_gate': report['passes_research_headroom_gate']})


if __name__ == '__main__':
    main()
