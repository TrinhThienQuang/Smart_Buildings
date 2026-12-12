#!/usr/bin/env python3
"""Causal reference replay, comparing one-step allocations without a rollout.

The reference policy must reproduce every saved action. The experimental
allocator shares that policy's already fitted parameters only for evaluation;
its alternative commands never enter the reference observer's history.
Proxy improvements are not actual reward savings or a deployable bound.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import inspect
import numpy as np
from assess_predictive_trials import read, write, episode, sha
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
from smart_buildings.learning.pressure_frontier_policy import PressureFrontierPolicy


def main():
    directory = ROOT/'experiments/evidence/v30-pressure-frontier-20261210'
    protocol = read(directory/'replay_protocol.json')
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    rows = []
    for building, weather in protocol['pairs']:
        folder = ROOT/protocol['reference_root']/f'full-{building}-{weather}'
        summary, meta, observations, _ = episode(folder, protocol['base_options'], 8640)
        with np.load(folder/'trajectory.npz', allow_pickle=False) as z:
            actions, discrete = z['actions'], z['discrete']
        baseline = AlignedBandPolicy(meta['meta'], None, meta['config'], **protocol['base_options'])
        candidate = PressureFrontierPolicy(meta['meta'], None, meta['config'], **protocol['base_options'])
        totals = dict(baseline_proxy=0., candidate_proxy=0., allocations=0, changed=0,
                      occupied_baseline_proxy=0., occupied_candidate_proxy=0.,
                      old_pa_sum=0., new_pa_sum=0., constrained_zone_steps=0,
                      predicted_added_violation_k_sum=0.)
        allocate = baseline._allocate
        def trace(ctrl, inds, now, free, lower, upper, tw, oat):
            old = allocate(ctrl, inds, now, free, lower, upper, tw, oat)
            candidate.theta = baseline.theta
            new = candidate._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
            b = baseline.theta[inds, 1]/1000.
            oc, op = candidate._physical_solution(old, b, now, free, lower, upper, tw, oat)
            nc, npred = candidate._physical_solution(new, b, now, free, lower, upper, tw, oat)
            assert nc <= oc+1e-9
            totals['baseline_proxy'] += oc
            totals['candidate_proxy'] += nc
            totals['allocations'] += 1
            if comfortable:
                totals['occupied_baseline_proxy'] += oc
                totals['occupied_candidate_proxy'] += nc
            changed = (old is None) != (new is None) or (old is not None and new is not None
                       and not all(np.array_equal(x, y) for x, y in zip(old[:5], new[:5])))
            totals['changed'] += int(changed)
            if changed:
                totals['old_pa_sum'] += old[1] if old is not None else 0.
                totals['new_pa_sum'] += new[1] if new is not None else 0.
                ov = np.maximum(lower-op, 0.)+np.maximum(op-upper, 0.)
                nv = np.maximum(lower-npred, 0.)+np.maximum(npred-upper, 0.)
                totals['constrained_zone_steps'] += int(np.sum(nv > ov+1e-6))
                totals['predicted_added_violation_k_sum'] += float(np.maximum(nv-ov, 0.).sum())
            return old
        baseline._allocate = trace
        for i, obs in enumerate(observations[:-1]):
            comfortable = bool(obs[baseline.comfort_now_idx] > .5)
            action = baseline.get_action(obs)
            assert np.array_equal(action['continuous_action'], actions[i]), ('action', i)
            assert np.array_equal(action['discrete_action'], discrete[i]), ('discrete', i)
        totals.update(pair=[building, weather], reference_score=summary['score'],
                      all8640_reference_actions_exact=True,
                      reference_trajectory_sha256=summary['trajectory_sha256'])
        totals['proxy_reduction'] = 1.-totals['candidate_proxy']/max(totals['baseline_proxy'], 1e-12)
        rows.append(totals)
        print(totals, flush=True)
        write(directory/'replay_progress.json', {'rows': rows, 'pid': os.getpid()})
    proxy_gain = 1.-sum(r['candidate_proxy'] for r in rows)/sum(r['baseline_proxy'] for r in rows)
    gate = protocol['proxy_screen_gate']
    passed = proxy_gain >= gate['minimum_panel_proxy_reduction'] and sum(r['changed'] for r in rows) >= gate['minimum_changed_allocations']
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    write(directory/'replay_report.json', {'rows': rows, 'panel_proxy_reduction': proxy_gain,
          'passes_proxy_screen': bool(passed), 'actual_reward_improvement_proven': False,
          'public_target_verified': False, 'submission_exported': False})


if __name__ == '__main__':
    main()
