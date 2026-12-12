#!/usr/bin/env python3
"""Causal free-air purge opportunity budget, not a rollout or savings bound.

Only observed room/outdoor temperatures, total occupancy, schedule and past
weather select opportunities. Privileged audit energy coefficients weight an
offline, deliberately optimistic displacement calculation, never a command.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import numpy as np
from assess_predictive_trials import read, write, sha, episode
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy


def opportunities(temperatures, outside, count, comfortable, ahu_running, lo, hi):
    """All selections for t depend on <=t inputs, with 24h weather maturity."""
    n = len(outside)
    selected = np.zeros(n, dtype=bool)
    net_watts = np.zeros(n)
    fan_watts = np.zeros(n)
    room_calls = np.zeros(n, dtype=int)
    for t in range(287, n):
        if (comfortable[t] or abs(count[t]) >= 1e-8 or ahu_running[t]
                or max(outside[t-287:t+1]) <= hi+3.
                or not lo+.5 <= outside[t] <= 305.):
            continue
        hot = (temperatures[t] > hi+.5) & (temperatures[t] > outside[t]+1.)
        if not hot.any():
            continue
        # 200Pa, pure outside air,305K supply: with OAT<=305 no compressor.
        flow = 2.*np.sqrt(.1)*np.where(hot, 1., .1)
        if flow.sum() > 20.: flow *= 20./flow.sum()
        net = float(np.dot(1206.*flow, temperatures[t]-outside[t]))
        fan = float(flow.sum()*200.*2./.9)
        if net/3.5 <= fan:
            continue
        selected[t] = True
        net_watts[t] = net
        fan_watts[t] = fan
        room_calls[t] = int(hot.sum())
    return selected, net_watts, fan_watts, room_calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, required=True)
    directory = parser.parse_args().directory
    protocol = read(directory/'protocol.json')
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    assert not (directory/'report.json').exists()
    rows = []
    for audit_path in protocol['audits']:
        folder = ROOT/audit_path
        audit, summary = read(folder/'metadata.json'), read(folder/'summary.json')
        assert sha(folder/'metadata.json') == summary['metadata_sha256']
        assert sha(folder/'diagnostics.npz') == summary['diagnostics_sha256']
        assert summary['exact_observations_actions_rewards'] and summary['steps'] == 8640
        assert all(sha(ROOT/f) == h for f, h in audit['sources'].items())
        reference = ROOT/audit['reference_profile']
        rs = read(reference/'summary.json')
        rs, meta, obs, _ = episode(reference, rs['options'], 8640)
        assert rs['trajectory_sha256'] == audit['reference_trajectory_sha256']
        p = VacancyAwareThermalPolicy(meta['meta'], None, meta['config'], **meta['options'])
        with np.load(reference/'trajectory.npz', allow_pickle=False) as raw:
            discrete = raw['discrete']
        with np.load(folder/'diagnostics.npz', allow_pickle=False) as diagnostic:
            loss = diagnostic['loss_components']
            power = diagnostic['actual_power_w']
        electric = power[:, :3].sum(1)
        coefficient = np.divide(loss[:, 1:4].sum(1), electric, out=np.zeros(8640), where=electric>0.)
        # When the reference has zero electrical load, its physical-price
        # coefficient is unidentified by division. Use the largest measured
        # coefficient, deliberately overestimating the opportunity budget.
        coefficient[electric <= 0.] = coefficient.max()
        temperature = obs[:-1, p.t_indices]*p._zone_std+p._zone_mean
        count = obs[:-1, p.occupancy_index]*p.occupancy_std+p.occupancy_mean
        lo, hi = map(float, p.comfort_temp_window)
        group_rows = []
        optimistic = np.zeros(8640)
        for ctrl, inds in zip(p.ahu_controllers, p.groups):
            outside = obs[:-1, ctrl['oat_idx']]
            selection, thermal, fan, room_calls = opportunities(
                temperature[:, inds], outside, count, obs[:-1, p.comfort_now_idx]>.5,
                discrete[:, ctrl['run_discrete_idx']] > 0, lo, hi)
            budget = (thermal/3.5-fan)*coefficient
            optimistic += budget
            group_rows.append({'ahu': ctrl.get('ahu_id', str(ctrl['run_discrete_idx'])),
                'steps': int(selection.sum()), 'hours': float(selection.sum()/12.),
                'days': np.unique(np.flatnonzero(selection)//288).tolist(),
                'room_calls': int(room_calls.sum()),
                'removed_thermal_kwh_gross': float(thermal.sum()/12000.),
                'extra_fan_kwh_gross': float(fan.sum()/12000.),
                'optimistic_score_budget': float(budget.mean())})
        score_budget = float(optimistic.mean())
        rows.append({'pair': [meta['building'], meta['weather']], 'reference_score': rs['score'],
            'groups': group_rows, 'ahu_steps': sum(x['steps'] for x in group_rows),
            'optimistic_score_budget': score_budget,
            'optimistic_fraction_of_reference_score': score_budget/rs['score'],
            'zero_load_price_coefficient_replaced_by_observed_maximum': True,
            'reference_trajectory_sha256': rs['trajectory_sha256'],
            'audit_diagnostics_sha256': summary['diagnostics_sha256']})
    gate = protocol['opportunity_screen']
    passes = any(r['ahu_steps'] >= gate['minimum_ahu_steps']
                 and r['optimistic_fraction_of_reference_score'] >= gate['minimum_pair_budget_fraction']
                 for r in rows)
    assert all(sha(ROOT/p) == h for p, h in protocol['sources'].items())
    write(directory/'report.json', {'scope': __doc__, 'rows': rows,
        'passes_opportunity_screen': bool(passes), 'actual_energy_or_reward_gain_proven': False,
        'not_a_global_or_closed_loop_bound': True, 'all_reference_audits_and_sources_verified': True,
        'submission_exported': False, 'public_target_verified': False})
    print({'passes_opportunity_screen': passes, 'rows': rows}, flush=True)


if __name__ == '__main__':
    main()
