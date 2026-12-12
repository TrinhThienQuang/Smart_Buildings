#!/usr/bin/env python3
"""Explain reference energy by causal phase and compare proxy cost units.

The uniform-room comfort slope is an analytical comparison, not observed
per-room occupancy. Audit-only physical/label data never reaches a policy.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import inspect
import numpy as np
from assess_predictive_trials import read, write, sha, episode
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy


def main():
    directory = ROOT/'experiments/evidence/v34-allocation-objective-20261210'
    directory.mkdir(exist_ok=False)
    rows = []
    sources = {str(Path(inspect.getsourcefile(c)).resolve().relative_to(ROOT)):
               sha(Path(inspect.getsourcefile(c))) for c in VacancyAwareThermalPolicy.__mro__ if c is not object}
    for path in [Path(__file__), ROOT/'scripts/assess_predictive_trials.py']:
        sources[str(path.relative_to(ROOT))] = sha(path)
    for weather in ('fairbanks_1', 'phoenix_5'):
        folder = ROOT/'results/v23-audit-20261209'/f'full-{weather}'
        am, sm = read(folder/'metadata.json'), read(folder/'summary.json')
        assert sha(folder/'metadata.json') == sm['metadata_sha256']
        assert sha(folder/'diagnostics.npz') == sm['diagnostics_sha256']
        assert sm['exact_observations_actions_rewards'] and sm['steps'] == 8640
        assert all(sha(ROOT/f) == h for f, h in am['sources'].items())
        ref = ROOT/am['reference_profile']
        rs = read(ref/'summary.json')
        rs, meta, obs, reward = episode(ref, rs['options'], 8640)
        assert rs['trajectory_sha256'] == am['reference_trajectory_sha256']
        p = VacancyAwareThermalPolicy(meta['meta'], None, meta['config'], **meta['options'])
        with np.load(folder/'diagnostics.npz', allow_pickle=False) as z:
            loss, power, heat = z['loss_components'], z['actual_power_w'], z['heat_balance']
        np.testing.assert_allclose(loss.sum(1), -reward[:, 0], atol=2e-6, rtol=0.)
        electric = power[:, :3].sum(1)
        ec = np.divide(loss[:, 1:4].sum(1), electric, out=np.zeros(8640), where=electric>0.)
        gc = np.divide(loss[:, 4], heat[:, 0], out=np.zeros(8640), where=heat[:, 0]>0.)
        wp = meta['weights']['productivity_weight']/sum(meta['weights'].values())
        rm = am['reward_metadata']
        productivity_scale = rm['max_productivity_personhour_usd']/(rm['max_productivity_personhour_usd']-rm['min_productivity_personhour_usd'])
        slope = wp*productivity_scale/(rm['productivity_deviation_ref']*len(p.zones))
        occupied = (obs[:-1, p.occupancy_index]*p.occupancy_std+p.occupancy_mean)>1e-8
        comfort = obs[:-1, p.comfort_now_idx]>.5
        soon = obs[:-1, p.comfort_soon_idx]>.5
        phase = []
        for name, mask in [('comfort_positive_observed_count', comfort&occupied),
                           ('comfort_zero_observed_count', comfort&~occupied),
                           ('outside_comfort_one_hour_soon_flag', ~comfort&soon),
                           ('outside_comfort_no_soon_flag', ~comfort&~soon)]:
            phase.append({'name': name, 'steps': int(mask.sum()),
                          'fraction_of_total_score': float(loss[mask].sum()/loss.sum()),
                          'weighted_component_mean_over_full_episode': (loss[mask].sum(0)/8640).tolist()})
        rows.append({'pair': [meta['building'], meta['weather']], 'n_rooms': len(p.zones),
                     'uniform_occupancy_assumption_small_deviation_comfort_slope': slope,
                     'proxy_electricity_coefficient_scaled_by_that_slope': slope/6000.,
                     'proxy_coil_coefficient_scaled_by_that_slope': slope/10000.,
                     'actual_electricity_reward_coefficient_min_median_max': np.quantile(ec[ec>0.], [0., .5, 1.]).tolist(),
                     'actual_gas_reward_coefficient_min_median_max': np.quantile(gc[gc>0.], [0., .5, 1.]).tolist() if (gc>0.).any() else None,
                     'phases': phase, 'reference_trajectory_sha256': rs['trajectory_sha256'],
                     'audit_diagnostics_sha256': sm['diagnostics_sha256']})
    assert all(sha(ROOT/p) == h for p, h in sources.items())
    write(directory/'report.json', {'scope': __doc__, 'sources': sources, 'rows': rows,
          'component_order': ['comfort', 'fan', 'compressor', 'water_pump', 'coil_draw', 'tank_standing_loss', 'tank_storage_change'],
          'phase_definition_limit': 'Only one-hour comfort_soon flag is counted as soon. Earlier three-hour preparation belongs to no_soon; this is not a causal operating-phase attribution. Zero observed count does not prove zero contemporaneous reward occupancy because sensors/reward use different times.',
          'proxy_limit': 'Nominal linear slope assumes uniform unknown per-room occupancy. Actual comfort is occupancy weighted and nonlinear for deviations beyond5K. COP3 versus actual3.5 and altered large-deviation shape have already been tested or diagnosed; this audit is not a new policy.',
          'no_simulator_reward_policy_or_notebook_changed': True, 'actual_reward_gain_proven': False,
          'public_target_verified': False})
    print(directory/'report.json')


if __name__ == '__main__':
    main()
