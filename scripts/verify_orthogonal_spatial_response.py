"""Check V45 saved simulator trajectories, device forcing rank and recursive forecasts."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import numpy as np
from assess_predictive_trials import ROOT, read, write, sha
from validate_endogenous_difference_branch import DeviceChannels
from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy


def ridge_rollout(train, test_commands, full):
    outputs = []
    for zone in range(39):
        cols = list(range(78)) if full else [zone, zone + 39]
        records, targets = [], []
        for x, y in train:
            lags = np.pad(y[:, zone], (2, 0))
            records.extend(np.column_stack((lags[1:-1], lags[:-2], x[:, cols])))
            targets.extend(y[:, zone])
        a = np.asarray(records)
        scale = np.sqrt(np.mean(a*a, axis=0))
        scale[scale == 0] = 1
        left = np.vstack((a / scale, np.eye(len(scale)) * np.sqrt(.001 * len(a))))
        right = np.r_[targets, np.zeros(len(scale))]
        coeff = np.linalg.lstsq(left, right, rcond=None)[0] / scale
        result = [0., 0.]
        for u in test_commands:
            result.append(coeff[0]*result[-1] + coeff[1]*result[-2] + np.dot(coeff[2:], u[cols]))
        outputs.append(result[2:])
    return np.column_stack(outputs)


def main():
    d = ROOT / 'experiments/evidence/v45-orthogonal-spatial-20261211'
    pr, report = read(d/'protocol.json'), read(d/'report.json')
    assert all(sha(ROOT/k) == v for k,v in read(d/'manifest.json').items())
    parent = read(ROOT/pr['parent'])
    ref = ROOT/parent['reference_profile']
    meta = read(ref/'metadata.json')
    scenario = ROOT/'smart_buildings/training_scenarios'/meta['building']/meta['weather']/'config.gin'
    env = load_hybrid_environment(scenario)
    env.metrics_path = None
    env.reset(seed=pr['seed'])
    p = AlignedBandPolicy(create_building_meta_data(env,scenario.parent), env.action_spec(), meta['config'], **parent['options'])
    devices = DeviceChannels(env, p)
    columns = list(p.valve_indices) + [z['damper_idx'] for z in p.zones]
    assert len(set(columns)) == 78
    n, horizon = pr['pulse_steps'], pr['pulse_steps']+pr['tail_steps']
    train, audit = [], {}
    forecast = None
    with np.load(ref/'trajectory.npz', allow_pickle=False) as reference:
        initial_obs = reference['observations']
    for index, row in report['rows'].items():
        origin = int(index)
        folder = d/f'origin-{origin}'
        assert all(sha(folder/k) == v for k,v in row['sha256'].items())
        inputs, heats, outputs = [], [], []
        for name in ('baseline', 'excited'):
            with np.load(folder/f'{name}.npz', allow_pickle=False) as data:
                obs, a, switches = data['observations'], data['actions'], data['discrete']
            assert len(obs) == horizon + 3 and len(a) == horizon + 2
            assert np.all(switches==1) and np.all(abs(a)<=1)
            np.testing.assert_array_equal(obs[0], initial_obs[origin])
            temps = obs[:,p.t_indices].astype(float)*p._zone_std + p._zone_mean
            inputs.append(a[:horizon].astype(float))
            outputs.append(temps[2:horizon+2])
            q = []
            for j in range(horizon):
                action = dict(continuous_action=a[j], discrete_action=switches[j])
                coil, g, sat, _ = devices.evaluate(origin+j, action, temps[j+1], float(obs[j,p.tw_idx]))
                q.append(np.r_[coil, g*(sat-temps[j+2])])
            heats.append(np.stack(q))
        diff = inputs[1]-inputs[0]
        assert (diff[:, np.setdiff1d(np.arange(diff.shape[1]),columns)] == 0).all()
        x, y, q = diff[:, columns], outputs[1]-outputs[0], heats[1]-heats[0]
        assert (x[n:] == 0).all()
        np.testing.assert_array_equal(np.sign(x[:n]).T@np.sign(x[:n]), n*np.eye(78))
        with np.load(folder/'response.npz', allow_pickle=False) as response:
            np.testing.assert_array_equal(x,response['command_delta'])
            np.testing.assert_array_equal(y,response['room_delta_k'])
            max_delta = float(abs(q-response['heat_delta_w']).max())
        norms = np.linalg.norm(q[:n], axis=0)
        sv = np.linalg.svd(q[:n]/np.where(norms>0,norms,1),compute_uv=False)
        rank = int((sv>=sv[0]*.001).sum())
        audit[origin] = dict(device_rank=rank, device_ratio=float(sv[-1]/sv[0]),
                             device_vs_canonical_delta_max_w=max_delta)
        assert rank == row['forcing']['rank']
        if origin in pr['fit_origins']:
            train.append((x, y))
        elif report['forecast'] is not None:
            forecast = {}
            with np.load(d/'test_predictions.npz', allow_pickle=False) as saved:
                for key in ('own','spatial'):
                    pred = ridge_rollout(train, x, key=='spatial')
                    np.testing.assert_allclose(pred, saved[key+'_predicted_k'], rtol=1e-9,atol=1e-9)
                    e = abs(pred-y)
                    metrics = [np.sqrt(np.mean(e**2)), np.quantile(e,.95), np.quantile(e,.95,axis=0).max()]
                    np.testing.assert_allclose(metrics,[report['forecast'][key][k] for k in ('rmse_k','p95_k','worst_room_p95_k')])
                    forecast[key] = dict(pulse_rmse=float(np.sqrt((e[:n]**2).mean())),
                                         tail_rmse=float(np.sqrt((e[n:]**2).mean())))
            metrics = report['forecast']
            gate = pr['forecast_gate']
            gain = 1 - metrics['spatial']['rmse_k'] / metrics['own']['rmse_k']
            coverage = float((np.max(abs(y),axis=0)>.1).mean())
            assert coverage == metrics['coverage'] and np.isclose(gain, metrics['relative_gain'])
            passes = (gain>=gate['minimum_relative_rmse_reduction_vs_own'] and coverage>=gate['minimum_fraction_rooms_with_peak_over_0_10_k']
                      and metrics['spatial']['rmse_k']<=gate['maximum_rmse_k'] and metrics['spatial']['p95_k']<=gate['maximum_absolute_p95_k']
                      and metrics['spatial']['worst_room_p95_k']<=gate['maximum_worst_room_p95_k'])
            assert passes == metrics['passes']
    write(d/'verification.json',dict(device_audit=audit, independent_forecast=forecast, input_hashes_checked=True,
          distinct_control_test_not_yet_performed=True))
    print(audit, forecast, flush=True)


if __name__=='__main__':
    main()
