"""Reconstruct the paired 18-day losses and terminal temperature differences."""
import numpy as np
from assess_predictive_trials import ROOT, read, write, sha, episode, assert_reward_reconstruction

D = ROOT / 'experiments/evidence/v56-attended-repayment-20261211'
FLOOR = ROOT / 'experiments/evidence/v54-timed-vacant-floor-20261211'


def main():
    protocol = read(D / 'protocol.json')
    parent = read(ROOT / read(FLOOR / 'protocol.json')['parent'])
    location = ROOT / 'results/v32-joint-without-pressure-20261210' / protocol['profile']
    n = protocol['known_prefix']
    steps = protocol['steps']
    _, meta, joint_obs, joint_reward = episode(location, parent['options'], n)
    reference = ROOT / parent['reference_roots']['v22'] / ('full-' + meta['building'] + '-' + meta['weather'])
    _, _, _, v22 = episode(reference, read(reference / 'summary.json')['options'], 8640)
    w = np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
    w /= w.sum()
    assert sha(FLOOR / 'fairbanks_1.npz') == read(FLOOR / 'fairbanks_1.json')['sha256']
    with np.load(FLOOR / 'fairbanks_1.npz') as z:
        floor_obs, floor_reward = z['observations'], z['reward']
    arms = {}
    for arm, obs, reward in [('joint',joint_obs,joint_reward), ('timed',floor_obs,floor_reward)]:
        receipt = read(D / (arm + '.json'))
        path = D / (arm + '.npz')
        assert sha(path) == receipt['raw_sha256']
        with np.load(path) as z:
            np.testing.assert_array_equal(obs[-1], z['observations'][0])
            r = np.concatenate((reward, z['reward']))
            assert r.shape == (steps,4)
            assert_reward_reconstruction(r,w)
            np.testing.assert_allclose(r[:,1:].mean(0)*w,receipt['components'],rtol=0,atol=1.e-13)
            np.testing.assert_equal(-r[:,0].mean(),receipt['score'])
            np.testing.assert_equal(-r[n:,0].mean(),receipt['extension_score'])
            np.testing.assert_equal(-v22[:steps,0].mean(),receipt['v22_score'])
            idx = z['temperature_indices']
            arms[arm] = r,z['occupancy'],np.concatenate((obs[:,idx],z['observations'][1:,idx])),z['room_std']
    joint,count,temperature,std = arms['joint']
    timed,other,end,scale = arms['timed']
    np.testing.assert_array_equal(std,scale)
    np.testing.assert_array_equal(count,other)
    mode = joint_obs[:,meta['meta']['observation_field_names'].index('comfort_mode_now')]>.5
    assert mode[n] and not mode[n-1]
    delta = (end.astype(float)-temperature.astype(float))*std
    def describe(a,b):
        r,s = joint[a:b],timed[a:b]
        return dict(steps=b-a,absolute_loss_delta=float((r[:,0]-s[:,0]).mean()),
                    relative_gain=float(1-s[:,0].mean()/r[:,0].mean()),
                    weighted_component_deltas=((s[:,1:]-r[:,1:]).mean(0)*w).tolist())
    days = []
    for a in range(0,steps,288):
        occupied = np.flatnonzero(count[a:a+288]>0)
        days.append(dict(start=a,attended_steps=len(occupied),first_attended=int(a+occupied[0]) if len(occupied) else None,
                         peak_occupancy=float(count[a:a+288].max()), **describe(a,a+288)))
    assert all(row['attended_steps']>0 for row in days[-2:])
    result = dict(whole=describe(0,steps),prefix=describe(0,n),extension=describe(n,steps),
                  joint_score=float(-joint[:,0].mean()),timed_score=float(-timed[:,0].mean()),
                  v22_score=float(-v22[:steps,0].mean()),gain_timed_vs_v22=float(1-timed[:,0].mean()/v22[:steps,0].mean()),
                  daily=days,terminal_room_difference_k=dict(min=float(delta[-1].min()),median=float(np.median(delta[-1])),
                        max=float(delta[-1].max()),rms=float(np.sqrt(np.mean(delta[-1]**2)))),
                  scope='One known cold case, posthoc repayment diagnostic.')
    write(D/'report.json',result)
    print(result['whole'],result['extension'],result['gain_timed_vs_v22'])


if __name__ == '__main__':
    main()
