"""Evaluate a strictly historical building-level arrival-delay rule on V32."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
from collections import deque
import numpy as np
from assess_predictive_trials import ROOT, read, write, sha, episode

D = ROOT/'experiments/evidence/v46-arrival-timing-20261211'


def sessions(mask):
    edges = np.diff(mask.astype(int))
    ends = np.flatnonzero(edges == -1) + 1
    for start in np.flatnonzero(edges == 1) + 1:
        following = ends[ends > start]
        if following.size:
            yield int(start), int(following[0])


def main():
    pr = read(D/'protocol.json')
    source = read(ROOT/pr['source_protocol'])
    rows = []
    for b, w in source['pairs']:
        loc = ROOT/'results/v32-joint-without-pressure-20261210'/f'screen-{b}-{w}'
        summary, meta, obs, reward = episode(loc, source['options'], source['steps'])
        names = meta['meta']['observation_field_names']
        count = obs[:-1,names.index('num_occupants')]
        assert np.min(count)>=0 and np.max(count)>0
        mask = obs[:-1,names.index('comfort_mode_now')] > .5
        loss = -reward[:,0]
        weights = np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
        weights /= weights.sum()
        ec = reward[:,2:] @ weights[1:]
        true_count = None
        audit = ROOT/'results/v23-audit-20261209'/f'full-{w}'
        if audit.exists():
            audit_summary = read(audit/'summary.json')
            assert sha(audit/'diagnostics.npz') == audit_summary['diagnostics_sha256']
            audit_meta = read(audit/'metadata.json')
            assert sha(audit/'metadata.json') == audit_summary['metadata_sha256']
            reference = ROOT/audit_meta['reference_profile']
            reference_meta = read(reference/'metadata.json')
            assert (reference_meta['building'], reference_meta['weather'], reference_meta['seed']) == (b,w,source['seed'])
            assert sha(reference/'trajectory.npz') == audit_meta['reference_trajectory_sha256']
            with np.load(reference/'trajectory.npz', allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw['observations'][:len(count),names.index('num_occupants')],count)
            with np.load(audit/'diagnostics.npz', allow_pickle=False) as data:
                true_count = data['zone_occupancy'][:len(count)].sum(axis=1)
            assert len(true_count)==len(count)
        history = deque(maxlen=pr['prior_sessions'])
        events = []
        for start,end in sessions(mask):
            planned = 0
            if len(history) == history.maxlen:
                gap = min(history) - pr['guard_steps']
                if gap >= pr['minimum_delay_steps']:
                    planned = min(gap, pr['maximum_delay_steps'])
            arrivals = np.flatnonzero(count[start:end] > 0)
            delay = int(arrivals[0]) if len(arrivals) else None
            item = dict(start=start,end=end,history=list(history),planned=planned,first_positive=delay,
                        early_sensor=bool((count[start:start+planned]>0).any()),
                        early_reward_count=None if true_count is None else bool((true_count[start:start+planned]>0).any()),
                        preceding_energy_carbon=float(ec[max(0,start-planned):start].sum()),
                        opening_energy_carbon=float(ec[start:start+planned].sum()))
            events.append(item)
            if delay is not None:
                history.append(delay)
        rows.append(dict(building=b,weather=w,events=events,loss_sum=float(loss.sum()),reference_sha256=summary['trajectory_sha256']))
    eligible = sum(sum(e['planned']>0 and e['first_positive'] is not None for e in r['events'])>=2 for r in rows)
    gross = sum(e['preceding_energy_carbon'] for r in rows for e in r['events']) / sum(r['loss_sum'] for r in rows)
    violations = sum(bool(e['early_sensor'] or e['early_reward_count']) for r in rows for e in r['events'])
    write(D/'report.json',dict(rows=rows,eligible_pairs=eligible,early_sessions=violations,gross_fraction=gross,
          passes=bool(eligible>=2 and violations==0 and gross>=.01)))
    for r in rows:
        print(r['weather'], [e['first_positive'] for e in r['events']], [e['planned'] for e in r['events']])
    print(eligible, gross, violations)


if __name__=='__main__':
    main()
