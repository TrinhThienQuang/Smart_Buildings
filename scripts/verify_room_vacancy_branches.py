"""Verify the privileged V50 intervention, source tape and official score components."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
import numpy as np
from assess_predictive_trials import ROOT, read, write, sha, episode, assert_reward_reconstruction
sys.path.insert(0,str(ROOT))
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy

D=ROOT/'experiments/evidence/v50-room-vacancy-branch-20261211'


def main():
    pr=read(D/'protocol.json')
    report=read(D/'report.json')
    assert all(sha(ROOT/f)==h for f,h in read(D/'manifest.json').items())
    n=pr['active_steps']+pr['repayment_steps']
    verified=[]
    for row in report['rows']:
        name=row['name']
        audit=ROOT/'results/v23-audit-20261209'/name
        am=read(audit/'metadata.json')
        assert sha(audit/'diagnostics.npz')==read(audit/'summary.json')['diagnostics_sha256']
        with np.load(audit/'diagnostics.npz') as z:
            counts=z['zone_occupancy']
        ref=ROOT/am['reference_profile']
        _,meta,obs0,reward0=episode(ref,read(ref/'summary.json')['options'],8640)
        assert sha(D/(name+'.npz'))==row['raw_sha256']
        with np.load(D/(name+'.npz')) as raw:
            obs,a,disc,mask,rew=[raw[k] for k in ('observations','actions','discrete','mask','reward')]
        assert len(obs)==n+1 and len(rew)==n and not mask[pr['active_steps']:].any()
        p=VacancyAwareThermalPolicy(meta['meta'],None,meta['config'],**meta['options'])
        original=p._zone_sensor_band
        lookup={z['vav_id']:j for j,z in enumerate(p.zones)}
        def oracle_window(current,zone,lo,hi):
            limits=original(current,zone,lo,hi)
            if flags[lookup[zone['vav_id']]]:
                return limits[0]-2.,limits[1]+2.
            return limits
        p._zone_sensor_band=oracle_window
        for i in range(n):
            flags=np.logical_and.reduce(counts[i:i+12]==0) if (i<pr['active_steps'] and obs[i,p.comfort_now_idx]>.5 and counts[i].sum()>0) else np.zeros(len(p.zones),bool)
            np.testing.assert_array_equal(flags,mask[i])
            cmd=p.get_action(obs[i])
            np.testing.assert_array_equal(cmd['continuous_action'],a[i])
            np.testing.assert_array_equal(cmd['discrete_action'],disc[i])
        w=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);w/=w.sum()
        assert_reward_reconstruction(rew,w)
        deltas=(rew[:,1:].mean(0)-reward0[:n,1:].mean(0))*w
        np.testing.assert_allclose(deltas,row['component_deltas'],atol=1e-12,rtol=0)
        base,score=-reward0[:n,0].mean(),-rew[:,0].mean()
        np.testing.assert_allclose([base,score,1-score/base],[row['base'],row['score'],row['gain']],atol=1e-12,rtol=0)
        assert int(mask.sum())==row['active_calls']
        verified.append(dict(name=name,base=float(base),candidate=float(score),delta_comfort=float(deltas[0]),
                             masked_room_calls=int(mask.sum()),feedback_replay_equal=True,
                             rms_end_sensor_difference_k=float(np.sqrt(np.mean(((obs[-1,p.t_indices]-obs0[n,p.t_indices])*p._zone_std)**2)))))
    g=pr['gate']
    gain=1-sum(r['candidate'] for r in verified)/sum(r['base'] for r in verified)
    passed=(gain>=g['minimum_pooled_reduction'] and all(1-r['candidate']/r['base']>g['minimum_pair_reduction'] and r['delta_comfort']<=g['maximum_absolute_pair_comfort_increase'] and r['masked_room_calls']>=g['minimum_room_calls_each'] for r in verified))
    assert bool(passed)==report['passes']
    write(D/'verification.json',dict(rows=verified,pooled_gain=gain,passed=bool(passed),verifier_sha256=sha(__import__('pathlib').Path(__file__))))
    print('verified',gain,passed,flush=True)


if __name__=='__main__':
    main()
