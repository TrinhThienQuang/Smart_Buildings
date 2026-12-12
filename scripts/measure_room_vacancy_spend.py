"""Attribute historic metered spend to room occupancy intervals for offline diagnosis."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
import numpy as np
from assess_predictive_trials import ROOT,read,write,sha,episode
sys.path.insert(0,str(ROOT))
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy

D=ROOT/'experiments/evidence/v49-room-vacancy-budget-20261211'


def distribute(power,loss):
    total=power.sum(axis=1)
    assert np.max(abs(loss[total<=1e-9]),initial=0)<1e-7
    return power*np.divide(loss,total,out=np.zeros_like(total),where=total>0)[:,None]


def measure(w,pr):
    audit=ROOT/'results/v23-audit-20261209'/('full-'+w)
    sm,am=read(audit/'summary.json'),read(audit/'metadata.json')
    assert sm['exact_observations_actions_rewards'] and sha(audit/'metadata.json')==sm['metadata_sha256']
    assert sha(audit/'diagnostics.npz')==sm['diagnostics_sha256']
    ref=ROOT/am['reference_profile']
    summary,meta,obs,reward=episode(ref,read(ref/'summary.json')['options'],pr['horizon'])
    assert summary['trajectory_sha256']==am['reference_trajectory_sha256']
    p=VacancyAwareThermalPolicy(meta['meta'],None,meta['config'],**meta['options'])
    assert [z['vav_id'].replace('VAV_','room_') for z in p.zones]==am['zone_order']
    with np.load(ref/'trajectory.npz') as raw:
        a,d=raw['actions'].astype(float),raw['discrete']
    with np.load(audit/'diagnostics.npz') as z:
        start,end=z['zone_temperature_start'],z['zone_temperature_end']
        occupancy,loss,meter=z['zone_occupancy'],z['loss_components'],z['actual_power_w']
        actual_coil=z['heat_balance'][:,0]
        np.testing.assert_array_equal(reward,z['reward'])
    fan,cool,coil=np.zeros_like(start),np.zeros_like(start),np.zeros_like(start)
    water=obs[:-1,p.tw_idx].astype(float)
    wp=np.maximum(0.,10*(a[:,p.water_pressure_idx]+1))*d[:,p.water_discrete_idx]
    for ctrl,inds in zip(p.ahu_controllers,p.groups):
        pressure=np.maximum(200.,1000*(a[:,ctrl['pressure_idx']]+1))
        flow=2*np.sqrt(pressure[:,None]/2000)*np.maximum(.1,(a[:,[z['damper_idx'] for z in ctrl['zones']]]+1)/2)
        flow*=np.minimum(1,20/flow.sum(1))[:,None]
        rec=np.clip((a[:,ctrl['recirc_idx']]+1)/2,0,.7)
        ret0=(flow*start[:,inds]).sum(1)/flow.sum(1)
        ret1=(flow*end[:,inds]).sum(1)/flow.sum(1)
        oat=obs[:,ctrl['oat_idx']].astype(float)
        setpoint=295+10*a[:,ctrl['temp_idx']]
        supply=np.minimum(setpoint,rec*ret0+(1-rec)*oat[:-1])
        meter_mix=rec*ret1+(1-rec)*oat[1:]
        flow*=d[:,ctrl['run_discrete_idx'],None]
        g=1207.2*flow
        fan[:,inds]=flow*(pressure*(2-rec)/.9)[:,None]
        cool[:,inds]=g*(np.maximum(0,meter_mix-setpoint)/3.5)[:,None]
        valve=(a[:,p.valve_indices[inds]]+1)/2
        coil[:,inds]=np.minimum(125.4*valve*(np.sqrt(wp)*np.maximum(0,water-supply))[:,None],
                                g*np.maximum(0,np.minimum(water,308.15)-supply)[:,None])
    residual=np.abs(np.stack((fan.sum(1)-meter[:,0],cool.sum(1)-meter[:,1],coil.sum(1)-actual_coil)))
    assert residual.max()<3.,residual.max(axis=1)
    parts=[distribute(v,loss[:,am['loss_component_columns'].index(k)]) for v,k in ((fan,'fan'),(cool,'cooling'),(coil,'coil_draw'))]
    awake=(obs[:-1,p.comfort_now_idx]>.5)&(occupancy.sum(1)>0)
    active=(fan>0)&awake[:,None]
    present=occupancy>0
    width=pr['empty_future_calls']
    available=np.zeros_like(present)
    available[:len(present)-width+1]=~np.any(np.lib.stride_tricks.sliding_window_view(present,width,axis=0),axis=2)
    score=summary['score']
    def stats(mask):
        sums=[float((v*mask).sum()/len(v)) for v in parts]
        return dict(active_room_calls=int(mask.sum()),mean_component_allocations=sums,share_of_total_score=sum(sums)/score)
    return dict(weather=w,baseline_score=score,persistent=stats(active&available),current=stats(active&~present),
                max_power_errors_w=residual.max(axis=1).tolist(),reference_sha256=summary['trajectory_sha256'])


def main():
    pr=read(D/'protocol.json')
    rows=[measure(w,pr) for w in pr['pairs']]
    fraction=sum(sum(r['persistent']['mean_component_allocations']) for r in rows)/sum(r['baseline_score'] for r in rows)
    write(D/'report.json',dict(rows=rows,pooled_fraction=fraction,pursue_matched_test=bool(fraction>.03 and all(r['persistent']['active_room_calls']>=500 for r in rows))))
    print(rows,fraction,flush=True)


if __name__=='__main__':
    main()
