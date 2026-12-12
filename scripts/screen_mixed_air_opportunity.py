"""Optimistic fixed-supply recirculation headroom on recorded trajectories."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
import numpy as np
from assess_predictive_trials import ROOT, read, write, sha, episode
sys.path.insert(0,str(ROOT))
from smart_buildings.learning.joint_energy_policy import JointEnergyPolicy
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy

D = ROOT/'experiments/evidence/v48-mixed-air-opportunity-20261211'


def energy(meta,obs,actions,runs,policy):
    # The last action lacks the sensor for its physical end.
    n=len(actions)-1
    temp=obs[:,policy.t_indices].astype(float)*policy._zone_std+policy._zone_mean
    fan=np.zeros(n)
    cooling=np.zeros(n)
    opportunity=np.zeros(n)
    changed=0
    for c,rooms in zip(policy.ahu_controllers,policy.groups):
        a=actions[:n].astype(float,copy=False)
        run=runs[:n,c['run_discrete_idx']].astype(bool)
        pressure=np.maximum(200.,1000.*(a[:,c['pressure_idx']]+1.))
        damper=np.maximum(.1,(a[:,[z['damper_idx'] for z in c['zones']]]+1.)/2.)
        flow=2.*damper*np.sqrt(pressure[:,None]/2000.)
        total=flow.sum(axis=1)
        start=(temp[1:n+1,rooms]*flow).sum(axis=1)/total
        end=(temp[2:n+2,rooms]*flow).sum(axis=1)/total
        total=np.minimum(total,20.)*run
        oat=obs[:n,c['oat_idx']].astype(float)
        meter_oat=obs[1:n+1,c['oat_idx']].astype(float)
        sat=295.+10.*a[:,c['temp_idx']]
        rec=np.clip((a[:,c['recirc_idx']]+1.)/2.,0,.7)
        ds=start-oat
        de=end-meter_oat
        target=np.minimum(sat,oat+ds*rec)
        def power(r):
            blower=total*pressure*(2.-r)/.9
            compressor=total*1207.2/3.5*np.maximum(0.,meter_oat+de*r-sat)
            return blower,compressor
        bf,bc=power(rec)
        best=bf+bc
        # Piecewise linear power. Feasible segment boundaries and compressor
        # kink exhaust its possible minima. Raw SAT and all other commands fixed.
        for r in (np.zeros(n),np.full(n,.7),
                  np.divide(sat-oat,ds,out=rec.copy(),where=ds!=0),
                  np.divide(sat-meter_oat,de,out=rec.copy(),where=de!=0)):
            r=np.clip(r,0.,.7)
            feasible=np.abs(np.minimum(sat,oat+r*ds)-target)<=1.e-9
            f,k=power(r)
            best=np.where(feasible,np.minimum(best,f+k),best)
        diff=np.maximum(0.,bf+bc-best)
        changed+=int((diff>1.).sum())
        fan+=bf
        cooling+=bc
        opportunity+=diff
    return fan,cooling,opportunity,changed


def evaluate(folder,options,steps,cls):
    summary,meta,obs,reward=episode(folder,options,steps)
    p=cls(meta['meta'],None,meta['config'],**options)
    with np.load(folder/'trajectory.npz',allow_pickle=False) as raw:
        f,c,saved,changed=energy(meta,obs,raw['actions'],raw['discrete'],p)
    weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
    weights/=weights.sum()
    ec=reward[:,1:]@np.r_[0.,weights[1:]]
    assert (ec>=0).all()
    total=f+c
    upper=np.divide(saved,total,out=np.zeros_like(saved),where=total>0)*ec[:-1]
    gross=float((upper.sum()+ec[-1])/steps)
    return dict(pair=[meta['building'],meta['weather']],score=summary['score'],upper_score_delta=gross,
                upper_fraction=gross/summary['score'],changed_ahu_calls=changed,tail_credit=float(ec[-1]/steps),
                trajectory_sha256=summary['trajectory_sha256']),f,c


def main():
    parent=read(ROOT/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')
    audits=[]
    for w in ('fairbanks_1','phoenix_5'):
        folder=ROOT/'results/v23-audit-20261209'/('full-'+w)
        sm,meta=read(folder/'summary.json'),read(folder/'metadata.json')
        assert sha(folder/'metadata.json')==sm['metadata_sha256'] and sha(folder/'diagnostics.npz')==sm['diagnostics_sha256']
        ref=ROOT/meta['reference_profile']
        _,f,c=evaluate(ref,read(ref/'summary.json')['options'],8640,VacancyAwareThermalPolicy)
        with np.load(folder/'diagnostics.npz',allow_pickle=False) as raw:
            power=raw['actual_power_w'][:-1]
        print(meta['actual_power_columns'],flush=True)
        assert meta['actual_power_columns'][:2]==['fan_electric','cooling_electric'] or ('fan' in meta['actual_power_columns'][0] and 'cool' in meta['actual_power_columns'][1])
        err=np.max(np.abs(np.column_stack((f,c))-power[:,:2]),axis=0)
        audits.append(dict(weather=w,fan_and_cooling_max_error_w=err.tolist(),minimum_gas_w=float(power[:,-1].min())))
    rows=[]
    for b,w in parent['pairs']:
        folder=ROOT/'results/v32-joint-without-pressure-20261210'/('screen-'+b+'-'+w)
        row,_,_=evaluate(folder,parent['options'],parent['steps'],JointEnergyPolicy)
        rows.append(row)
    frac=sum(r['upper_score_delta'] for r in rows)/sum(r['score'] for r in rows)
    valid=all(max(a['fan_and_cooling_max_error_w'])<=2 and a['minimum_gas_w']>=0 for a in audits)
    passed=frac>=.01 or any(r['upper_fraction']>=.03 and r['changed_ahu_calls']>=72 for r in rows)
    write(D/'report.json',dict(audits=audits,rows=rows,pooled_fraction=frac,reconstruction_passed=valid,
                               opportunity_gate=passed if valid else None))
    print(audits,frac,passed,flush=True)


if __name__=='__main__':
    main()
