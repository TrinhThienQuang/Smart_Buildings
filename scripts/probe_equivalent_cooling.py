"""Physical same-duty SAT/flow alternatives for cooling-only handlers."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
import numpy as np
from assess_predictive_trials import ROOT,read,write,sha,episode
sys.path.insert(0,str(ROOT))
from smart_buildings.learning.joint_energy_policy import JointEnergyPolicy
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy

D=ROOT/'experiments/evidence/v55-equivalent-cooling-20261211'
CP=1207.2


def handler(start,end,oat0,oat1,f,pressure,rec,sat,run,no_coil):
    total=f.sum(axis=1)
    weighted=lambda t,flow:(flow*t).sum(axis=1)/flow.sum(axis=1)
    ret0,ret1=weighted(start,f),weighted(end,f)
    supply=np.minimum(sat,rec*ret0+(1-rec)*oat0)
    base_f=total*pressure*(2-rec)/.9*run
    base_c=CP*total*np.maximum(0,rec*ret1+(1-rec)*oat1-sat)/3.5*run
    best=base_f+base_c
    idx=np.flatnonzero(run & no_coil & (base_c>0) & np.all(end>supply[:,None],axis=1))
    if not len(idx):
        return base_f,base_c,np.zeros_like(best),0.,0
    y=end[idx]
    q=CP*f[idx]*(y-supply[idx,None])
    original=best[idx].copy()
    retained=original.copy()
    err=np.zeros(len(idx))
    # Encode and then decode normalized float32 commands as the environment does.
    rec1=min(.7,(float(np.float32(.4))+1)/2)
    for target in [*np.arange(285.,305.01,.25),sat[idx]]:
        cmd=(np.asarray(target)-295)/10
        setpoint=295+10*cmd.astype(np.float32).astype(float)
        gap=y-np.asarray(setpoint).reshape(-1,1)
        wanted=np.divide(q,CP*gap,out=np.zeros_like(q),where=gap>0)
        maximum=wanted.max(axis=1)
        valid=np.all(gap>0,axis=1)&(maximum<=2)&(wanted.sum(axis=1)<=20)
        header=np.clip(500*maximum**2,200,2000)
        header=(1+(header/1000-1).astype(np.float32).astype(float))*1000
        header=np.maximum(200.,header)
        cap=2*np.sqrt(header/2000)
        openings=wanted/cap[:,None]
        valid&=np.all(openings>=.1-1.e-7,axis=1)
        opened=np.clip(2*openings-1,-1,1).astype(np.float32).astype(float)
        actual=cap[:,None]*np.maximum(.1,(opened+1)/2)
        actual*=np.minimum(1.,20/actual.sum(axis=1))[:,None]
        ret_start=weighted(start[idx],actual)
        ret_end=weighted(y,actual)
        new_supply=np.minimum(setpoint,rec1*ret_start+(1-rec1)*oat0[idx])
        mismatch=np.max(abs(CP*actual*(y-new_supply[:,None])-q),axis=1)
        valid&=mismatch<=.10
        vol=actual.sum(axis=1)
        electric=vol*(header*(2-rec1)/.9+CP/3.5*np.maximum(0,rec1*ret_end+(1-rec1)*oat1[idx]-setpoint))
        wins=valid&(electric<retained)
        retained[wins]=electric[wins]
        err[wins]=mismatch[wins]
    saved=np.zeros_like(best)
    saved[idx]=original-retained
    return base_f,base_c,saved,float(err.max()),len(idx)


def calculate(folder,options,n,cls,audit=None):
    s,m,obs,reward=episode(folder,options,n)
    p=cls(m['meta'],None,m['config'],**m['options'])
    with np.load(folder/'trajectory.npz') as raw:
        a,runs=raw['actions'][:-1].astype(float),raw['discrete'][:-1]
    temp=obs[:,p.t_indices].astype(float)*p._zone_std+p._zone_mean
    base=np.zeros((len(a),2))
    credit=np.zeros(len(a))
    changed=eligible=0
    max_error=0.
    for c,inds in zip(p.ahu_controllers,p.groups):
        header=np.maximum(200,1000*(a[:,c['pressure_idx']]+1))
        pos=np.maximum(.1,(a[:,[z['damper_idx'] for z in c['zones']]]+1)/2)
        f=2*np.sqrt(header[:,None]/2000)*pos
        f*=np.minimum(1,20/f.sum(1))[:,None]
        rec=np.minimum(.7,(a[:,c['recirc_idx']]+1)/2)
        sat=295+10*a[:,c['temp_idx']]
        ambient=obs[:,c['oat_idx']].astype(float)
        no_coil=(runs[:,p.water_discrete_idx]==0)|np.all(a[:,p.valve_indices[inds]]==-1,axis=1)
        bf,bc,delta,error,cases=handler(temp[1:-1,inds],temp[2:,inds],ambient[:-2],ambient[1:-1],f,header,rec,sat,runs[:,c['run_discrete_idx']].astype(bool),no_coil)
        base+=np.column_stack((bf,bc))
        credit+=delta
        eligible+=cases
        changed+=int((delta>1.).sum())
        max_error=max(max_error,error)
    weights=np.array([m['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
    weights/=weights.sum()
    ec=reward[:,1:]@np.r_[0,weights[1:]]
    electric=base.sum(1)
    optimistic=(np.divide(credit,electric,out=np.zeros_like(credit),where=electric>0)*ec[:-1]).sum()+ec[-1]
    out=dict(pair=[m['building'],m['weather']],score=s['score'],eligible=eligible,changed_ahu_calls=changed,
             max_retained_room_duty_error_w=max_error,optimistic_credit=optimistic/n,optimistic_fraction=optimistic/(n*s['score']),trajectory_sha256=s['trajectory_sha256'])
    if audit:
        sm,am=read(audit/'summary.json'),read(audit/'metadata.json')
        assert sha(audit/'diagnostics.npz')==sm['diagnostics_sha256'] and s['trajectory_sha256']==am['reference_trajectory_sha256']
        with np.load(audit/'diagnostics.npz') as z:
            meter=z['actual_power_w'][:-1]
            loss=z['loss_components'][:-1]
        errors=np.max(abs(meter[:,:2]-base),axis=0)
        assert max(errors)<2
        coefficient=np.divide(loss[:,1:4].sum(1),meter[:,:3].sum(1),out=np.zeros(len(meter)),where=meter[:,:3].sum(1)>0)
        out.update(metered_max_errors_w=errors.tolist(),known_step_credit_fraction=float(credit@coefficient/(n*s['score'])))
    return out


def main():
    parent=read(ROOT/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')
    audits=[]
    for name in ('full-fairbanks_1','full-phoenix_5'):
        audit=ROOT/'results/v23-audit-20261209'/name
        ref=ROOT/read(audit/'metadata.json')['reference_profile']
        audits.append(calculate(ref,read(ref/'summary.json')['options'],8640,VacancyAwareThermalPolicy,audit))
    rows=[calculate(ROOT/'results/v32-joint-without-pressure-20261210'/('screen-'+b+'-'+w),parent['options'],4608,JointEnergyPolicy) for b,w in parent['pairs']]
    pooled=sum(r['optimistic_credit'] for r in rows)/sum(r['score'] for r in rows)
    passed=pooled>=.01 or any(r['optimistic_fraction']>=.03 and r['changed_ahu_calls']>=72 for r in rows)
    write(D/'report.json',dict(audits=audits,rows=rows,pooled_optimistic_fraction=pooled,pursue_control=bool(passed)))
    print([(r['pair'][1],r['optimistic_fraction']) for r in rows],pooled,passed)


if __name__=='__main__':
    main()
