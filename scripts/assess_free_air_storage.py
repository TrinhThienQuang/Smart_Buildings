"""Measure usable same-AHU free cooling with a finite displacement horizon."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
from collections import deque
import numpy as np
from assess_opening_recovery_risk import ROOT,read,write,sha,episode,VacancyAwareThermalPolicy

D=ROOT/'experiments/evidence/v62-free-air-storage-20261211'


def redeem(charge, demand):
    inventory=deque()
    spent=np.zeros(len(demand))
    for t,available in enumerate(demand):
        while inventory and t-inventory[0][0]>72:
            inventory.popleft()
        while inventory and available>0:
            source,remaining=inventory[0]
            use=min(remaining,available)
            spent[t]+=use
            available-=use
            if use==remaining:
                inventory.popleft()
            else:
                inventory[0]=(source,remaining-use)
        if charge[t]>0:
            inventory.append((t,charge[t]))
    return spent


def analyze(row):
    folder=ROOT/row['profile']
    s,m,obs,r=episode(folder,read(folder/'summary.json')['options'],8640)
    assert s['trajectory_sha256']==row['sha256']
    with np.load(folder/'trajectory.npz') as z:
        actions=z['actions'].astype(float)
        runs=z['discrete']
    p=VacancyAwareThermalPolicy(m['meta'],None,m['config'],**m['options'])
    temp=obs[:,p.t_indices].astype(float)*p._zone_std+p._zone_mean
    n=len(actions)-1
    mode=obs[:,p.comfort_now_idx]>.5
    steady=mode.copy()
    steady[0]=False
    steady[1:] &= mode[:-1]
    last=np.maximum.accumulate(np.where(steady,np.arange(len(steady)),-1))[:n]
    lower=obs[last.clip(0),:][:,[z['lo_idx'] for z in p.zones]]
    recovered,fan,cool=np.zeros(n),np.zeros(n),np.zeros(n)
    calls=occupied_calls=0
    added_fan=0.
    for c,idx in zip(p.ahu_controllers,p.groups):
        a=actions[:n]
        run=runs[:n,c['run_discrete_idx']].astype(bool)
        oat=obs[:n,c['oat_idx']].astype(float)
        dp=np.maximum(200.,1000.*(a[:,c['pressure_idx']]+1.))
        damp=np.maximum(.1,(a[:,[z['damper_idx'] for z in c['zones']]]+1.)/2.)
        flow=2*damp*np.sqrt(dp[:,None]/2000.)
        ret_end=(flow*temp[2:n+2,idx]).sum(1)/flow.sum(1)
        rate=np.minimum(20.,flow.sum(1))*run
        rec=np.clip((a[:,c['recirc_idx']]+1)/2,0,.7)
        sat=295+10*a[:,c['temp_idx']]
        actual_fan=rate*dp*(2-rec)/.9
        actual_cool=rate*1207.2/3.5*np.maximum(0.,obs[1:n+1,c['oat_idx']]*(1-rec)+rec*ret_end-sat)
        previous=np.r_[0,np.cumsum(actual_cool>100)]
        # At t, delayed sensors have matured through t-2.
        t=np.arange(n)
        eligible=(t>=289)&(last>=0)&(~run)&((previous[(t-1).clip(0)]-previous[(t-289).clip(0)])>=6)
        band=lower[:,idx]
        now=temp[:n,idx]
        eligible &= (oat>=band.max(1)+.2)&(oat<=305)&np.all(now>band+.3,axis=1)
        wanted=(now>oat[:,None]+1)&(now>band+.75)
        proposed=2*np.sqrt(.1)*np.where(wanted,1.,.1)
        proposed*=np.minimum(1,20/proposed.sum(1))[:,None]
        compressor_equiv=(1207.2/3.5*proposed*(now-oat[:,None])).sum(1)
        extra_fan=proposed.sum(1)*200*2/.9
        eligible &= wanted.any(1)&(compressor_equiv>2*extra_fan)
        charge=np.where(eligible,compressor_equiv,0.)
        redeemed=redeem(charge,actual_cool)
        assert (redeemed<=actual_cool+1e-8).all() and redeemed.sum()<=charge.sum()+1e-5
        recovered+=redeemed
        fan+=actual_fan
        cool+=actual_cool
        calls+=int(eligible.sum())
        occupied_calls+=int(np.sum(eligible&(obs[:n,p.occupancy_index]>0)))
        added_fan+=extra_fan[eligible].sum()/12000.
    w=np.array([m['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')])
    w/=w.sum()
    fraction=np.divide(recovered,fan+cool,out=np.zeros(n),where=fan+cool>0)
    credit=float(np.dot(r[:n,2:]@w[1:],fraction)/len(r))
    audit=ROOT/'results/v23-audit-20261209'/('full-'+m['weather'])
    errors=None
    if audit.exists():
        info=read(audit/'metadata.json')
        assert info['reference_trajectory_sha256']==s['trajectory_sha256']
        assert sha(audit/'diagnostics.npz')==read(audit/'summary.json')['diagnostics_sha256']
        with np.load(audit/'diagnostics.npz') as z:
            errors=np.abs(z['actual_power_w'][:n,:2]-np.stack((fan,cool),axis=1)).max(0)
            assert errors.max()<=2.
            errors=errors.tolist()
    return dict(pair=[m['building'],m['weather']],score=s['score'],gross_credit=credit,gross_fraction=credit/s['score'],
                eligible_ahu_calls=calls,occupied_ahu_calls=occupied_calls,added_fan_kwh=added_fan,
                matched_compressor_kwh=float(recovered.sum()/12000.),audit_errors_w=errors)


def main():
    sources=read(ROOT/'experiments/evidence/v57-opening-risk-20261211/report.json')['sources']
    groups={}
    for row in sources:
        result=analyze(row)
        group='additional' if 'additional' in row['profile'] else ('development' if result['pair'][0] in ('building_train_7','building_train_8') else 'train')
        groups.setdefault(group,[]).append(result)
    assert {k:len(v) for k,v in groups.items()}=={'train':5,'additional':5,'development':10}
    stats={k:sum(v['gross_credit'] for v in rows)/sum(v['score'] for v in rows) for k,rows in groups.items()}
    passed=stats['development']>=.03 and sum(v['gross_fraction']>=.01 for v in groups['development'])>=3
    write(D/'report.json',dict(groups=groups,gross_fractions=stats,screen_passes=passed))
    print(stats,passed)


if __name__=='__main__':
    main()
