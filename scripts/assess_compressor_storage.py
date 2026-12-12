"""Optimize an offline bounded thermal store using metered Phoenix cooling loads."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import diags, eye, hstack
from assess_opening_recovery_risk import ROOT,read,write,sha,episode,VacancyAwareThermalPolicy

D=ROOT/'experiments/evidence/v67-compressor-storage-20261211'


def solve(charge,release,capacity,cost,value):
    n=len(charge)
    if not charge.any() or not release.any():
        return np.zeros((3,n))
    decay=.95**(1/12)
    balance=diags([np.ones(n),-decay*np.ones(n-1)],[0,-1],format='csc')
    eq=hstack((-eye(n),eye(n),balance),format='csc')
    horizon=72
    current=diags([np.full(n-j,decay**j) for j in range(horizon)],-np.arange(horizon),format='csc')
    age=hstack((-current,0*eye(n),eye(n)),format='csc')
    capacity=capacity.copy()
    capacity[-1]=0.
    bounds=np.column_stack((np.zeros(n*3),np.r_[charge,release,capacity]))
    res=linprog(np.r_[cost,-value,np.zeros(n)]*1e6,A_ub=age,b_ub=np.zeros(n),A_eq=eq,b_eq=np.zeros(n),
                bounds=bounds,method='highs')
    assert res.success,res.message
    c,d,s=res.x.reshape(3,-1)
    assert np.abs(s-decay*np.r_[0.,s[:-1]]-c+d).max()<1e-4 and min(s)>-1e-4
    assert np.max(s-current@c)<1e-4 and np.max(s-capacity)<1e-4 and s[-1]<1e-5
    assert not np.any((c>1e-5)&(d>1e-5))
    return c,d,s


def main():
    audit=ROOT/'results/v23-audit-20261209/full-phoenix_5'
    sm,m=read(audit/'summary.json'),read(audit/'metadata.json')
    assert sha(audit/'metadata.json')==sm['metadata_sha256'] and sha(audit/'diagnostics.npz')==sm['diagnostics_sha256']
    ref=ROOT/m['reference_profile']
    s,meta,obs,r=episode(ref,read(ref/'summary.json')['options'],8640)
    assert s['trajectory_sha256']==m['reference_trajectory_sha256']
    p=VacancyAwareThermalPolicy(meta['meta'],None,meta['config'],**meta['options'])
    with np.load(ref/'trajectory.npz') as z:
        a,runs=z['actions'].astype(float),z['discrete']
    with np.load(audit/'diagnostics.npz') as z:
        end,start,theta,loss,power,heat=[z[k] for k in ('zone_temperature_end','zone_temperature_start','controller_theta','loss_components','actual_power_w','heat_balance')]
        np.testing.assert_array_equal(r,z['reward'])
    assert np.max(np.abs(heat[:,0]))<1e-5
    n=len(a)
    mode=obs[:n,p.comfort_now_idx]>.5
    mature=mode & np.r_[False,mode[:-1]]
    recent=np.maximum.accumulate(np.where(mature,np.arange(n),-1))
    lower=obs[recent.clip(0),:][:,[z['lo_idx'] for z in p.zones]].astype(float)
    rate=np.divide(loss[:,1:4].sum(1),power[:,:3].sum(1),out=np.zeros(n),where=power[:,:3].sum(1)>0)
    supply_capacity=np.zeros(n)
    saved=np.zeros(n)
    paid=np.zeros(n)
    fan_total=np.zeros(n)
    cool_total=np.zeros(n)
    records=[]
    for c,idx in zip(p.ahu_controllers,p.groups):
        dp=np.maximum(200.,1000*(a[:,c['pressure_idx']]+1))
        openings=np.maximum(.1,(a[:,[z['damper_idx'] for z in c['zones']]]+1)/2.)
        f=2*np.sqrt(dp[:,None]/2000)*openings
        rec=np.clip((a[:,c['recirc_idx']]+1)/2,0,.7)
        oat=obs[:,c['oat_idx']].astype(float)
        ret0=(f*start[:,idx]).sum(1)/f.sum(1)
        ret1=(f*end[:,idx]).sum(1)/f.sum(1)
        f*=np.minimum(1.,20/f.sum(1))[:,None]*runs[:,c['run_discrete_idx'],None]
        g=1207.2*f
        sat=295+10*a[:,c['temp_idx']]
        supply=np.minimum(sat,rec*ret0+(1-rec)*oat[:-1])
        fan=f.sum(1)*dp*(2.-rec)/.9
        cool=g.sum(1)*np.maximum(0.,rec*ret1+(1-rec)*oat[1:]-sat)/3.5
        fan_total+=fan
        cool_total+=cool
        recent_median=np.zeros(n)
        recent_median[288:]=np.median(np.lib.stride_tricks.sliding_window_view(oat[:-2],288),axis=1)
        valid=(recent>=0)&(np.arange(n)>=288)&(cool>100)&(rate>0)
        hot=oat[:-1]>=recent_median
        b=theta[:,idx,1]/1000
        slack=np.maximum(0.,end[:,idx]-lower[:,idx]-.2)
        safe_drop=np.divide(slack*(1+b*g),b*g,out=np.zeros_like(g),where=g>0).min(1)
        charge=g.sum(1)*np.minimum(safe_drop,np.maximum(0.,supply-285.))*(valid&~hot)
        release=np.maximum(0.,(g*(end[:,idx]-supply[:,None])).sum(1))*(valid&hot)
        capacity=(4*slack/b).sum(1)
        cost=rate/3.5
        value=np.divide((fan+cool)*rate,release,out=np.zeros(n),where=release>100)
        release=np.where(release>100,release,0.)
        group=[]
        for i in range(0,n,288):
            sl=slice(i,i+288)
            c0,d0,stock=solve(charge[sl],release[sl],capacity[sl],cost[sl],value[sl])
            saved[sl]+=d0*value[sl]
            paid[sl]+=c0*cost[sl]
            group.append(dict(day=i//288,charged_thermal_kwh=c0.sum()/12000.,used_thermal_kwh=d0.sum()/12000.,
                              peak_stock_kwh=stock.max()/12000.,score_credit_sum=float(d0@value[sl]-c0@cost[sl])))
        supply_capacity+=charge
        records.append(group)
    err=np.abs(np.stack((fan_total,cool_total),axis=1)-power[:,:2]).max(0)
    assert err.max()<2.
    credit=(saved-paid).mean()
    days=int(np.count_nonzero((saved-paid).reshape(-1,288).sum(1)>1e-8))
    gain=credit/s['score']
    write(D/'report.json',dict(score=s['score'],gross_avoided_score=float(saved.mean()),charging_cost=float(paid.mean()),
         net_gain=gain,active_days=days,passes=bool(gain>=.02 and days>=5),meter_error_w=err.tolist(),group_days=records))
    print(gain,days,flush=True)


if __name__=='__main__':
    main()
