"""Price storing spare room coil duty to avoid a later group ventilation cycle."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import diags,eye,hstack,kron
from assess_opening_recovery_risk import ROOT,read,write,sha,episode,VacancyAwareThermalPolicy

D=ROOT/'experiments/evidence/v70-group-heating-reserve-20261211'


def solve(spare,net,capacity,eligible,gc,value):
    n,rooms=spare.shape
    if not eligible.any() or spare.max()<.1:
        return np.zeros_like(spare),np.zeros(n),np.zeros_like(spare)
    size=spare.size
    rep=kron(eye(n),np.ones((rooms,1)),format='csc')
    rho=.95**(1/12)
    balance=kron(diags([np.ones(n),-rho*np.ones(n-1)],[0,-1]),eye(rooms),format='csc')
    eq=hstack((-eye(size),diags(net.ravel())@rep,balance),format='csc')
    inequality=hstack((eye(size),diags(spare.ravel())@rep,0*eye(size)),format='csc')
    capacity=capacity.copy()
    capacity[-1]=0.
    upper=np.r_[spare.ravel(),eligible.astype(float),capacity.ravel()]
    cost=np.r_[np.repeat(gc,rooms),-value,np.zeros(size)]
    result=linprog(cost*1e6,A_ub=inequality,b_ub=spare.ravel(),A_eq=eq,b_eq=np.zeros(size),
        bounds=np.column_stack((np.zeros(len(upper)),upper)),method='highs')
    assert result.success,result.message
    charge=result.x[:size].reshape(n,rooms)
    coast=result.x[size:size+n]
    stock=result.x[size+n:].reshape(n,rooms)
    assert np.max(abs(stock-rho*np.vstack((np.zeros(rooms),stock[:-1]))-charge+net*coast[:,None]))<1e-4
    assert np.max(charge-spare*(1.-coast[:,None]))<1e-4 and np.max(stock-capacity)<1e-4 and np.max(abs(stock[-1]))<1e-4
    assert not np.any((coast>1e-7)&~eligible)
    return charge,coast,stock


def main():
    audit=ROOT/'results/v23-audit-20261209/full-fairbanks_1'
    sm,m=read(audit/'summary.json'),read(audit/'metadata.json')
    assert sha(audit/'diagnostics.npz')==sm['diagnostics_sha256'] and sha(audit/'metadata.json')==sm['metadata_sha256']
    ref=ROOT/m['reference_profile']
    s,meta,obs,r=episode(ref,read(ref/'summary.json')['options'],8640)
    assert s['trajectory_sha256']==m['reference_trajectory_sha256']
    p=VacancyAwareThermalPolicy(meta['meta'],None,meta['config'],**meta['options'])
    with np.load(ref/'trajectory.npz') as z:
        a,d=z['actions'].astype(float),z['discrete']
    with np.load(audit/'diagnostics.npz') as z:
        start,end,theta,loss,power,heat=[z[k] for k in ('zone_temperature_start','zone_temperature_end','controller_theta','loss_components','actual_power_w','heat_balance')]
        np.testing.assert_array_equal(r,z['reward'])
    n=len(r)
    gc=np.divide(loss[:,4],heat[:,0],out=np.zeros(n),where=heat[:,0]>0)
    ec=np.divide(loss[:,1:4].sum(1),power[:,:3].sum(1),out=np.zeros(n),where=power[:,:3].sum(1)>0)
    wtemp=obs[:-1,p.tw_idx].astype(float)
    head=np.maximum(0,10*(a[:,p.water_pressure_idx]+1))*d[:,p.water_discrete_idx]
    hi=obs[:-1,[z['hi_idx'] for z in p.zones]].astype(float)
    forder=[z['vav_id'].replace('VAV_','room_') for z in p.zones]
    assert forder==m['zone_order']
    meters=np.zeros((n,3))
    charged=np.zeros((n,len(forder)))
    store=np.zeros_like(charged)
    coasting=np.zeros((n,len(p.groups)))
    earned=np.zeros_like(coasting)
    for j,(c,idx) in enumerate(zip(p.ahu_controllers,p.groups)):
        dp=np.maximum(200,1000*(a[:,c['pressure_idx']]+1))
        damper=np.maximum(.1,(a[:,[z['damper_idx'] for z in c['zones']]]+1)/2.)
        f=2*damper*np.sqrt(dp[:,None]/2000)
        ret0=(start[:,idx]*f).sum(1)/f.sum(1)
        ret1=(end[:,idx]*f).sum(1)/f.sum(1)
        f*=np.minimum(1,20/f.sum(1))[:,None]*d[:,c['run_discrete_idx'],None]
        g=1207.2*f
        oat=obs[:,c['oat_idx']].astype(float)
        rec=np.clip((a[:,c['recirc_idx']]+1)/2,0,.7)
        sat=295+10*a[:,c['temp_idx']]
        supply=np.minimum(sat,rec*ret0+(1-rec)*oat[:-1])
        fan=f.sum(1)*dp*(2-rec)/.9
        cool=g.sum(1)*np.maximum(0,rec*ret1+(1-rec)*oat[1:]-sat)/3.5
        limit=g*np.maximum(0,np.minimum(wtemp,308.15)-supply)[:,None]
        delta=np.maximum(wtemp-supply,0.)
        coil=np.minimum(125.4*((a[:,p.valve_indices[idx]]+1)/2)*(np.sqrt(head)*delta)[:,None],limit)
        meters+=np.column_stack((fan,cool,coil.sum(1)))
        reserve=np.maximum(0.,np.minimum(125.4*np.sqrt(20)*delta[:,None],limit)-coil)
        reserve*=(d[:,p.water_discrete_idx].astype(bool)&(gc>0))[:,None]
        remaining=hi[:,idx]-end[:,idx]
        cap=4*np.clip(remaining,0,.75)/(theta[:,idx,1]/1000.)
        net=np.maximum(0,coil+g*(supply[:,None]-end[:,idx]))
        eligible=(oat[:-1]<p.comfort_temp_window[0]-2)&(coil.sum(1)>1000)&(cool<100)&(remaining.min(1)>=.3)
        value=coil.sum(1)*gc+(fan+cool)*ec
        for t in range(0,n,24):
            sl=slice(t,t+24)
            charge,coast,stock=solve(reserve[sl],net[sl],cap[sl],eligible[sl],gc[sl],value[sl])
            charged[sl,idx]=charge
            store[sl,idx]=stock
            coasting[sl,j]=coast
            earned[sl,j]=coast*value[sl]
    errors=np.abs(meters-np.column_stack((power[:,:2],heat[:,0]))).max(0)
    assert errors.max()<3
    costs=charged.sum(1)*gc
    credit=earned.sum(1)-costs
    assert credit.reshape(-1,24).sum(1).min()>-1e-6
    fraction=float(credit.mean()/s['score'])
    active_days=int((credit.reshape(-1,288).sum(1)>1e-6).sum())
    raw=D/'schedule.npz'
    np.savez_compressed(raw,charge_w=charged,coast=coasting,stock_w_steps=store,earned=earned,costs=costs)
    with np.load(raw) as z:
        assert fraction==(z['earned'].sum(1)-z['costs']).mean()/s['score']
        assert np.max(abs(z['stock_w_steps'][23::24]))<1e-4
    write(D/'report.json',dict(score=s['score'],avoided_mean=float(earned.sum(1).mean()),added_mean=float(costs.mean()),
         net_fraction=fraction,active_days=active_days,equivalent_ahu_off_hours=float(coasting.sum()/12),
         per_room_added_heat_kwh=(charged.sum(0)/12000.).tolist(),meter_errors_w=errors.tolist(),
         passes=bool(fraction>=.03 and active_days>=5),schedule_sha256=sha(raw)))
    print(fraction,active_days,flush=True)


if __name__=='__main__':
    main()
