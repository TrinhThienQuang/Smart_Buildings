"""Measure one-step opportunity from sustained occupied-band tracking error."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
import numpy as np
from assess_predictive_trials import ROOT,read,write,sha,episode
sys.path.insert(0,str(ROOT))
from measure_room_vacancy_spend import distribute
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy

D=ROOT/'experiments/evidence/v53-occupied-tracking-20261211'


def mature_three(mask):
    result=np.zeros_like(mask)
    result[4:]=mask[:-4]&mask[1:-3]&mask[2:-2]
    return result


def analyze(name):
    folder=ROOT/'results/v23-audit-20261209'/name
    sm,am=read(folder/'summary.json'),read(folder/'metadata.json')
    assert sha(folder/'metadata.json')==sm['metadata_sha256'] and sha(folder/'diagnostics.npz')==sm['diagnostics_sha256']
    ref=ROOT/am['reference_profile']
    s,m,obs,r=episode(ref,read(ref/'summary.json')['options'],8640)
    assert s['trajectory_sha256']==am['reference_trajectory_sha256'] and sm['exact_observations_actions_rewards']
    p=VacancyAwareThermalPolicy(m['meta'],None,m['config'],**m['options'])
    assert [z['vav_id'].replace('VAV_','room_') for z in p.zones]==am['zone_order']
    with np.load(folder/'diagnostics.npz') as z:
        start,end,counts,loss,meter,heat,theta=[z[k] for k in ('zone_temperature_start','zone_temperature_end','zone_occupancy','loss_components','actual_power_w','heat_balance','controller_theta')]
    with np.load(ref/'trajectory.npz') as z:
        a,d=z['actions'].astype(float),z['discrete']
    n=len(a)
    b=theta[:,:,1]/1000.
    assert np.isfinite(b).all() and b.min()>0
    lo=obs[:-1,[z['lo_idx'] for z in p.zones]].astype(float)
    hi=obs[:-1,[z['hi_idx'] for z in p.zones]].astype(float)
    inside=(end>=lo)&(end<=hi)
    margin=.1
    hot=np.maximum(0,end-lo-margin)
    cold=np.maximum(0,hi-end-margin)
    fan,cooling,coil,g,air=[np.zeros_like(end) for _ in range(5)]
    water=obs[:-1,p.tw_idx].astype(float)
    wp=np.maximum(0,10*(a[:,p.water_pressure_idx]+1))*d[:,p.water_discrete_idx]
    for ctrl,inds in zip(p.ahu_controllers,p.groups):
        pressure=np.maximum(200.,1000*(a[:,ctrl['pressure_idx']]+1))
        flow=2*np.sqrt(pressure[:,None]/2000)*np.maximum(.1,(a[:,[z['damper_idx'] for z in ctrl['zones']]]+1)/2)
        flow*=np.minimum(1.,20/flow.sum(1))[:,None]
        rec=np.clip((a[:,ctrl['recirc_idx']]+1)/2,0,.7)
        ret=(start[:,inds]*flow).sum(1)/flow.sum(1)
        ret_end=(end[:,inds]*flow).sum(1)/flow.sum(1)
        oat=obs[:,ctrl['oat_idx']].astype(float)
        sat=295+10*a[:,ctrl['temp_idx']]
        supply=np.minimum(sat,rec*ret+(1-rec)*oat[:-1])
        mix=rec*ret_end+(1-rec)*oat[1:]
        flow*=d[:,ctrl['run_discrete_idx'],None]
        conductance=1207.2*flow
        fan[:,inds]=flow*(pressure*(2-rec)/.9)[:,None]
        cooling[:,inds]=conductance*(np.maximum(0,mix-sat)/3.5)[:,None]
        valve=(a[:,p.valve_indices[inds]]+1)/2
        coil[:,inds]=np.minimum(125.4*valve*(np.sqrt(wp)*np.maximum(0,water-supply))[:,None],conductance*np.maximum(0,np.minimum(water,308.15)-supply)[:,None])
        g[:,inds]=conductance
        air[:,inds]=conductance*(end[:,inds]-supply[:,None])
    assert max(abs(fan.sum(1)-meter[:,0]).max(),abs(cooling.sum(1)-meter[:,1]).max(),abs(coil.sum(1)-heat[:,0]).max())<3.
    mode=obs[:,p.comfort_now_idx]>.5
    past=np.zeros(n,bool)
    past[2:]=mode[:-3]&mode[1:-2]&mode[2:-1]
    count=obs[:-1,p.occupancy_index]>0
    known=(past&count)[:,None]
    steady=np.zeros(n,bool)
    steady[:-1]=mode[1:-1]&mode[2:]
    grade=known&steady[:,None]
    heat_on=(coil>100)&known
    cool_on=(air>100)&(cooling>0)&(coil<1.e-6)&known
    # Solving for the fraction removed with the local implicit air-side term.
    heat_fraction=np.clip(hot*(1+b*g)/(b*np.maximum(coil,1.e-9)),0,1)
    cool_fraction=np.clip(cold*(1+b*g)/(b*np.maximum(air+g*cold,1.e-9)),0,1)
    heat_credit=distribute(coil,loss[:,4])*heat_fraction
    cool_credit=(distribute(fan,loss[:,1])+distribute(cooling,loss[:,2]))*cool_fraction
    rows={}
    for key,on,slack,credit in [('heat',heat_on,hot,heat_credit),('cool',cool_on,cold,cool_credit)]:
        old=mature_three(on&inside&(slack>0))
        eligible=grade&inside&on&(slack>0)
        rows[key]={}
        for kind,mask in [('instant',eligible),('persistent',eligible&old),('persist_occupied_room',eligible&old&(counts>0))]:
            rows[key][kind]=dict(room_calls=int(mask.sum()),estimated_credit=float(credit[mask].sum()/n))
        predicted=grade&on&old
        rows[key]['past_signal_calls']=int(predicted.sum())
        rows[key]['past_signal_success_fraction']=float((eligible&old).sum()/max(1,predicted.sum()))
    credit=sum(rows[k]['persistent']['estimated_credit'] for k in rows)
    calls=sum(rows[k]['persistent']['room_calls'] for k in rows)
    return dict(profile=name,baseline=s['score'],rows=rows,model_credit=credit,relative_credit=credit/s['score'],calls=calls)


if __name__=='__main__':
    pr=read(D/'protocol.json')
    rows=[analyze(name) for name in pr['profiles']]
    frac=sum(r['model_credit'] for r in rows)/sum(r['baseline'] for r in rows)
    passes=frac>.01 or any(r['relative_credit']>.02 and r['calls']>=500 for r in rows)
    write(D/'report.json',dict(rows=rows,pooled_fraction=frac,pursue_servo=passes))
    print([(r['profile'],r['relative_credit'],r['calls']) for r in rows],frac,passes)
