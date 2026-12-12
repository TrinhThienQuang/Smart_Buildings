"""Quantify how mixed-inlet temperature affects the energy of recorded HVAC loads."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from assess_opening_recovery_risk import ROOT,read,write,sha,episode,VacancyAwareThermalPolicy

D=ROOT/'experiments/evidence/v66-ambient-storage-20261211'


def run(weather):
    audit=ROOT/'results/v23-audit-20261209'/('full-'+weather)
    sm,m=read(audit/'summary.json'),read(audit/'metadata.json')
    assert sha(audit/'metadata.json')==sm['metadata_sha256'] and sha(audit/'diagnostics.npz')==sm['diagnostics_sha256']
    ref=ROOT/m['reference_profile']
    s,meta,obs,r=episode(ref,read(ref/'summary.json')['options'],8640)
    assert s['trajectory_sha256']==m['reference_trajectory_sha256']
    p=VacancyAwareThermalPolicy(meta['meta'],None,meta['config'],**meta['options'])
    assert [z['vav_id'].replace('VAV_','room_') for z in p.zones]==m['zone_order']
    with np.load(ref/'trajectory.npz') as z:
        a,disc=z['actions'].astype(float),z['discrete']
    with np.load(audit/'diagnostics.npz') as z:
        initial,end,loss,meter,heat=[z[k] for k in ('zone_temperature_start','zone_temperature_end','loss_components','actual_power_w','heat_balance')]
        np.testing.assert_array_equal(r,z['reward'])
    n=len(r)
    fan,cool,coil=np.zeros(n),np.zeros(n),np.zeros(n)
    result={h:np.zeros((n,2)) for h in (12,36,72)}
    water=obs[:-1,p.tw_idx].astype(float)
    head=np.maximum(0.,10*(a[:,p.water_pressure_idx]+1))*disc[:,p.water_discrete_idx]
    for c,idx in zip(p.ahu_controllers,p.groups):
        dp=np.maximum(200.,1000*(a[:,c['pressure_idx']]+1))
        opening=np.maximum(.1,(a[:,[z['damper_idx'] for z in c['zones']]]+1)/2)
        f=2*np.sqrt(dp[:,None]/2000)*opening
        q0=(f*initial[:,idx]).sum(1)/f.sum(1)
        q1=(f*end[:,idx]).sum(1)/f.sum(1)
        f*=np.minimum(1.,20/f.sum(1))[:,None]*disc[:,c['run_discrete_idx'],None]
        g=1207.2*f
        fan+=f.sum(1)*dp*(2-np.clip((a[:,c['recirc_idx']]+1)/2,0,.7))/.9
        rec=np.clip((a[:,c['recirc_idx']]+1)/2,0,.7)
        oat=obs[:,c['oat_idx']].astype(float)
        sat=295+10*a[:,c['temp_idx']]
        supply=np.minimum(sat,rec*q0+(1-rec)*oat[:-1])
        mixed=rec*q1+(1-rec)*oat[1:]
        compressor=g.sum(1)*np.maximum(mixed-sat,0.)/3.5
        cool+=compressor
        valve=(a[:,p.valve_indices[idx]]+1)/2
        room_heat=np.minimum(125.4*valve*(np.sqrt(head)*np.maximum(0,water-supply))[:,None],
                             g*np.maximum(0.,np.minimum(water,308.15)-supply)[:,None])
        coil+=room_heat.sum(1)
        for h,credit in result.items():
            window=np.lib.stride_tricks.sliding_window_view(np.pad(oat,(h,0),mode='edge'),h+1)
            warmest=window.max(1)[:-1]
            coolest=window.min(1)[1:]
            best_supply=np.minimum(sat,rec*q0+(1-rec)*warmest)
            best_cooling=g.sum(1)*np.maximum(rec*q1+(1-rec)*coolest-sat,0.)/3.5
            credit[:,0]+=np.minimum(room_heat,g*np.maximum(0.,best_supply-supply)[:,None]).sum(1)
            credit[:,1]+=np.maximum(0.,compressor-best_cooling)
    errors=[np.abs(x-y).max() for x,y in zip((fan,cool,coil),(meter[:,0],meter[:,1],heat[:,0]))]
    assert max(errors)<3
    rates=np.column_stack([np.divide(loss[:,4],heat[:,0],out=np.zeros(n),where=heat[:,0]>0),
                           np.divide(loss[:,2],meter[:,1],out=np.zeros(n),where=meter[:,1]>0)])
    summaries={}
    for h,credits in result.items():
        weighted=(credits*rates).mean(0)
        assert (credits>=0).all() and (credits[:,0]<=heat[:,0]+3.).all() and (credits[:,1]<=meter[:,1]+3.).all()
        summaries[h]=dict(gross_credit=weighted.sum(),gas_heat_credit=weighted[0],electric_cooling_credit=weighted[1],
                          fraction=weighted.sum()/s['score'])
    return dict(weather=weather,score=s['score'],errors_w=errors,horizons=summaries)


def main():
    rows=[run(w) for w in ('fairbanks_1','phoenix_5')]
    pool=sum(r['horizons'][72]['gross_credit'] for r in rows)/sum(r['score'] for r in rows)
    passed=pool>=.03 or max(r['horizons'][72]['fraction'] for r in rows)>=.05
    write(D/'report.json',dict(rows=rows,pooled_fraction=pool,passes=bool(passed)))
    print(pool,[(r['weather'],r['horizons'][72]['fraction']) for r in rows],passed)


if __name__=='__main__':
    main()
