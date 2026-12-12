"""Offline energy accounting on V108 logs only. No controller or simulation."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import holidays
import numpy as np
from smart_buildings.smart_control.reward import electricity_energy_cost as el, natural_gas_energy_cost as gas
from smart_buildings.smart_control.utils import constants as C

out = Path(__file__).resolve().parent
root = out.parents[2]
ua = 4*np.pi/(np.log(.56/.50)/.067+1/5.6/.56)
capacity_rate = 4180*1000*1.5/300
cal = holidays.US()

def prices(meta, pair):
    cfg = (root / 'smart_buildings/training_scenarios' / pair[0] / pair[1] / 'config.gin').read_text()
    start = dt.datetime.fromisoformat(re.search(r"start_timestamp = '([^']+)'",cfg)[1])
    stamps = [start+dt.timedelta(minutes=5*i) for i in range(8640)]
    h = np.array([s.hour for s in stamps])
    weekend = np.array([int(s.weekday()>=5 or s.date() in cal) for s in stamps])
    m = np.array([s.month-1 for s in stamps])
    pe = np.array([el.WEEKDAY_PRICE_BY_HOUR,el.WEEKEND_PRICE_BY_HOUR])[weekend,h]/1e5
    ce = np.array(el.CARBON_EMISSION_BY_HOUR)[h]/1e6
    pg = np.array(gas.GAS_PRICE_BY_MONTH_SOURCE)[m]/C.KWH_PER_KFT3_GAS/1000
    cg = C.GAS_CO2/C.KWH_PER_KFT3_GAS/1000
    k = len(meta['ahu_zone_assignments'])
    def unit(x,y):
        return .2/k*(x/(80000*pe+205000*pg)+y/(80000*ce+205000*cg))
    return unit(pe,ce),unit(pg,cg)

def analyze(path):
    ref = json.loads(path.with_suffix('.json').read_text())
    if ref['steps']!=8640: return
    assert ref['raw_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert ref['controller_sha256']=='1d2f2c2f3913db31b504b3eb317b7b5318d2e07d0a7173a4a7a2493db55252cc'
    meta = json.loads(path.with_suffix('.inputs.json').read_text())['meta']
    e,g=prices(meta,ref['pair'])
    f=meta['observation_field_names']
    with np.load(path) as z:
        obs,a,d,rew=z['observations'],z['actions'].astype(float),z['discrete'],z['reward']
    def sensor(key): return obs[:,f.index(key)].astype(float)
    oat=sensor('ahs_ahu_1_outside_air_temperature_sensor')[:-1]
    water=sensor('hws_supply_water_temperature_sensor')
    tw=water[:-1]
    tset=a[:,meta['water_indices'][0]]*20+330
    wp=(a[:,meta['pressure_indices'][-1]]+1)*10*d[:,-1]
    comfort=sensor('comfort_mode_now')>.5
    close=np.where(comfort[:-1]&~comfort[1:])[0]
    score=-rew[:,0].mean()
    norm=meta['observation_normalization_metadata']['zone_air_temperature_sensor']
    qcols=[]; aircols=[]; valves=[]
    for j,ahu in enumerate(sorted(meta['ahu_zone_assignments'])):
        ids=[r.replace('room_', 'VAV_') for r in meta['ahu_zone_assignments'][ahu]]
        def cmd(key):
            return (a[:,[meta['zone_action_indices'][v][key] for v in ids]]+1)/2
        damper=cmd('supply_air_damper_percentage_command').clip(.1)
        valve=cmd('reheat_valve_percentage_command')
        room=np.column_stack([sensor(v+'_zone_air_temperature_sensor')[1:] for v in ids])*norm['sample_std']+norm['sample_mean']
        rec=np.minimum(.7,(a[:,meta['recirculation_indices'][j]]+1)/2)
        mix=rec*(damper*room).sum(1)/damper.sum(1)+(1-rec)*oat
        air=np.minimum(mix,295+10*a[:,meta['temp_indices'][j]])
        pressure=np.maximum(200.,1000*(1+a[:,meta['pressure_indices'][j]]))
        flow=2*damper*np.sqrt(pressure[:,None]/2000)
        flow=flow*np.minimum(1,20/flow.sum(1))[:,None]*d[:,j,None]
        q=np.minimum(125.4*valve*np.sqrt(wp[:,None])*(tw-air)[:,None],1206*flow*(308.15-air)[:,None])
        qcols.append(q);aircols.append(np.broadcast_to(air[:,None],q.shape));valves.append(valve)
    q=np.column_stack(qcols);air=np.column_stack(aircols); v=np.column_stack(valves)
    pump0=wp*1e5/.98*.00003*np.sqrt(wp)*v.sum(1)
    draw=q.sum(1)
    loss=ua*np.maximum(0,tw-oat)
    burn=draw+loss+capacity_rate*np.diff(water)
    energy=rew[:,2:].sum(1)*.2
    idle=d.sum(1)==0
    def tank(target):
        # Fix room loads and use original water duty before clipping. Report
        # infeasible pressure separately. These estimates assume no unmet heat.
        tr=np.zeros(8641);tr[0]=water[0]
        for i in range(8640):
            tr[i+1]=max(tr[i]-(draw[i]+ua*max(tr[i]-oat[i],0))/capacity_rate,
                        min(tr[i]+2.5,target[i]))
        need=v*np.sqrt(wp[:,None])*(tw[:,None]-air)/(tr[:-1,None]-air)
        required=np.maximum(.001,need.max(1)**2)
        pump=required*1e5/.98*.00003*need.sum(1)
        standing=ua*np.maximum(0,tr[:-1]-oat)
        return dict(pressure_violations=int((required>20.001).sum()),peak_pressure=float(required.max()),
                    storage=float(np.mean(g*capacity_rate*(np.diff(water)-np.diff(tr)))),
                    standing=float(np.mean(g*(loss-standing))),pump_extra=float(np.mean(e*(pump-pump0))),
                    net=float(np.mean(g*(loss-standing+capacity_rate*(np.diff(water)-np.diff(tr)))+e*(pump0-pump))),
                    end_temp=float(tr[-1]),max_temp_delta=float(np.max(abs(water-tr))))
    refit=tank(tset)
    # Retrospective, fixed-load sensitivity. No new policy commands produced.
    def trailing(series, count, op, init):
        return op(np.lib.stride_tricks.sliding_window_view(
            np.pad(series,(count-1,0),constant_values=init),count),axis=1)
    cold=trailing(oat,288,np.min,999.)
    p_equiv=wp*((tw-290)/60)**2
    peak=trailing(p_equiv,12,np.max,0.)
    warmup=np.zeros(len(wp),bool)
    soon=sensor('comfort_mode_soon')>.5
    ticks=np.rint(np.arctan2(sensor('hod_sin_000'),sensor('hod_cos_000'))*288/(2*np.pi)).astype(int)%288
    opening=None
    for i in range(len(wp)):
        if not comfort[i] and soon[i] and (i==0 or not soon[i-1]):
            opening=(ticks[i]+12)%288
        # Conservatively reserve even on weekends in this diagnostic.
        warmup[i]=opening is None or -36<=((ticks[i]-opening+144)%288)-144<24
    target=np.minimum(tset,np.where((cold<269)|((cold<282)&warmup)|(peak>1.),350.,
                           np.where(peak>.1,330.,310.)))
    variable=tank(target)
    water_only=tank(np.minimum(tset,np.where(cold>=282,310.,350.)))
    terminal=target.copy()
    terminal[-1]=310.
    last=tank(terminal)
    low=tset.copy()
    low[-1]=310.
    final_step=tank(low)
    # Water setpoint sensitivity to balancing pump power vs standing loss.
    # P(T) approx P(T0) [(T0-290)/(T-290)]^3 for fixed coil draw.
    # A trailing maximum guards the response to recent loads.
    marginal=290+(3*2*pump0*(tw-290)**3/ua)**.25
    reserve=290+(tw-290)*np.sqrt(wp/10)
    load_target=trailing(np.maximum(marginal,reserve),6,np.max,0.)
    adaptive=np.minimum(tset,np.where((cold<269)|((cold<282)&warmup),350.,
                                  np.clip(load_target,310.,350.)))
    adaptive[-1]=310.
    balanced=tank(adaptive)
    candidate_end=comfort[:-1]&~soon[:-1]
    last_hour_step=np.zeros(len(wp),int)
    for i in range(len(wp)):
        if candidate_end[i]: last_hour_step[i]=1+(last_hour_step[i-1] if i else 0)
    assert np.array_equal(np.where(last_hour_step==12)[0],close)

    return dict(pair=ref['pair'],score=score,source=str(path.relative_to(root)),sha=ref['raw_sha256'],
                n350=int((tset>349).sum()),pump_steps=int(d[:,-1].sum()),peak_pressure=float(wp.max()),
                oat_min=float(oat.min()),closing_count=len(close),closing_comfort=float(rew[close,1].sum()*.6),
                closing_people_plus2=float(sensor('num_occupants')[close+2].max()),
                closing_gross=float(energy[close].sum()/8640),
                closing_ex_standing=float((energy-g*loss)[close].sum()/8640),
                last36_comfort=float(rew[-36:,1].sum()*.6),
                idle_mae=float(np.mean(abs(energy[idle]-burn[idle]*g[idle]))),
                balanced=balanced,final_step=final_step,last=last,fit=refit, variable=variable,water_only=water_only, static={k:tank(np.minimum(tset,k)) for k in [310,320,330,340]})

rows=[]
for folder in ['v108-combined-allocation-20261211','v111-measured-panel-20261211']:
    for path in sorted((out.parent/folder).glob('*.npz')):
        row=analyze(path)
        if row: rows.append(row)
dev=[r for r in rows if r['pair'][0] in ('building_train_7','building_train_8')]
assert len(dev)==10
summary=dict(balanced=np.mean([r['balanced']['net'] for r in dev]),last=np.mean([r['last']['net'] for r in dev]),one_step=np.mean([r['final_step']['net'] for r in dev]),variable=np.mean([r['variable']['net'] for r in dev]),water_only=np.mean([r['water_only']['net'] for r in dev]),development_mean=np.mean([r['score'] for r in dev]),
             closing_events=sum(r['closing_count'] for r in dev),
             closing_gross=np.mean([r['closing_gross'] for r in dev]),
             closing_ex_standing=np.mean([r['closing_ex_standing'] for r in dev]),
             last36_comfort_cases=sum(r['last36_comfort']>0 for r in dev))
print(summary)
for r in rows:
    print(r['pair'][1],round(r['fit']['max_temp_delta'],4),round(r['idle_mae']*1e6,3),round(r['closing_ex_standing']*1e6,1),
          [(k,round(r[k]['net']*1e6,2),r[k]['pressure_violations'],round(r[k]['peak_pressure'],3)) for k in ['last','balanced']])
(out/'budget.json').write_text(json.dumps(dict(summary=summary,rows=rows,
    scope='Retrospective V108 only. Fixed air, heat and trajectory assumptions. No new policy score. Pressure violations invalidate the corresponding fixed-load estimate.'),indent=2,default=int)+'\n')

