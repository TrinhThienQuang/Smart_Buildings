"""Read-only Singapore6 observation/phase accounting and exact command replay."""
import hashlib,json,sys,datetime
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=R/'experiments/evidence/v65-layout-transfer-20261211';O=Path('/tmp/v65-singapore-diagnostic');sys.path.insert(0,str(R))
from smart_buildings.learning.layout_recovery_policy import LayoutRecoveryPolicy,layout_inputs,recovery_prediction
from smart_buildings.learning.selective_recovery_policy import recovery_features

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
q=read(D/'dev-singapore_6-candidate.json');raw=D/'dev-singapore_6-candidate.npz';B=R/'results/vacancy-thermal-20261208/full-building_train_7-singapore_6';meta=read(B/'metadata.json');bs=read(B/'summary.json');assert sha(raw)==q['sha256'] and sha(B/'trajectory.npz')==q['baseline_sha256']==bs['trajectory_sha256'] and sha(B/'metadata.json')==bs['metadata_sha256']
modelpath=R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json';optionpath=R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json';opts=read(optionpath)['options'];model=read(modelpath)
p=LayoutRecoveryPolicy(meta['meta'],None,meta['config'],recovery_model=model,**opts)
with np.load(raw) as z:obs,aa,dd,rr=[z[k] for k in ('observations','actions','discrete','reward')]
with np.load(B/'trajectory.npz') as z:bo,ba,bd,br=[z[k] for k in ('observations','actions','discrete','reward')]
n=len(aa);nz=len(p.zones);assert n==8640
weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum();delta=(rr[:,1:]-br[:,1:])*weights
mode=obs[:-1,p.comfort_now_idx]>.5;soon=obs[:-1,p.comfort_soon_idx]>.5;count=obs[:-1,p.occupancy_index]*p.occupancy_std+p.occupancy_mean
hour=np.arctan2(obs[:-1,p.hod_sin_idx],obs[:-1,p.hod_cos_idx])%(2*np.pi)*24/(2*np.pi)
opens=np.flatnonzero(mode[1:]&~mode[:-1])+1;closes=np.flatnonzero(~mode[1:]&mode[:-1])+1
states=[];issues=[];band=np.full((n,nz,2),np.nan);index={z['vav_id']:i for i,z in enumerate(p.zones)};sched=[]
original_band=p._zone_sensor_band;original_schedule=p._effective_schedule_band
step=0

def getband(o,z,lo,hi):
    out=original_band(o,z,lo,hi);band[step,index[z['vav_id']]]=out;return out

def getschedule(o):
    out=original_schedule(o);sched.append(out);return out
p._zone_sensor_band=getband;p._effective_schedule_band=getschedule
for step in range(n):
    before={k:getattr(p,k) for k in ('risk_changes','floor_zone_calls','heating_timing_zone_calls','calibrated_zone_calls','band_corrections')};nissue=len(p.risk_issues)
    action=p.get_action(obs[step]);np.testing.assert_array_equal(action['continuous_action'],aa[step]);np.testing.assert_array_equal(action['discrete_action'],dd[step])
    state=dict(step=step,floor_reduction=float(p.floor_reduction),preparing=bool(p.preparing),remaining_hours=float(p.remaining_hours) if p.remaining_hours is not None else None,observed_vacant=bool(p.observed_vacant),empty_comfort_steps=int(p.empty_comfort_steps),margin_context=bool(p.margin_context),margin_session_samples=int(p.margin_session_samples),margin_steady_steps=int(p.margin_steady_steps),risk_origins=len(p.risk_origins),risk_issue=p.current_issue,phase=float(p.opening_phase) if p.opening_phase is not None else None,steps_since_presence=None if p.last_presence is None else step-p.last_presence)
    state['heating_margin_min']=None if p.heating_margins is None else float(p.heating_margins.min())
    state['cooling_margin_min']=None if p.cooling_margins is None else float(p.cooling_margins.min())
    for k,v in before.items():state[k]=int(getattr(p,k)-v)
    states.append(state)
    if len(p.risk_issues)>nissue:
        features=recovery_features(p,obs[step-288:step+1],aa[step-288:step],dd[step-288:step],p.recovery_window,step-p.last_closing)
        pred=recovery_prediction(p.recovery_model,layout_inputs(features,p.layout));selected=pred>=.5
        for group in p.groups:
            if np.median(pred[group])<.5:selected[group]=False
        issues.append(dict(step=step,day=step//288,hour=float(hour[step]),record=p.risk_issues[-1],since_last_presence=step-p.last_presence,since_last_closing=step-p.last_closing,prediction_min=float(pred.min()),prediction_median=float(np.median(pred)),prediction_max=float(pred.max()),selected_rooms=[p.zones[j]['vav_id'] for j in np.flatnonzero(selected)],active_origins=list(p.risk_origins),group_predictions=[dict(group=i,minimum=float(pred[g].min()),median=float(np.median(pred[g])),maximum=float(pred[g].max()),selected=int(selected[g].sum())) for i,g in enumerate(p.groups)]))
    if (step+1)%2880==0:print('Exact Singapore6 replay',step+1,flush=True)
# Effective allocator band adds0.25K when returned schedule comfortable/soon,0.1K otherwise.
sched=np.asarray(sched);allocator_margin=np.where(sched[:,2].astype(bool)|sched[:,3].astype(bool),.25,.1);effective=band.copy();effective[:,:,0]+=allocator_margin[:,None];effective[:,:,1]-=allocator_margin[:,None]
temp=obs[:,p.t_indices].astype(float)*p._zone_std+p._zone_mean;btemp=bo[:,p.t_indices].astype(float)*p._zone_std+p._zone_mean;loids=[z['lo_idx'] for z in p.zones];hiids=[z['hi_idx'] for z in p.zones]
lo=obs[:,loids];hi=obs[:,hiids];blo=bo[:,loids];bhi=bo[:,hiids]

def contribution(mask):
    mask=np.asarray(mask,bool);v=delta[mask].sum(0)/n
    return dict(calls=int(mask.sum()),episode_comfort_delta=float(v[0]),episode_energy_delta=float(v[1]),episode_carbon_delta=float(v[2]),episode_loss_delta=float(v.sum()),candidate_mean_loss=float(-rr[mask,0].mean()) if mask.any() else None,baseline_mean_loss=float(-br[mask,0].mean()) if mask.any() else None)

def range_mask(start,stop):return (np.arange(n)>=start)&(np.arange(n)<stop)
byday=[dict(day=d,**contribution(range_mask(d*288,(d+1)*288))) for d in range(30)]
byhour=[dict(encoded_clock_hour=h,**contribution((hour>=h)&(hour<h+1))) for h in range(24)]
first30=np.zeros(n,bool);first60=np.zeros(n,bool);first180=np.zeros(n,bool);pre60=np.zeros(n,bool);pre120=np.zeros(n,bool);events=[]
for t in opens:
    first30[t:min(t+6,n)]=True;first60[t:min(t+12,n)]=True;first180[t:min(t+36,n)]=True;pre60[max(0,t-12):t]=True;pre120[max(0,t-24):t]=True
    previous_closes=closes[closes<t];previous_occupied=np.flatnonzero(count[:t]>1e-8);lastpositive=int(previous_occupied[-1]) if len(previous_occupied) else None
    first=range_mask(t,min(t+6,n));ix=np.flatnonzero(first)
    ct=temp[ix+1];bt=btemp[ix+1];lower=lo[ix+1];upper=hi[ix+1]
    cold=np.maximum(lower-ct,0).mean(0);bcold=np.maximum(blo[ix+1]-bt,0).mean(0);hot=np.maximum(ct-upper,0).mean(0);bhot=np.maximum(bt-bhi[ix+1],0).mean(0);change=cold+hot-bcold-bhot;worst=np.argsort(change)[::-1][:8]
    start=max(0,t-24)
    events.append(dict(open_step=int(t),day=int(t//288),encoded_clock=float(hour[t]),hours_since_last_close=None if not len(previous_closes) else float((t-previous_closes[-1])/12),hours_since_last_positive_count=None if lastpositive is None else float((t-lastpositive)/12),first30min=contribution(first),first60min=contribution(range_mask(t,min(t+12,n))),pre2h=contribution(range_mask(start,t)),first3h=contribution(range_mask(t,min(t+36,n))),risk_changes_previous2h=int(sum(s['risk_changes'] for s in states[start:t])),floor_zone_calls_previous24h=int(sum(s['floor_zone_calls'] for s in states[max(0,t-288):t])),heating_timing_zone_calls_previous1h=int(sum(s['heating_timing_zone_calls'] for s in states[max(0,t-12):t])),preparing_calls_previous2h=int(sum(s['preparing'] for s in states[start:t])),selected_risk_issues=[i for i in issues if start<=i['step']<t],candidate_mean_measured_cold_deficit=float(cold.mean()),baseline_mean_measured_cold_deficit=float(bcold.mean()),candidate_mean_measured_hot_deficit=float(hot.mean()),baseline_mean_measured_hot_deficit=float(bhot.mean()),rooms_worse_first30=[dict(room=p.zones[j]['vav_id'],candidate_mean_cold_deficit=float(cold[j]),baseline_mean_cold_deficit=float(bcold[j]),candidate_mean_hot_deficit=float(hot[j]),baseline_mean_hot_deficit=float(bhot[j]),deficit_change=float(change[j])) for j in worst]))
partitions={'first30min_open':first30,'first60min_open':first60,'first3h_open':first180,'pre1h_open':pre60,'pre2h_open':pre120,'occupied_schedule':mode,'outside_occupied_schedule':~mode,'actual_positive_count':count>1e-8,'zero_count':count<=1e-8,'timed_floor_active':np.array([s['floor_reduction']>0 for s in states]),'risk_band_changed':np.array([s['risk_changes']>0 for s in states]),'heating_timing_changed':np.array([s['heating_timing_zone_calls']>0 for s in states]),'calibrated_margin_changed':np.array([s['calibrated_zone_calls']>0 for s in states])}
# Long-vacancy windows are defined causally at actual opening using past count, independent of model selection.
longs=[e for e in events if e['hours_since_last_positive_count'] is not None and e['hours_since_last_positive_count']>=36]
for label,minutes in [('long_vacancy_first30min',30),('long_vacancy_first3h',180),('regular_first30min',30),('regular_first3h',180)]:
    selected=longs if label.startswith('long') else [e for e in events if e not in longs];mask=np.zeros(n,bool)
    for e in selected:mask[e['open_step']:min(e['open_step']+minutes//5,n)]=True
    partitions[label]=mask
worstcalls=[]
for t in np.argsort(delta[:,0])[::-1][:30]:
    t=int(t);j=t+1;cd=np.maximum(lo[j]-temp[j],0)+np.maximum(temp[j]-hi[j],0);bdv=np.maximum(blo[j]-btemp[j],0)+np.maximum(btemp[j]-bhi[j],0);order=np.argsort(cd-bdv)[::-1][:5]
    worstcalls.append(dict(step=t,day=t//288,encoded_clock=float(hour[t]),component_delta=delta[t].tolist(),episode_comfort_contribution=float(delta[t,0]/n),state=states[t],rooms=[dict(room=p.zones[k]['vav_id'],candidate_temp=float(temp[j,k]),baseline_temp=float(btemp[j,k]),lower=float(lo[j,k]),upper=float(hi[j,k]),candidate_measured_deviation=float(cd[k]),baseline_measured_deviation=float(bdv[k]),effective_target_lower=float(effective[t,k,0]),effective_target_upper=float(effective[t,k,1])) for k in order]))
report=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pair=q['pair'],steps=n,exact_command_parity=True,replayed_commands=n,scope='Observed accounting of two evolved feedback trajectories and participant sensor diagnostics. Components are official weighted reward. Grouped differences are not causal attribution to individual interventions. Participant sensors are delayed; sampled rowt+1 is the next available sensor after actiont and not a privileged ground-truth label. Per-room occupancy unavailable, so room deficits do not allocate exact official comfort cost.',sources={str(p.relative_to(R)):sha(p) for p in [raw,B/'trajectory.npz',B/'metadata.json',modelpath,optionpath,R/'smart_buildings/learning/layout_recovery_policy.py',R/'smart_buildings/learning/timed_vacant_floor_policy.py']},policy_options=opts,zone_order=[z['vav_id'] for z in p.zones],groups=[g.tolist() for g in p.groups],summary=dict(candidate_score=q['score'],baseline_score=q['baseline'],gain=q['gain'],component_delta=delta.mean(0).tolist(),sum_component_delta=float(delta.mean(0).sum()),risk_issues=len(issues),risk_selected_rooms=sum(len(i['selected_rooms']) for i in issues),risk_changes=int(p.risk_changes),floor_zone_calls=int(p.floor_zone_calls),floor_active_days=sorted(p.floor_active_days),heating_timing_zone_calls=int(p.heating_timing_zone_calls),calibrated_zone_calls=int(p.calibrated_zone_calls),band_corrections=int(p.band_corrections)),issues=issues,partitions={k:contribution(v) for k,v in partitions.items()},days=byday,hours=byhour,openings=events,worst_comfort_calls=worstcalls)
np.savez_compressed(O/'replayed_state.npz',effective_bands=effective,states=np.array([[s['floor_reduction'],s['preparing'],s['risk_origins'],s['risk_changes'],s['floor_zone_calls'],s['heating_timing_zone_calls'],s['calibrated_zone_calls']] for s in states]),columns=np.array(['floor_reduction','preparing','risk_origins','risk_changes','floor_zone_calls','heating_timing_zone_calls','calibrated_zone_calls']))
report['state_trace_sha256']=sha(O/'replayed_state.npz');(O/'report.json').write_text(json.dumps(report,indent=2)+'\n');(O/'states.json').write_text(json.dumps(states)+'\n')
print(json.dumps(report['summary'],indent=2));print(json.dumps(report['partitions'],indent=2));print('Risk issues',issues,flush=True)
