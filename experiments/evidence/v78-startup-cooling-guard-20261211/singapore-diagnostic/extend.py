"""Account Singapore6 local feedback failure using observed control state."""
import json,hashlib,sys,copy
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');O=Path('/tmp/v65-singapore-diagnostic');sys.path.insert(0,str(R))
from smart_buildings.learning.layout_recovery_policy import LayoutRecoveryPolicy
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=read(O/'report.json');states=read(O/'states.json');folder=R/'experiments/evidence/v65-layout-transfer-20261211';base=R/'results/vacancy-thermal-20261208/full-building_train_7-singapore_6';m=read(base/'metadata.json')
p=LayoutRecoveryPolicy(m['meta'],None,m['config'],recovery_model=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json'),**r['policy_options'])
with np.load(folder/'dev-singapore_6-candidate.npz') as z:o,a,d,rew=[z[k] for k in ('observations','actions','discrete','reward')]
with np.load(base/'trajectory.npz') as z:bo,ba,bd,br=[z[k] for k in ('observations','actions','discrete','reward')]
with np.load(O/'replayed_state.npz') as z:bands=z['effective_bands']
n=len(a);weights=np.array([m['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum();delta=(rew[:,1:]-br[:,1:])*weights
np.testing.assert_allclose(-rew[:,0],rew[:,1:]@weights,rtol=0,atol=1e-7)
mode=o[:-1,p.comfort_now_idx]>.5;count=o[:,p.occupancy_index]*p.occupancy_std+p.occupancy_mean
current=count[:-1];following=count[1:];two=np.r_[count[2:],np.nan]
vac=np.array([x['observed_vacant'] for x in states]);margin=np.array([x['margin_context'] for x in states]);cal=np.array([x['calibrated_zone_calls']>0 for x in states])
first=np.zeros(n,bool);opening_index=np.full(n,-1);opens=np.flatnonzero(mode[1:]&~mode[:-1])+1
for origin in opens:
 first[origin:min(origin+12,n)]=True
 end=origin+1
 while end<n and mode[end]:end+=1
 opening_index[origin:end]=origin
T=o[:,p.t_indices].astype(float)*p._zone_std+p._zone_mean;BT=bo[:,p.t_indices].astype(float)*p._zone_std+p._zone_mean
loids=[z['lo_idx'] for z in p.zones];hiids=[z['hi_idx'] for z in p.zones]

def contribution(mask):
 mask=np.asarray(mask,bool);v=delta[mask].sum(0)/n
 return dict(calls=int(mask.sum()),episode_comfort_delta=float(v[0]),episode_energy_delta=float(v[1]),episode_carbon_delta=float(v[2]),episode_total_delta=float(v.sum()),share_of_net_comfort_delta=float(v[0]/delta[:,0].mean()))

masks={'first12_after_open':first,'rest_of_episode':~first,'first12_vacant':first&vac,'first12_not_vacant':first&~vac,
 'first12_margin_context':first&margin,'margin_context_all':margin,'calibrated_band_changed':cal,
 'vacant_current_count0':vac&(current<=1e-8),'vacant_current_count0_positive_count_tplus2':vac&(current<=1e-8)&(two>1e-8),
 'vacant_current_and_next_count0_positive_count_tplus2':vac&(current<=1e-8)&(following<=1e-8)&(two>1e-8),
 'first12_vacant_count0_positive_tplus2':first&vac&(current<=1e-8)&(two>1e-8),
 'first12_vacant_count0_zero_tplus2':first&vac&(current<=1e-8)&(two<=1e-8),
 'outside_first12_calibrated_change':~first&cal}
partitions={key:contribution(value) for key,value in masks.items()}


def call(t):
 # At issue t the room sensor reports startt-1. o[t+1] is physicalstartt,
 # and o[t+2] is matured physicalendt, used only for retrospectivegrading.
 k=min(t+2,len(o)-1)
 lo=o[k,loids];hi=o[k,hiids];blo=bo[k,loids];bhi=bo[k,hiids]
 cold=np.maximum(lo-T[k],0);hot=np.maximum(T[k]-hi,0);bcold=np.maximum(blo-BT[k],0);bhot=np.maximum(BT[k]-bhi,0)
 order=np.argsort(hot+cold-bhot-bcold)[::-1][:5]
 return dict(step=int(t),open_step=int(opening_index[t]),calls_since_open=int(t-opening_index[t]) if opening_index[t]>=0 else None,
  count_current=float(current[t]),count_next=float(following[t]),count_two_calls_later=None if np.isnan(two[t]) else float(two[t]),
  comfort_flag=bool(mode[t]),state=states[t],weighted_comfort_candidate=float(rew[t,1]*weights[0]),weighted_comfort_baseline=float(br[t,1]*weights[0]),weighted_component_delta=delta[t].tolist(),episode_comfort_delta=float(delta[t,0]/n),
  candidate_AHUs_on=int(d[t,:p.n_ahu].sum()),baseline_AHUs_on=int(bd[t,:p.n_ahu].sum()),effective_lower_min=float(bands[t,:,0].min()),effective_upper_max=float(bands[t,:,1].max()),
  actual_end_candidate_cold_mean=float(cold.mean()),actual_end_candidate_hot_mean=float(hot.mean()),actual_end_baseline_cold_mean=float(bcold.mean()),actual_end_baseline_hot_mean=float(bhot.mean()),
  rooms=[dict(room=p.zones[j]['vav_id'],candidate_end_K=float(T[k,j]),baseline_end_K=float(BT[k,j]),reward_lower_sensor=float(lo[j]),reward_upper_sensor=float(hi[j]),candidate_cold=float(cold[j]),candidate_hot=float(hot[j]),baseline_cold=float(bcold[j]),baseline_hot=float(bhot[j]),effective_upper=float(bands[t,j,1])) for j in order])

worst=[call(int(t)) for t in np.argsort(delta[:,0])[::-1][:30]]
events=[]
for origin in opens:
 rows=[call(t) for t in range(int(origin),min(int(origin)+14,n))]
 mask=(np.arange(n)>=origin)&(np.arange(n)<origin+12)
 positive=np.flatnonzero(count[origin:origin+20]>1e-8)
 events.append(dict(open_step=int(origin),first_positive_sensor=None if not len(positive) else int(origin+positive[0]),first12=contribution(mask),rows=rows))
selected=np.flatnonzero(masks['vacant_current_count0_positive_count_tplus2'])
comparison=dict(selected_steps=selected.tolist(),all_margin_context_false=bool((~margin[selected]).all()),all_calibrated_change_false=bool((~cal[selected]).all()),all_candidate_AHUs_off=bool((d[selected,:p.n_ahu].sum(1)==0).all()),baseline_AHUs_on=bd[selected,:p.n_ahu].sum(1).tolist(),grace_candidate=r['policy_options']['vacancy_grace_steps'],grace_v22=read(base/'summary.json')['options']['vacancy_grace_steps'])
r.update(count_alignment_partitions=partitions,first12_startup_events=events,worst_actual_end_comfort_calls=worst,early_arrival_comparison=comparison,
 alignment='At issue o[t], count covers pastinterval; reward afterstep weights futureinterval relative to observedcount. count[t+2] is retrospectivearrival evidence only. Room actualend is o[t+2] and trueendgrading unavailablelaststep. All mode/countselection usedonlytoaccount officialscore, notnewpolicy inputs.',
 diagnostic_limit='These partition the score difference between twoalready-evolved feedbacktrajectories. Actualcausality ofrestoredcoolingstartupgrace requires matchednewfeedback intervention. Earlymargincontext state shows whethercalibratedmargin changed atsamecalls but cannotexclude earlierthermalcarryover.',
 candidate_component_delta_from_own_raw_reward=delta.mean(0).tolist())
(O/'report.json').write_text(json.dumps(r,indent=2))
(O/'diagnostic-arrival-rows.json').write_text(json.dumps([call(int(t)) for t in selected],indent=2))
print(json.dumps({'partitions':partitions,'early_arrival_comparison':comparison,'worst':[{k:v for k,v in x.items() if k in ('step','count_current','count_next','count_two_calls_later','weighted_component_delta','candidate_AHUs_on','baseline_AHUs_on','effective_upper_max','actual_end_candidate_hot_mean','actual_end_candidate_cold_mean')} for x in worst[:5]]},indent=2))
