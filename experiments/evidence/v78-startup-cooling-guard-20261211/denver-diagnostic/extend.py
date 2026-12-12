import json,hashlib,sys,datetime,re
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');O=Path('/tmp/v65-denver-diagnostic');sys.path.insert(0,str(R))
from smart_buildings.learning.layout_recovery_policy import LayoutRecoveryPolicy,layout_inputs,recovery_prediction
from smart_buildings.learning.selective_recovery_policy import recovery_features
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=read(O/'report.json');states=read(O/'states.json');D=R/'experiments/evidence/v65-layout-transfer-20261211';B=R/'results/vacancy-thermal-20261208/full-building_train_7-denver_5';m=read(B/'metadata.json');p=LayoutRecoveryPolicy(m['meta'],None,m['config'],recovery_model=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json'),**r['policy_options'])
with np.load(D/'dev-denver_5-candidate.npz') as z:obs,aa,dd,rr=[z[k] for k in ('observations','actions','discrete','reward')]
with np.load(B/'trajectory.npz') as z:bo,ba,bd,br=[z[k] for k in ('observations','actions','discrete','reward')]
with np.load(O/'replayed_state.npz') as z:bands=z['effective_bands']
mode=obs[:,p.comfort_now_idx]>.5;count=obs[:,p.occupancy_index]*p.occupancy_std+p.occupancy_mean;temp=obs[:,p.t_indices].astype(float)*p._zone_std+p._zone_mean;bt=bo[:,p.t_indices].astype(float)*p._zone_std+p._zone_mean;loids=[z['lo_idx'] for z in p.zones];hiids=[z['hi_idx'] for z in p.zones];delta=(rr[:,1:]-br[:,1:])*[.6,.2,.2]
config=R/'smart_buildings/training_scenarios/building_train_7/denver_5/config.gin';start=re.search(r"^start_timestamp = '([^']+)'",config.read_text(),re.M).group(1);start=datetime.datetime.fromisoformat(start)
def timestamp(t):return (start+datetime.timedelta(minutes=5*int(t))).isoformat()
# Confirm encoded clock matches configured naive timestamps. Schedule treats naive timestamps by UTC localization.
hour=np.arctan2(obs[:,p.hod_sin_idx],obs[:,p.hod_cos_idx])%(2*np.pi)*24/(2*np.pi)
assert max(abs(((np.array([(start+datetime.timedelta(minutes=5*i)).hour+(start+datetime.timedelta(minutes=5*i)).minute/60 for i in range(len(obs))])-hour+12)%24)-12))<1e-5
for e in r['openings']:e['simulation_timestamp']=timestamp(e['open_step'])
for x in r['worst_comfort_calls']:x['simulation_timestamp']=timestamp(x['step'])
for issue in r['issues']:
    t=issue['step'];prior=np.flatnonzero(mode[1:t]&mode[:t-1])+1;window=obs[prior[-1],loids].astype(float);x=recovery_features(p,obs[t-288:t+1],aa[t-288:t],dd[t-288:t],window,issue['since_last_closing']);pred=recovery_prediction(p.recovery_model,layout_inputs(x,p.layout));selected=pred>=.5
    for g in p.groups:
        if np.median(pred[g])<.5:selected[g]=False
    np.testing.assert_equal(pred.min(),issue['prediction_min']);np.testing.assert_equal(pred.max(),issue['prediction_max']);assert [p.zones[j]['vav_id'] for j in np.flatnonzero(selected)]==issue['selected_rooms']
    issue.update(simulation_timestamp=timestamp(t),current_outdoor=float(obs[t,p.ahu_controllers[0]['oat_idx']]),prior_occupied_lower=window.tolist(),current_temperatures=temp[t].tolist(),current_raw_cold_deficit=(window-temp[t]).tolist(),model_predictions=pred.tolist(),simple_current_deficit_selected_rooms=[],room_order=[z['vav_id'] for z in p.zones])
    simple=window-temp[t]>=.5
    for g in p.groups:
        if np.median((window-temp[t])[g])<.5:simple[g]=False
    issue['simple_current_deficit_selected_rooms']=[p.zones[j]['vav_id'] for j in np.flatnonzero(simple)];opening=t+24
    issue['following_opening_mean_observed_cold_deficit']=np.maximum(obs[opening+1:opening+7,loids]-temp[opening+1:opening+7],0).mean(0).tolist();issue['following_opening_mean_observed_hot_deficit']=np.maximum(temp[opening+1:opening+7]-obs[opening+1:opening+7,hiids],0).mean(0).tolist()
# All long-vacancy openings, regardless of eligibility under cold guard, get t-24 preopening telemetry.
longdetails=[]
for e in r['openings']:
    if e['hours_since_last_positive_count'] is None or e['hours_since_last_positive_count']<36:continue
    t=e['open_step']-24
    if t<288:continue
    prior=np.flatnonzero(mode[1:t]&mode[:t-1])+1;window=obs[prior[-1],loids].astype(float);priorclose=np.flatnonzero(mode[:t-1]&~mode[1:t])+1;age=t-int(priorclose[-1]);x=recovery_features(p,obs[t-288:t+1],aa[t-288:t],dd[t-288:t],window,age);pred=recovery_prediction(p.recovery_model,layout_inputs(x,p.layout));oat=float(obs[t,p.ahu_controllers[0]['oat_idx']]);cold_guard=oat<float(np.median(window))-4
    longdetails.append(dict(opening_step=e['open_step'],opening_timestamp=timestamp(e['open_step']),pre2h_step=t,pre2h_timestamp=timestamp(t),hours_since_count=e['hours_since_last_positive_count'],cold_oat_guard=cold_guard,outside_temperature=oat,threshold=float(np.median(window))-4,model_issue_actually_emitted=any(i['step']==t for i in r['issues']),model_predictions_diagnostic_only=pred.tolist(),current_raw_cold_deficit=(window-temp[t]).tolist(),model_group_medians=[float(np.median(pred[g])) for g in p.groups],raw_deficit_group_medians=[float(np.median((window-temp[t])[g])) for g in p.groups],first60min_comfort_delta=e['first60min']['episode_comfort_delta'],candidate_observed_mean_cold_deficit=e['candidate_mean_measured_cold_deficit'],candidate_observed_mean_hot_deficit=e['candidate_mean_measured_hot_deficit']))
# Timelines at worst mornings. Capture both sides of the real zero->positive count transition.
timelines=[]
for opening in [864,6336,6624,8352]:
    close=min(opening+20,len(aa));positive=np.flatnonzero(count[opening:close]>1e-8);first=int(opening+positive[0]) if len(positive) else None;rows=[]
    for t in range(max(0,opening-2),close):
        rows.append(dict(step=t,timestamp=timestamp(t),count_current=float(count[t]),count_next_sensor=float(count[t+1]),count_two_calls_later=float(count[t+2]) if t+2<len(count) else None,comfort_now=bool(mode[t]),candidate_observed_vacant=states[t]['observed_vacant'],candidate_preparing=states[t]['preparing'],candidate_extra_floor=states[t]['floor_reduction'],candidate_risk_changed=states[t]['risk_changes'],candidate_AHUs_running=int(dd[t,[c['run_discrete_idx'] for c in p.ahu_controllers]].sum()),baseline_AHUs_running=int(bd[t,[c['run_discrete_idx'] for c in p.ahu_controllers]].sum()),candidate_reward_comfort=float(rr[t,1]*.6),baseline_reward_comfort=float(br[t,1]*.6),comfort_delta=float(delta[t,0]),candidate_band_lower_min=float(bands[t,:,0].min()),candidate_band_upper_max=float(bands[t,:,1].max()),candidate_measured_hot_deviation_mean=float(np.maximum(temp[t+1]-obs[t+1,hiids],0).mean()),baseline_measured_hot_deviation_mean=float(np.maximum(bt[t+1]-bo[t+1,hiids],0).mean())))
    timelines.append(dict(opening_step=opening,opening_timestamp=timestamp(opening),first_positive_sensor=first,rows=rows))
countzero=(count[:-1]<=1e-8);vac=np.array([s['observed_vacant'] for s in states]);positivefuture=count[2:]>1e-8;positivefuture=np.r_[positivefuture,False]
selections={'zero_current_count':countzero,'zero_current_and_vacant':countzero&vac,'zero_current_vacant_positive_two_calls_later':countzero&vac&positivefuture,'vacant_first_hour_after_open':vac&np.array([any(e['open_step']<=t<e['open_step']+12 for e in r['openings']) for t in range(len(aa))])}
extra={}
for k,mask in selections.items():v=delta[mask].sum(0)/8640;extra[k]=dict(calls=int(mask.sum()),episode_component_delta=v.tolist(),episode_loss_delta=float(v.sum()))
r['calendar']={'configured_start_timestamp':start.isoformat(),'simulation_timestamp_timezone':'naive, from fixed config; encoded participant hour checked against every row','setpoint_schedule_naive_handling':'SetpointSchedule localizes naive input asUTC, so observed opening at encoded06:00 is authoritative. Current environment time_zone metadata is US/Pacific, but no conversion applied to the raw simulator clock for these labels.','source_config_sha256':sha(config)}
r['long_vacancy_pre2h_diagnostics']=longdetails;r['startup_timelines']=timelines;r['count_vacancy_partitions']=extra
r['source_count_reward_interval_review']={'sensor':'SimulatorBuilding.num_occupants sums room average occupancy over[current_timestamp-5min,current_timestamp) and casts total toint.','reward':'Simulator._get_zone_reward_info queries occupancy over[current_timestamp,current_timestamp+5min). Environment.step first advances time by5min, then creates observation and computes reward. Thus current o[t] sensor covers[t-5,t), while step reward is occupancy-weighted over[t+5,t+10).','implication':'A first arrival can produce positive official comfort penalty while both current and next observed aggregatecount arezero. The pipeline requires reasoning about two-call latency around arrivals. This review reads existing behavior, does not change simulator/reward.','source_hashes':{str(f.relative_to(R)):sha(f) for f in [R/'smart_buildings/smart_control/simulator/simulator_building.py',R/'smart_buildings/smart_control/simulator/simulator.py',R/'smart_buildings/smart_control/environment/environment.py']}}
r['diagnostic_conclusion']={'model':'Only1 cold recoveryissue, zero selectedrooms and zero riskbandchanges. At thatissue current rawcolddeficit also selects0 under identical groupmedian threshold. No currentdeficit-versusML action difference there. Other inspected longvacancy dates fail the coldOATguard and observed opening errors arehot.','floor':'4300activefloorcalls have exactly0 component differences during thosecalls. Extraheatingfloor is0 on worstcalls. This does not establish absence of carryover without matched ablation.','dominant_observed_failure':'Morning hot excursions occur while candidate observed_vacant=True with effective upperband312.9K. V22 grace12 continues conditioning during these earlyemptycalls; candidate grace3 relaxes after3. Existing reward weights occupancy from a later interval than the sensor, producing large earlyarrival penalties.','causal_limit':'Same-history intervention or official matched feedback ablation needed to estimate the effect of restoringstartupgrace. No percentages should be credited causally toindividual changes from this partitioning alone.'}
(O/'report.json').write_text(json.dumps(r,indent=2)+'\n');print('extended report',O/'report.json');print('count partitions',extra)
for e in timelines:print('startup',e['opening_step'],'firstpositive',e['first_positive_sensor'],[(x['step'],x['count_current'],x['candidate_observed_vacant'],x['candidate_AHUs_running'],x['baseline_AHUs_running'],x['comfort_delta']) for x in e['rows'] if x['comfort_delta']>.01])
for l in longdetails:print('long',l['opening_timestamp'],l['cold_oat_guard'],l['outside_temperature'],l['model_issue_actually_emitted'],l['candidate_observed_mean_hot_deficit'])
