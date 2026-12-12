import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import copy,json,sys,hashlib,inspect
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');sys.path.insert(0,str(R))
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy
D=Path('/tmp/baseline-command-forecast-audit')
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
pr=read(R/'experiments/evidence/v35-controlled-excitation-20261211/protocol.json')
ref=R/pr['reference_profile'];m=read(ref/'metadata.json');sources={str(ref/'trajectory.npz'):sha(ref/'trajectory.npz')}
assert sources[str(ref/'trajectory.npz')]==read(ref/'summary.json')['trajectory_sha256']
with np.load(ref/'trajectory.npz') as z: rootobs,aa,dd=z['observations'],z['actions'],z['discrete']
p=ThermalLoadPolicy(m['meta'],None,m['config'])
# Original fitdata only. Noheldout branch path is constructed or opened.
cases=[('v45',216,160),('v45',468,160),('v35',564,36),('v35',852,36),('v35',1140,36)]
snapshots={}
for t in range(max(o for _,o,_ in cases)+1):
 row=rootobs[t].astype(float);temperature=row[p.t_indices]*p._zone_std+p._zone_mean
 now,free=p._update(temperature)
 if t in {o for _,o,_ in cases}:
  a,oldobs=p.history[-1];g,ts,coil=p._physical(a,oldobs,temperature)
  last_q=coil+g*(ts-now)
  snapshots[t]=dict(obs=row.copy(),delayed=temperature.copy(),now=now.copy(),delta=now-temperature,
                    previous_net_q=last_q.copy(),matured_net_q=p.previous_q.copy(),theta=p.theta.copy(),
                    linear_drift=np.clip((temperature-(rootobs[t-6,p.t_indices].astype(float)*p._zone_std+p._zone_mean))/6,-.25,.25))
 p.history.append((dict(continuous_action=aa[t],discrete_action=dd[t]),row.copy()))


def predict(raw,steps,state,method):
 obs=state['obs'].copy();temperature=state['now'].copy();delta=state['delta'].copy();q=state['previous_net_q'].copy()
 aa,bb,cc=state['theta'].T;start,end,channels=[],[],[]
 for j in range(steps):
  command=dict(continuous_action=raw['actions'][j],discrete_action=raw['discrete'][j])
  if method=='linear':temperature=state['delayed']+(j+1)*state['linear_drift']
  g,supply,coil=p._physical(command,obs,temperature)
  next_temp=(state['delayed']+(j+2)*state['linear_drift'] if method=='linear' else
            (temperature+aa*delta+bb*(coil+g*supply-q)/1000+cc)/(1+bb*g/1000))
  start.append(temperature.copy());end.append(next_temp.copy());channels.append(np.stack((coil,g*(supply-next_temp)))/1000)
  delta=next_temp-temperature;temperature=next_temp;q=coil+g*(supply-next_temp)
 return dict(start=np.asarray(start),end=np.asarray(end),power_kw=np.asarray(channels))


def metric(error):
 return dict(rmse=float(np.sqrt(np.mean(error**2))),p95=float(np.quantile(abs(error),.95)),max_abs=float(abs(error).max()))

results=[];all_errors={method:{h:{key:[] for key in ('temperature','coil','air')} for h in (6,12)} for method in ('linear','arx')}
for family,origin,steps in cases:
 folder=(R/f'experiments/evidence/v45-orthogonal-spatial-20261211/origin-{origin}' if family=='v45' else R/f'results/v35-controlled-excitation-20261211/origin-{origin}')
 file=folder/'baseline.npz';digest=sha(file)
 expected=(read(R/'experiments/evidence/v45-orthogonal-spatial-20261211/report.json')['rows'][str(origin)]['sha256']['baseline.npz'] if family=='v45' else read(folder/'summary.json')['branch_hashes']['baseline'])
 assert digest==expected;sources[str(file)]=digest
 with np.load(file) as z:raw={key:z[key] for key in z.files}
 np.testing.assert_array_equal(raw['observations'][0],rootobs[origin])
 state=snapshots[origin]
 predictions={method:predict(raw,steps,state,method) for method in ('linear','arx')}
 # Causalitycheck mutates every future sensor, including outcome temperatures.
 changed=copy.deepcopy(raw);changed['observations'][1:]=1234
 for method in predictions:
  alt=predict(changed,steps,state,method)
  for key in alt:np.testing.assert_array_equal(alt[key],predictions[method][key])
 temps=raw['observations'][:,p.t_indices].astype(float)*p._zone_std+p._zone_mean
 true_start,true_end=temps[1:steps+1],temps[2:steps+2]
 actual=[]
 for j in range(steps):
  command=dict(continuous_action=raw['actions'][j],discrete_action=raw['discrete'][j])
  g,supply,coil=p._physical(command,raw['observations'][j],true_start[j])
  actual.append(np.stack((coil,g*(supply-true_end[j])))/1000)
 actual=np.asarray(actual)
 metrics={}
 for method,pred in predictions.items():
  metrics[method]={}
  for h in (6,12):
   ee=dict(temperature=pred['end'][:h]-true_end[:h],coil=pred['power_kw'][:h,0]-actual[:h,0],air=pred['power_kw'][:h,1]-actual[:h,1])
   metrics[method][str(h)]={key:metric(error) for key,error in ee.items()}
   for key,error in ee.items():all_errors[method][h][key].append(error)
 result=dict(family=family,origin=origin,metrics=metrics,initial_now_error=metric(state['now']-true_start[0]),
             q_tminus1_vs_matured_q_tminus2_rms_kw=float(np.sqrt(np.mean(((state['previous_net_q']-state['matured_net_q'])/1000)**2))))
 results.append(result)
 np.savez_compressed(D/f'{family}-{origin}.npz',**{f'{name}_{key}':value for name,pred in predictions.items() for key,value in pred.items()},actual_start=true_start,actual_end=true_end,actual_power_kw=actual,**{f'initial_{key}':value for key,value in state.items()})
 print(family,origin,metrics,flush=True)
pooled={}
for h in (6,12):
 pooled[str(h)]={method:{key:metric(np.concatenate(errors)) for key,errors in all_errors[method][h].items()} for method in ('linear','arx')}
 pooled[str(h)]['arx_relative_reduction']={key:1-pooled[str(h)]['arx'][key]['rmse']/pooled[str(h)]['linear'][key]['rmse'] for key in ('temperature','coil','air')}
for cls in ThermalLoadPolicy.__mro__:
 if cls is object:continue
 file=Path(inspect.getsourcefile(cls));sources[str(file)]=sha(file)
assert all(sha(f)==digest for f,digest in sources.items())
report=dict(scope='Trainonly5originalfitorigins. Prescribedbaseline actuatorplans andissue-heldwater/OAT. CausalparentRLS<=origin. Futureobservations gradingonly, mutationinvariance passes. No new parameters, model, simulator or controlscore.',
 historical_distinction='V23conditionalhorizon usedlegacyARX afterday7 onfeedbackprofiles with truefutureexogenous. V37 was one-stepobserver comparison. This test compares abruptscriptedfitbranches withissueheldforcing andV73/V74linearbaseline.',
 snapshot_alignment='After_update(t), history[-1] is commandt-1, qprevious reconstructed atoriginestimatednow. p.previous_q is maturedcommandt-2 and is not substituted into recurrence.',
 rows=results,pooled=pooled,sources=sources,script_sha256=sha(Path(__file__)),held_branches_read=False,actual_reward_gain=False)
(D/'report.json').write_text(json.dumps(report,indent=2));print('pooled',json.dumps(pooled),flush=True)
