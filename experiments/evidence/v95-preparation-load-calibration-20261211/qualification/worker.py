"""Frozen V95 train/stress/development qualification with exact reuse or feedback."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,importlib.util,json,random,datetime
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');Q=Path(__file__).resolve().parent;D=Q.parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(D),str(V78),str(R/'scripts'),str(R)]
from assess_predictive_trials import read,write,sha,assert_reward_reconstruction
import run as trial
spec=importlib.util.spec_from_file_location('canonical_v78_transfer',V78/'transfer-control/transfer_runner.py');canonical=importlib.util.module_from_spec(spec);spec.loader.exec_module(canonical)
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment,validate_action
from harness import json_metadata
KEYS=['observations','actions','discrete','reward']


def raw(path):
 with np.load(path) as z:return [z[k] for k in KEYS]


def case(stage,index):
 if stage=='train':
  parent=read(V78/'train/full-panel.json')['rows'][index];b,w=parent['pair'];meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json')
  src=Path(parent['source']);assert sha(src)==parent['source_hash']
  return dict(name=w,pair=[b,w],metadata=meta,steps=8640,config=R/f'smart_buildings/training_scenarios/{b}/{w}/config.gin',parent=parent,parent_source=src,parent_receipt=V78/f'train/full-{w}.json',baseline=parent['references']['v22'][0],aligned=parent['references']['aligned'][0])
 item=canonical.case(stage,index);name=item['name'];parent=read(V78/f'transfer/{stage}-{name}-candidate.json');src=Path(parent['source'])
 assert sha(src)==parent['sha256'] and parent['steps']==item['steps'] and parent['config_sha256']==sha(item['config'])
 assert parent['baseline_sha256']==item['baseline_sha256'] and parent['baseline']==float(-item['baseline_reward'][:,0].mean())
 return dict(name=name,pair=[item['building'],item['weather']],metadata=item['metadata'],steps=item['steps'],config=item['config'],parent=parent,parent_source=src,parent_receipt=V78/f'transfer/{stage}-{name}-candidate.json',baseline=parent['baseline'],aligned=None)


def check_sources():
 trial.check()
 for path,digest in read(Q/'manifest.json').items():assert sha(Path(path))==digest,path


def validate(tape,item):
 canonical.validate_tape(tape,item['steps'],item['metadata'])
 parent=raw(item['parent_source']);canonical.exogenous_match(tape[0],parent[0],item['metadata'])


def adjudicate(stage,rows):
 base=np.array([r['baseline'] for r in rows]);new=np.array([r['score'] for r in rows]);delta=new-base
 gain=float(1-new.sum()/base.sum());wins=int((delta<0).sum());worst=float((new/base-1).max());loo=max(float(np.delete(delta,j).mean()) for j in range(len(rows)))
 if stage=='train':
  g=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['gate'];aligned=np.array([r['aligned'] for r in rows])
  checks=dict(gain=gain>=g['minimum_mean_score_reduction'],wins=wins>=g['minimum_pair_wins'],regression=worst<=g['maximum_pair_relative_regression'],aligned_regression=float((new/aligned-1).max())<=g['maximum_pair_relative_regression_vs_aligned'],loo=loo<=g['worst_leave_one_out_mean_delta_max'])
 elif stage=='stress':checks=dict(regression=worst<=.05)
 else:checks=dict(gain=gain>=.10,wins=wins>=8,regression=worst<=.03,loo=loo<=0.)
 return dict(rows=rows,gain=gain,wins=wins,worst_relative_regression=worst,worst_loo=loo,criteria=checks,passes=all(checks.values()),scope='Previously reused local qualification; no Kaggle score or certainty follows.')


def prerequisites(stage):
 report=read(D/'report.json');assert report['integrity_passes'] and report['passes_screen']
 assert read(D/'forecast-verification.json')['passes']
 bindings={str(D/'report.json'):sha(D/'report.json'),str(D/'forecast-verification.json'):sha(D/'forecast-verification.json')}
 for previous in ([] if stage=='train' else ['train'] if stage=='stress' else ['train','stress']):
  panel=read(Q/f'{previous}-panel.json');assert panel['passes'] and adjudicate(previous,panel['rows'])==panel
  for row in panel['rows']:assert sha(Path(row['source']))==row['sha256']
  bindings[str(Q/f'{previous}-panel.json')]=sha(Q/f'{previous}-panel.json')
 return bindings


def prepare():
 assert not (Q/'manifest.json').exists()
 bindings=dict(read(D/'manifest.json'))
 bindings.update(read(V78/'transfer-control/transfer-manifest.json'))
 for name in ['worker.py','driver.py','protocol.json']:bindings[str(Q/name)]=sha(Q/name)
 bindings[str(D/'verify_forecast.py')]=sha(D/'verify_forecast.py')
 for stage,size in [('train',5),('stress',8),('dev',10)]:
  for index in range(size):
   item=case(stage,index)
   for p in [item['config'],item['parent_source'],item['parent_receipt']]:bindings[str(p)]=sha(p)
 write(Q/'manifest.json',bindings);check_sources();print('Prepared full qualification',len(bindings),flush=True)


def simulate(item):
 random.seed(42);np.random.seed(42);meta=item['metadata'];env=load_hybrid_environment(item['config']);env.metrics_path=None
 facing=create_building_meta_data(env,item['config'].parent);assert json.loads(json.dumps(facing,default=json_metadata))==meta['meta']
 p=trial.build(meta,env.action_spec());current,_=env.reset(seed=42);parent=raw(item['parent_source']);np.testing.assert_array_equal(current,parent[0][0])
 observations=[current.copy()];actions=[];discrete=[];rewards=[];official=env.reward_function.compute_reward
 def capture(info):
  reward=official(info);rewards.append([reward.agent_reward_value,-reward.normalized_productivity_regret,reward.normalized_energy_cost,reward.normalized_carbon_emission]);return reward
 env.reward_function.compute_reward=capture
 names=meta['meta']['observation_field_names'];ex=[i for i,n in enumerate(names) if n.startswith(('hod_','dow_')) or n in ('comfort_mode_now','comfort_mode_soon','num_occupants') or 'outside_air_temperature' in n]
 for t in range(item['steps']):
  cmd=p.get_action(current);a,d=cmd['continuous_action'],cmd['discrete_action'];assert np.isfinite(a).all() and (abs(a)<=1).all() and np.isin(d,[0,1]).all()
  current,reward,term,trunc,_=env.step(validate_action(cmd,env.action_spec()));assert not term and not trunc and reward==rewards[-1][0]
  np.testing.assert_array_equal(current[ex],parent[0][t+1,ex]);observations.append(current.copy());actions.append(a.copy());discrete.append(d.copy())
  if (t+1)%576==0:print(item['name'],t+1,flush=True)
 tape=[np.asarray(x) for x in (observations,actions,discrete,rewards)];assert canonical.transfer.parity(trial.build(meta),tape) is None
 return tape


def run(stage,index):
 check_sources();gate_bindings=prerequisites(stage);item=case(stage,index);label=f'{stage}-{item["name"]}';destination=Q/f'{label}.json';assert not destination.exists()
 lock=Q/f'{label}.running.json'
 with lock.open('x') as f:json.dump(dict(pid=os.getpid(),stage=stage,index=index),f)
 source=item['parent_source'];tape=raw(source);first=None;method='full exact parent command replay'
 if stage=='train' and item['name'] in ['fairbanks_1','phoenix_5','singapore_1']:
  receipt=read(D/f'{item["name"]}.json');source=D/f'{item["name"]}.npz';assert sha(source)==receipt['raw_sha256'] and receipt['exact_replayed_commands']==item['steps'];tape=raw(source);method='same frozen candidate monthly screen feedback reuse'
 else:
  first=canonical.transfer.parity(trial.build(item['metadata']),tape)
  if first is not None:
   method='new official full feedback from reset';tape=simulate(item);source=Q/f'{label}.npz';assert not source.exists()
   temp=source.with_suffix('.partial.npz');np.savez_compressed(temp,**dict(zip(KEYS,tape)));temp.replace(source)
 validate(tape,item);w=canonical.weights(item['metadata']);reward=tape[3];score=float(-reward[:,0].mean())
 check_sources()
 for path,digest in gate_bindings.items():assert sha(Path(path))==digest,path
 row=dict(pair=item['pair'],case=item['name'],steps=item['steps'],source=str(source),sha256=sha(source),score=score,baseline=item['baseline'],aligned=item['aligned'],v78=item['parent']['score'],gain=1-score/item['baseline'],gain_vs_v78=1-score/item['parent']['score'],components=(reward[:,1:].mean(0)*w).tolist(),method=method,first_parent_difference=first,exact_replayed_commands=item['steps'],config_sha256=sha(item['config']),manifest_sha256=sha(Q/'manifest.json'),prerequisite_bindings=gate_bindings)
 write(destination,row);lock.unlink();print(label,score,row['gain_vs_v78'],method,flush=True)


def collect(stage):
 check_sources();prerequisites(stage);rows=[]
 for index in range(dict(train=5,stress=8,dev=10)[stage]):
  item=case(stage,index);row=read(Q/f'{stage}-{item["name"]}.json');assert row['pair']==item['pair'] and row['steps']==item['steps'] and row['manifest_sha256']==sha(Q/'manifest.json')
  source=Path(row['source']);assert sha(source)==row['sha256'];tape=raw(source);validate(tape,item);assert row['score']==float(-tape[3][:,0].mean())
  np.testing.assert_allclose(row['components'],tape[3][:,1:].mean(0)*canonical.weights(item['metadata']),rtol=1e-12,atol=1e-15);rows.append(row)
 report=adjudicate(stage,rows);write(Q/f'{stage}-panel.json',report);print(stage,{k:v for k,v in report.items() if k!='rows'},flush=True)


if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='prepare':prepare()
 elif mode=='run':run(sys.argv[2],int(sys.argv[3]))
 elif mode=='collect':collect(sys.argv[2])
 else:raise ValueError(mode)
