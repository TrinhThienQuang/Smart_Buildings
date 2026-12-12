"""Gate V91 training with monthly cold feedback and exact warm trajectory reuse."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,datetime
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(D),str(V78),str(R/'scripts'),str(R)]
import run as trial
from assess_predictive_trials import read,write,sha,assert_reward_reconstruction
report=read(D/'report.json');assert report['integrity_passes'] and report['passes_paired_screen']
trial.check();parents=read(V78/'train/full-panel.json')['rows'];rows=[];checks=[];bindings=dict(read(D/'manifest.json'))
for p in [Path(__file__),D/'report.json',V78/'train/full-panel.json']:bindings[str(p)]=sha(p)
for row in parents:
 b,w=row['pair'];src=Path(row['source']);assert sha(src)==row['source_hash']
 for p in [src,V78/f'train/full-{w}.json',R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json']:bindings[str(p)]=sha(p)
write(D/'train-manifest.json',bindings)
for old in parents:
 b,w=old['pair'];meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json')
 if w=='fairbanks_1':
  actual=read(D/f'{w}.json');src=D/f'{w}.npz';assert sha(src)==actual['raw_sha256'];method='new monthly official feedback; own8640replay already independently verified'
 else:
  src=Path(old['source']);p=trial.build(meta)
  with np.load(src) as z:obs,a,d=[z[k] for k in ('observations','actions','discrete')]
  first=None
  for t in range(8640):
   cmd=p.get_action(obs[t])
   if not np.array_equal(cmd['continuous_action'],a[t]) or not np.array_equal(cmd['discrete_action'],d[t]):first=t;break
  check=dict(pair=[b,w],exact_commands=8640 if first is None else first,first_difference=first,sha256=sha(src));checks.append(check);print(check,flush=True)
  if first is not None:
   write(D/'train-new-feedback-required.json',dict(checks=checks,changed_case=[b,w],scope='No reward inferred from mismatched action history. New monthly feedback needed.'));raise RuntimeError('Changed training case requires new feedback')
  method='all8640commands exactly equal parent, trajectory reused'
 with np.load(src) as z:reward=z['reward']
 weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum();assert_reward_reconstruction(reward,weights)
 rows.append(dict(pair=[b,w],score=float(-reward[:,0].mean()),v78=old['score'],v22=old['references']['v22'][0],aligned=old['references']['aligned'][0],components=(reward[:,1:].mean(0)*weights).tolist(),method=method,source=str(src),sha256=sha(src)))
for p,digest in bindings.items():assert sha(Path(p))==digest,p
v22=np.array([r['v22'] for r in rows]);candidate=np.array([r['score'] for r in rows]);aligned=np.array([r['aligned'] for r in rows]);delta=candidate-v22
p=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json');g=p['gate'];gain=float(1-candidate.sum()/v22.sum());wins=int((delta<0).sum());loo=max(float(np.delete(delta,i).mean()) for i in range(5))
checks=dict(gain=gain>=g['minimum_mean_score_reduction'],wins=wins>=g['minimum_pair_wins'],loo=loo<=g['worst_leave_one_out_mean_delta_max'],regression=float((candidate/v22-1).max())<=g['maximum_pair_relative_regression'],aligned_regression=float((candidate/aligned-1).max())<=g['maximum_pair_relative_regression_vs_aligned'])
result=dict(rows=rows,gain_vs_v22=gain,gain_vs_v78=float(1-candidate.sum()/sum(r['v78'] for r in rows)),wins=wins,worst_loo=loo,criteria=checks,passes=all(checks.values()),gate=g,manifest_sha256=sha(D/'train-manifest.json'),script_sha256=sha(Path(__file__)),scope='Fullmonthly reusedtrain5, exact reward and warm action parity. Still not a Kaggle score. Original gate preserved.')
write(D/'train-assessment.json',result);print({k:v for k,v in result.items() if k!='rows'},flush=True)
