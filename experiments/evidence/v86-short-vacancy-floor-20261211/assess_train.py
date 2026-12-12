"""Adjudicate the fixed five-case train only after full cold feedback passes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(D),str(V78),str(R/'scripts'),str(R)]
import run as trial
from assess_predictive_trials import read,write,sha,compare_inputs,assert_reward_reconstruction
P=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')
trial.check()
cold=read(D/'report.json')
if not cold['passes_cold_gate']:
    print('Cold screen failed, full-train promotion stopped',flush=True)
    raise SystemExit(0)
assert cold['comparisons']['v78']['gain']>=.01 and cold['steps']==8640
parity=read(D/'transfer-parity.json')
assert parity['policy_sha256']==sha(D/'policy.py')
assert len(parity['rows'])==4 and all(r['exact_full_history'] and r['checked_steps']==8640 for r in parity['rows'])
rows=[]
for i,(building,weather) in enumerate(P['pairs']):
    parent=read(V78/f'train/full-{weather}.json')
    if i==0:
        source=D/'trajectory.npz';assert sha(source)==cold['raw_sha256']
        method='official full cold feedback'
    else:
        proof=next(r for r in parity['rows'] if r['pair']==[building,weather])
        source=Path(proof['source']);assert sha(source)==proof['source_sha256']==parent['source_hash']
        method='exact V78 full action replay reuse'
    with np.load(source) as z:obs,reward=z['observations'],z['reward']
    assert len(obs)==8641 and len(reward)==8640
    meta=read(R/f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json')
    weights=np.array([meta['weights'][key] for key in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    assert_reward_reconstruction(reward,weights)
    references={key:compare_inputs(meta,obs,R/root/f'full-{building}-{weather}') for key,root in P['reference_roots'].items()}
    score=float(-reward[:,0].mean())
    rows.append(dict(pair=[building,weather],steps=8640,score=score,components=(reward[:,1:].mean(0)*weights).tolist(),references=references,source=str(source),source_sha256=sha(source),method=method))
primary=np.array([r['references']['v22'][0] for r in rows]);aligned=np.array([r['references']['aligned'][0] for r in rows]);candidate=np.array([r['score'] for r in rows])
gain=float(1-candidate.sum()/primary.sum());wins=int((candidate<primary).sum())
loo=max(float(np.delete(candidate-primary,i).mean()) for i in range(5));worst=float((candidate/primary-1).max());worst_aligned=float((candidate/aligned-1).max())
g=P['gate'];passes=gain>=g['minimum_mean_score_reduction'] and wins>=g['minimum_pair_wins'] and loo<=g['worst_leave_one_out_mean_delta_max'] and worst<=g['maximum_pair_relative_regression'] and worst_aligned<=g['maximum_pair_relative_regression_vs_aligned']
trial.check()
result=dict(rows=rows,mean_gain=gain,wins=wins,worst_loo=loo,worst_regression=worst,worst_regression_vs_aligned=worst_aligned,passes=passes,policy_sha256=sha(D/'policy.py'),cold_receipt_sha256=sha(D/'report.json'),parity_sha256=sha(D/'transfer-parity.json'),verifier_sha256=sha(Path(__file__)),scope='Fixed reused local five-case monthly train; no development/runtime/notebook or Public qualification.')
write(D/'train-panel.json',result)
print(gain,wins,passes,flush=True)
