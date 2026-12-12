"""Adjudicate V89 training using cold feedback plus exactly reused warm tapes."""
import sys
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(R/'scripts')]
from assess_predictive_trials import read,write,sha,assert_reward_reconstruction
parity=read(D/'train-parity.json');cold=read(D/'cold-report.json');audit=read(D/'cold-audit.json')
assert audit['integrity_passes'] and cold['raw_sha256']==sha(D/'cold-trajectory.npz')
assert parity['policy_sha256']==sha(D/'policy.py')
for source,digest in read(D/'cold-manifest.json').items():assert sha(Path(source))==digest,source
parent=read(V78/'train/full-panel.json');rows=[]
for old,check in zip(parent['rows'],parity['rows']):
    assert old['pair']==check['pair'] and old['source_hash']==check['source_sha256']==sha(Path(old['source']))
    if old['pair']==cold['pair']:
        src=D/'cold-trajectory.npz';method='new full official feedback with8640exact own-history commands'
    else:
        assert check['exact_full_history'] and check['checked_commands']==8640
        src=Path(old['source']);method='full8640command-equal parent trajectory reuse'
    m=read(R/f"results/vacancy-thermal-20261208/full-{old['pair'][0]}-{old['pair'][1]}/metadata.json")
    with np.load(src) as z:r=z['reward']
    weights=np.array([m['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    assert_reward_reconstruction(r,weights)
    score=float(-r[:,0].mean())
    rows.append(dict(pair=old['pair'],score=score,v78=old['score'],v22=old['references']['v22'][0],aligned=old['references']['aligned'][0],method=method,source=str(src),sha256=sha(src),components=(r[:,1:].mean(0)*weights).tolist()))
v22=np.array([x['v22'] for x in rows]);a=np.array([x['score'] for x in rows]);aligned=np.array([x['aligned'] for x in rows]);delta=a-v22;gate=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['gate']
gain=float(1-a.sum()/v22.sum());wins=int((delta<0).sum());loo=max(float(np.delete(delta,j).mean()) for j in range(5))
criteria=dict(gain=gain>=gate['minimum_mean_score_reduction'],wins=wins>=gate['minimum_pair_wins'],loo=loo<=gate['worst_leave_one_out_mean_delta_max'],relative_regression=float((a/v22-1).max())<=gate['maximum_pair_relative_regression'],aligned_regression=float((a/aligned-1).max())<=gate['maximum_pair_relative_regression_vs_aligned'])
result=dict(rows=rows,gain_vs_v22=gain,gain_vs_v78=float(1-a.sum()/sum(x['v78'] for x in rows)),wins=wins,worst_loo=loo,criteria=criteria,passes=all(criteria.values()),gate=gate,scope='All five already examined monthly training cases. Local score only. Preserve original prospective gate even when narrowly missed.',script_sha256=sha(Path(__file__)))
write(D/'train-assessment.json',result)
write(D/'final-assessment.json',dict(status='Rejected unchanged V89 for promotion at original fulltrain gate',paired_prescreen_passes=read(D/'prescreen-assessment.json')['passes_prescreen'],cold_diagnostic_gain_vs_v78=cold['comparisons']['v78']['gain'],train_gain_vs_v22=gain,train_passes=result['passes'],notebook_created=False,kaggle_action=False,scope='V89 reduced cold-start penalties in two reused dev cases, but lost0.16615%againstV78onFairbanks1 and fulltrain5missed5%gaincriterion. This does not prove no useful risk-limited variant exists. No local result establishes Public<0.0095.',evidence={str(D/name):sha(D/name) for name in ('train-assessment.json','prescreen-assessment.json','cold-report.json','cold-audit.json','train-parity.json')}))
print({k:v for k,v in result.items() if k!='rows'})
