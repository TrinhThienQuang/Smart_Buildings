"""Check deterministic action reuse on all five V78 training trajectories."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
sys.path[:0]=[str(D),str(V78),str(R/'scripts'),str(R)]
import run as trial
from assess_predictive_trials import read,write,sha
trial.check()
rows=[]
for parent in read(V78/'train/full-panel.json')['rows']:
    b,w=parent['pair'];source=Path(parent['source']);assert sha(source)==parent['source_hash']
    metadata=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json')
    with np.load(source) as z:obs,a,d=[z[k] for k in ('observations','actions','discrete')]
    policy=trial.build(metadata);first=None
    for tick in range(8640):
        command=policy.get_action(obs[tick])
        if not np.array_equal(command['continuous_action'],a[tick]) or not np.array_equal(command['discrete_action'],d[tick]):
            first=tick
            break
    row=dict(pair=[b,w],checked_commands=8640 if first is None else first+1,first_difference=first,exact_full_history=first is None,
             source=str(source),source_sha256=sha(source),guard_zone_calls=policy.heating_guard_zone_calls)
    rows.append(row);print(row,flush=True)
trial.check()
write(D/'train-parity.json',dict(rows=rows,policy_sha256=sha(D/'policy.py'),script_sha256=sha(Path(__file__)),scope='Read-only action parity only. Differing cases require new feedback after paired prescreen passes. No score inferred from mismatched histories.'))
