"""Read-only action parity on the remaining four original training pairs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
from pathlib import Path
import sys
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(R/'scripts'),str(R)]
import run as trial
from assess_predictive_trials import read,sha
trial.check()
parent=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
rows=[]
for building,weather in [('building_train_1','phoenix_5'),('building_train_2','singapore_1'),('building_train_4','denver_2'),('building_train_5','atlanta_6')]:
    receipt=read(parent/f'train/full-{weather}.json')
    source=Path(receipt['source']);assert sha(source)==receipt['source_hash']
    folder=R/f'results/vacancy-thermal-20261208/full-{building}-{weather}'
    metadata=read(folder/'metadata.json');summary=read(folder/'summary.json')
    assert sha(folder/'metadata.json')==summary['metadata_sha256']
    for file,digest in metadata['sources'].items():assert sha(R/file)==digest
    with np.load(source) as z:obs,actions,discrete=[z[key] for key in ('observations','actions','discrete')]
    policy=trial.build(metadata['meta'],metadata['config'])
    difference=None
    for t in range(8640):
        cmd=policy.get_action(obs[t])
        if not np.array_equal(cmd['continuous_action'],actions[t]) or not np.array_equal(cmd['discrete_action'],discrete[t]):
            difference=t
            break
    row=dict(pair=[building,weather],first_difference=difference,checked_steps=8640 if difference is None else difference+1,
             exact_full_history=difference is None,short_floor_zone_calls=policy.short_floor_zone_calls,
             source=str(source),source_sha256=sha(source),metadata_sha256=sha(folder/'metadata.json'))
    rows.append(row);print(row,flush=True)
trial.check()
result=dict(rows=rows,policy_sha256=sha(D/'policy.py'),script_sha256=sha(Path(__file__)),scope='Read-only own-history replay. Exact match proves deterministic trajectory reuse only after cold qualification. A mismatch requires new physical feedback, never reward inference from off-policy commands.')
(D/'transfer-parity.json').write_text(json.dumps(result,indent=2)+'\n')
