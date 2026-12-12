"""Verify immutable metadata sharing changes no selected command."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys,json,hashlib
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211';V79=R/'experiments/evidence/v79-action-residual-20261211'
sys.path[:0]=[str(D),str(R/'experiments/evidence/v81-learned-damper-20261211'),str(V78),str(V79),str(R)]
from candidate import LearnedTargetPolicy
from candidate_initial import LearnedTargetPolicy as Original
read=lambda p:json.loads(Path(p).read_text())
metadata=read(R/'results/vacancy-thermal-20261208/full-building_train_7-denver_5/metadata.json')
options=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options'];options['recovery_model']=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json')
kwargs=dict(learned_model=read(V79/'portable-model.json'),**options)
old=Original(metadata['meta'],None,metadata['config'],**kwargs)
new=LearnedTargetPolicy(metadata['meta'],None,metadata['config'],**kwargs)
before=json.dumps(metadata,sort_keys=True)
with np.load(V78/'prescreen-denver_5.npz') as z:obs=z['observations']
for t in range(576):
    first=old.get_action(obs[t]);second=new.get_action(obs[t])
    for key in first:np.testing.assert_array_equal(first[key],second[key])
    np.testing.assert_array_equal(old.parent.theta,new.parent.theta)
assert old.changed_calls==new.changed_calls and before==json.dumps(metadata,sort_keys=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
result=dict(exact=True,steps=576,changed_calls=new.changed_calls,public_metadata_unchanged=True,old_source_sha256=sha(D/'candidate_initial.py'),new_source_sha256=sha(D/'candidate.py'))
(D/'snapshot-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
