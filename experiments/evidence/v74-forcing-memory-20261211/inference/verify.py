import ast
import hashlib
import json
from pathlib import Path
import numpy as np
folder=Path('/tmp/physical-lag-inference-v74')
source=folder/'run.py'
exec(source.read_text().split('models={')[0])
helpers=ast.parse(source.read_text())
helpers.body=[node for node in helpers.body if isinstance(node,ast.FunctionDef) and node.name in ('predict',)]
exec(compile(helpers,str(source),'exec'))
with np.load(folder/'models.npz') as z:
    coefs={True:z['graph'],False:z['own']}
report=read(folder/'report.json')
for file,digest in report['inputs'].items():
    assert sha(Path(file))==digest
for key in ('run.py','protocol.json','models.npz'):
    assert sha(folder/key)==report[{'run.py':'script_sha256','protocol.json':'protocol_sha256','models.npz':'models_sha256'}[key]]
results=[]
for family in ('v45','v35'):
    for origin in pr['test_'+family]:
        item=load(family,origin)
        with np.load(folder/f'{family}-{origin}.npz') as z:
            np.testing.assert_array_equal(item['y'],z['target'])
            for spatial,coef in coefs.items():
                label='graph' if spatial else 'own'
                expected=predict(item,coef,spatial)
                np.testing.assert_array_equal(expected,z[label])
                saved=rootobs[origin+1:].copy()
                try:
                    for fill in (-1234.,1234.):
                        rootobs[origin+1:]=fill
                        np.testing.assert_array_equal(expected,predict(item,coef,spatial))
                finally:
                    rootobs[origin+1:]=saved
                results.append(dict(family=family,origin=origin,graph=spatial,replayed_steps=len(expected),future_root_trajectory_invariant=True))
dependencies={str(f):sha(f) for f in [root/'smart_buildings/learning/thermal_load_policy.py',root/'smart_buildings/learning/aligned_band_policy.py',root/'scripts/estimate_delayed_state.py',root/'smart_buildings/learning/layout_recovery_policy.py',Path('/tmp/physical-forcing-memory-diagnosis/run.py')]}
verification=dict(script_sha256=sha(Path(__file__)),source_hashes_rechecked=True,raw_target_arrays_exact=True,causal_prediction_replay_exact=True,root_future_truth_replacement=results,dependencies=dependencies)
(folder/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
print(json.dumps(verification,indent=2))
