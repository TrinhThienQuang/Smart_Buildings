from pathlib import Path
import json,hashlib,ast
import numpy as np
folder=Path('/tmp/neighbor-source-v76')
loader=Path('/tmp/variable-physical-graph-v73/run.py')
exec(loader.read_text().split('models={')[0])
helpers=ast.parse((folder/'run.py').read_text())
helpers.body=[node for node in helpers.body if isinstance(node,ast.FunctionDef) and node.name in ('predict','metric')]
exec(compile(helpers,str(folder/'run.py'),'exec'))
report=read(folder/'report.json')
for file,digest in report['inputs'].items():
    assert sha(Path(file))==digest
assert sha(loader)==report['v73_loader_sha256']
assert sha(folder/'run.py')==report['script_sha256']
assert sha(folder/'protocol.json')==report['protocol_sha256']
assert sha(folder/'models.npz')==report['models_sha256']
assert sha(Path('/tmp/physical-lag-inference-v74/models.npz'))==report['v74_train_only_coefficients_sha256']
allowed=[('v45',216),('v45',468),('v35',564),('v35',852),('v35',1140)]
assert [(item['family'],item['origin']) for item in train]==allowed
replayed=[]
with np.load(folder/'models.npz') as z:
    for item,row in zip(train,report['per_origin']):
        key=f"{item['family']}-{item['origin']}"
        assert row['fold']==key
        for neighbor,label in [(False,'own'),(True,'neighbor')]:
            coefficients=z[key+'-'+label]
            prediction=predict(item,coefficients,neighbor)
            for tag,h in [('6',6),('12',12),('full',len(item['y']))]:
                observed=metric(prediction[:h]-item['y'][:h],item['y'][:h])
                assert observed==row['metrics'][label]['errors'][tag]
            replayed.append(dict(origin=key,neighbor=neighbor,steps=len(prediction),metrics_exact=True))
    with np.load('/tmp/physical-lag-inference-v74/models.npz') as v74:
        np.testing.assert_array_equal(z['full-own'],v74['own'])
verify=dict(script_sha256=sha(Path(__file__)),source_hashes_rechecked=True,fold_predictions_replayed_exact=True,full_own_coefficients_exact_v74=True,replayed=replayed,original_held_branch_labels_opened=False)
(folder/'verification.json').write_text(json.dumps(verify,indent=2)+'\n')
print(json.dumps(verify,indent=2))
