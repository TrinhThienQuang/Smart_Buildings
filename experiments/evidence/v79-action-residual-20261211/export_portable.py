"""Export frozen numeric trees and compare on bound held/training examples."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib
import json
import pickle
from pathlib import Path
import time
import numpy as np
from portable import predict
D = Path(__file__).resolve().parent
sha = lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
with (D/'models.pkl').open('rb') as stream:
    learner = pickle.load(stream)['full']
model = dict(baseline=float(learner._baseline_prediction.ravel()[0]),trees=[])
for group in learner._predictors:
    assert len(group) == 1
    nodes = group[0].nodes
    assert not nodes['is_categorical'].any()
    model['trees'].append({key:nodes[key].tolist() for key in
                          ('value','feature_idx','num_threshold','missing_go_to_left','left','right','is_leaf')})
(D/'portable-model.json').write_text(json.dumps(model)+'\n')
rows = []
for path in sorted((D/'features').glob('*.npz')):
    with np.load(path) as z:
        x = z['x']
    selected = x[np.linspace(0,len(x)-1,min(1000,len(x)),dtype=int)]
    expected = learner.predict(selected)
    started = time.monotonic()
    actual = predict(model,selected)
    np.testing.assert_array_equal(expected,actual)
    rows.append(dict(source=path.name,source_sha256=sha(path),rows=len(selected),exact=True,elapsed_s=time.monotonic()-started))
rng = np.random.default_rng(42)
probe = rng.normal(size=(2000,42)).astype(np.float32)
probe[rng.random(probe.shape)<.1] = np.nan
np.testing.assert_array_equal(learner.predict(probe),predict(model,probe))
report = dict(exact=True,cases=rows,nan_probes=2000,total_rows=sum(r['rows'] for r in rows)+2000,
              trees=len(model['trees']),model_sha256=sha(D/'portable-model.json'),
              sklearn_model_sha256=sha(D/'models.pkl'),runtime_sha256=sha(D/'portable.py'),
              exporter_sha256=sha(Path(__file__)),scope='Numeric prediction parity only. Actual policy and notebook qualification remain pending.')
(D/'portable-verification.json').write_text(json.dumps(report,indent=2)+'\n')
print('Portable prediction exact',report['total_rows'])
