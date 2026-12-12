"""Independent receipt, held prediction and branch-prefix verification."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import importlib.util
import json
import pickle
from pathlib import Path
import numpy as np
D=Path('/tmp/v79-action-residual')
spec=importlib.util.spec_from_file_location('v79_frozen',D/'study.py')
study=importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
study.check_manifest()
report=study.read(D/'report.json')
protocol=study.read(D/'protocol.json')
cases=study.read(D/'cases.json')
fit=study.read(D/'fit.json')
assert set(row['case'] for row in fit['receipts'])==set(case['id'] for case in cases if case['split']=='train')
assert abs(sum(row['unscaled_mass'] for row in fit['receipts'] if row['case'].startswith('normal-'))-.75)<1e-12
assert abs(sum(row['unscaled_mass'] for row in fit['receipts'] if not row['case'].startswith('normal-'))-.25)<1e-12
assert fit['sample_weight_mean']==1. or abs(fit['sample_weight_mean']-1.)<1e-12
assert study.sha(D/'models.pkl')==fit['models_sha256']
with (D/'models.pkl').open('rb') as handle:
    models=pickle.load(handle)
for model in models.values():
    for key,value in protocol['model'].items():
        if key!='class':
            assert model.get_params()[key]==value
    assert model.n_iter_==100
replayed=[]
for case in cases:
    arrays,receipt=study.cache(case)
    np.testing.assert_array_equal(arrays['residual'],arrays['truth']-arrays['raw_next'])
    if case['kind']=='normal':
        assert arrays['issues'][0]>=288
        if case['split']=='train':
            assert (arrays['issues']%7==0).all()
    else:
        np.testing.assert_array_equal(arrays['issues'],np.arange(case['horizon']))
    if case['split']!='test':
        continue
    with np.load(D/'errors'/(case['id']+'.npz')) as saved:
        np.testing.assert_array_equal(saved['raw'],-arrays['residual'])
        for name,width in [('full',len(study.FEATURES)),('ablation',len(study.BASE_FEATURES))]:
            expected=np.clip(models[name].predict(arrays['x'][:,:width]),-2.,2.)-arrays['residual']
            np.testing.assert_array_equal(expected,saved[name])
            observed=study.error_metrics(expected,receipt['rooms'])
            assert observed==report['rows'][case['id']]['metrics'][name]
    replayed.append(dict(case=case['id'],rows=receipt['rows'],exact=True))
# Matched first-action comparisons must have identical history/layout inputs.
matched=[]
for family,origin in [('v45',216),('v45',468),('v35',564),('v35',852),('v35',1140),('v45',744),('v35',2292),('v35',4308)]:
    pair=[]
    for arm in ('baseline','excited'):
        case=next(case for case in cases if case['id']==f'{family}-{origin}-{arm}')
        arrays,receipt=study.cache(case)
        pair.append(arrays['x'][:receipt['rooms']])
    np.testing.assert_array_equal(pair[0][:,:len(study.BASE_FEATURES)],pair[1][:,:len(study.BASE_FEATURES)])
    matched.append(dict(family=family,origin=origin,base_features_exact=True,
                        changed_candidate_feature_cells=int(np.count_nonzero(pair[0][:,len(study.BASE_FEATURES):]!=pair[1][:,len(study.BASE_FEATURES):]))))
study.check_manifest()
assert study.sha(D/'models.pkl')==fit['models_sha256']
verification=dict(script_sha256=study.sha(Path(__file__)),all_source_hashes_rechecked=True,
                  train_test_split_and_weight_masses_exact=True,model_parameters_exact=True,
                  cached_labels_exact=True,held_predictions_replayed_exact=True,
                  held_replayed=replayed,matched_prefix_features=matched,
                  raw_next_maturity_queue_all_extracted_steps_checked=True,
                  training_scope_probes=study.read(D/'scope-verification.json'))
study.write(D/'verification.json',verification)
print(json.dumps(verification,indent=2))
