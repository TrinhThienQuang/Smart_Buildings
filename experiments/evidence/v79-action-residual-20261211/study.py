"""Frozen supervised current-action residual experiment, with no controller rollout."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import copy
import hashlib
import importlib.metadata
import inspect
import json
import pickle
import shutil
import sys
import time
from collections import Counter, deque
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path('/home/sora/Downloads/Smart_Buildings')
D = Path('/tmp/v79-action-residual')
sys.path[:0] = [str(ROOT), str(D)]
from engine import FeatureEngine, BASE_FEATURES, FEATURES


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+'\n')


def guard():
    assert min(shutil.disk_usage(D).free, shutil.disk_usage(ROOT).free) > 8*2**30
    memory = {line.split(':')[0]:int(line.split()[1])*1024
              for line in Path('/proc/meminfo').read_text().splitlines() if ':' in line}
    assert memory['MemAvailable'] > 4*2**30


def check_manifest():
    manifest = read(D/'manifest.json')
    assert all(sha(path)==digest for path,digest in manifest['sources'].items())


def command(raw, t):
    return dict(continuous_action=raw['actions'][t].copy(),
                discrete_action=raw['discrete'][t].copy())


def load_raw(case):
    with np.load(case['trajectory']) as z:
        raw = {key:z[key] for key in ('observations','actions','discrete')}
    metadata = read(case['metadata'])
    return raw, metadata


def stream_step(engine, observation, action, prior_predictions):
    features, prediction = engine.step(observation, action)
    temperature = (np.asarray(observation[engine.policy.t_indices], dtype=float)
                   *engine.policy._zone_std+engine.policy._zone_mean)
    expected = (temperature-prior_predictions[0] if len(prior_predictions)==2
                else np.zeros(len(temperature)))
    np.testing.assert_array_equal(features[:,6], expected.astype(np.float32))
    prior_predictions.append(prediction.copy())
    return features, prediction


def extract(case):
    guard()
    raw, metadata = load_raw(case)
    engine = FeatureEngine(metadata['meta'], metadata['config'])
    queue = deque(maxlen=2)
    if case['kind']=='branch':
        with np.load(case['prefix']) as z:
            prefix = {key:z[key] for key in ('observations','actions','discrete')}
        origin = case['origin']
        np.testing.assert_array_equal(raw['observations'][0],prefix['observations'][origin])
        for t in range(origin):
            stream_step(engine,prefix['observations'][t],command(prefix,t),queue)
        del prefix
        selected = list(range(case['horizon']))
        iterations = case['horizon']
    else:
        iterations = len(raw['actions'])-1
        selected = [t for t in range(288,iterations)
                    if case['split']=='test' or t%7==0]
    rooms = len(engine.names)
    x = np.empty((len(selected),rooms,len(FEATURES)),np.float32)
    raw_next = np.empty((len(selected),rooms),float)
    truth = np.empty_like(raw_next)
    positions = {t:i for i,t in enumerate(selected)}
    started = time.monotonic()
    for t in range(iterations):
        features, prediction = stream_step(engine,raw['observations'][t],command(raw,t),queue)
        if t in positions:
            i = positions[t]
            x[i] = features
            raw_next[i] = prediction
            truth[i] = (raw['observations'][t+2,engine.policy.t_indices].astype(float)
                        *engine.policy._zone_std+engine.policy._zone_mean)
    path = D/'features'/(case['id']+'.npz')
    np.savez_compressed(path,x=x.reshape(-1,len(FEATURES)),
                        residual=(truth-raw_next).ravel(),raw_next=raw_next.ravel(),
                        truth=truth.ravel(),issues=np.array(selected,dtype=np.int32))
    receipt = dict(case=case,rows=int(truth.size),rooms=rooms,issues=len(selected),
                   features=len(FEATURES),sha256=sha(path),elapsed_s=time.monotonic()-started,
                   matured_queue_all_steps_exact=True,source_sha256=sha(case['trajectory']))
    write(path.with_suffix('.json'),receipt)
    print('features',case['id'],receipt['rows'],round(receipt['elapsed_s'],2),flush=True)
    return receipt


def cache(case):
    path = D/'features'/(case['id']+'.npz')
    receipt = read(path.with_suffix('.json'))
    assert sha(path)==receipt['sha256']
    with np.load(path) as z:
        arrays = {key:z[key] for key in z.files}
    return arrays,receipt


def training_probe(cases):
    case = next(case for case in cases if case['kind']=='normal' and case['split']=='train')
    raw,metadata = load_raw(case)
    p = FeatureEngine(metadata['meta'],metadata['config']).policy
    cut = next(t for t in range(288,len(raw['actions'])-1)
               if any(raw['discrete'][t,ctrl['run_discrete_idx']] for ctrl in p.ahu_controllers))
    outputs = []
    for fill in (None,-1234.,1234.):
        observations = raw['observations'].copy()
        if fill is not None:
            observations[cut+1:] = fill
        engine = FeatureEngine(metadata['meta'],metadata['config'])
        prefix_x,prefix_prediction = [],[]
        for t in range(cut+1):
            x,prediction = engine.step(observations[t],command(raw,t))
            prefix_x.append(x)
            prefix_prediction.append(prediction)
        outputs.append((np.asarray(prefix_x),np.asarray(prefix_prediction)))
    for result in outputs[1:]:
        for actual,expected in zip(result,outputs[0]):
            np.testing.assert_array_equal(actual,expected)
    engine = FeatureEngine(metadata['meta'],metadata['config'])
    for t in range(cut):
        engine.step(raw['observations'][t],command(raw,t))
    engine.prepare(raw['observations'][cut])
    original = command(raw,cut)
    off = {key:np.full_like(value,-1 if key=='continuous_action' else 0)
           for key,value in original.items()}
    original_x,original_raw = engine.candidate(original)
    off_x,off_raw = engine.candidate(off)
    np.testing.assert_array_equal(original_x[:,:len(BASE_FEATURES)],off_x[:,:len(BASE_FEATURES)])
    assert not np.array_equal(original_x[:,len(BASE_FEATURES):],off_x[:,len(BASE_FEATURES):])
    # Re-evaluating candidates must preserve the prepared parent state.
    repeated_x,repeated_raw = engine.candidate(original)
    np.testing.assert_array_equal(original_x,repeated_x)
    np.testing.assert_array_equal(original_raw,repeated_raw)
    np.savez_compressed(D/'candidate-probe.npz',original_x=original_x,off_x=off_x,
                        original_raw=original_raw,off_raw=off_raw)
    write(D/'scope-verification.json',dict(case=case['id'],issue=cut,
          future_suffix_poison_exact=True,candidate_base_features_exact=True,
          candidate_physical_features_changed=True,candidate_evaluation_pure=True,
          no_candidate_alternative_outcome_label_used=True))


def fit(cases,protocol):
    guard()
    selected = [case for case in cases if case['split']=='train']
    normal = [case for case in selected if case['kind']=='normal']
    buildings = Counter(case['building'] for case in normal)
    origins = set((case['family'],case['origin']) for case in selected if case['kind']=='branch')
    parts,targets,weights,receipts = [],[],[],[]
    for case in selected:
        arrays,receipt = cache(case)
        count = len(arrays['residual'])
        mass = (.75/len(buildings)/buildings[case['building']] if case['kind']=='normal'
                else .25/len(origins)/2)
        parts.append(arrays['x'])
        targets.append(arrays['residual'])
        weights.append(np.full(count,mass/count))
        receipts.append(dict(case=case['id'],rows=count,unscaled_mass=mass))
    x,y,w = np.vstack(parts),np.concatenate(targets),np.concatenate(weights)
    del parts,targets,weights
    assert abs(w.sum()-1.)<1e-12
    w *= len(w)/w.sum()
    assert abs(w.mean()-1.)<1e-12
    models,metrics = {},{}
    for name,width in [('full',len(FEATURES)),('ablation',len(BASE_FEATURES))]:
        guard()
        started = time.monotonic()
        model = HistGradientBoostingRegressor(**{key:value for key,value in protocol['model'].items()
                                               if key!='class'})
        model.fit(x[:,:width],y,sample_weight=w)
        models[name] = model
        metrics[name] = dict(fit_s=time.monotonic()-started,features=width)
        print('fit',name,round(metrics[name]['fit_s'],2),flush=True)
    with (D/'models.pkl').open('wb') as handle:
        pickle.dump(models,handle)
    with (D/'models.pkl').open('rb') as handle:
        reloaded = pickle.load(handle)
    for name,width in [('full',len(FEATURES)),('ablation',len(BASE_FEATURES))]:
        np.testing.assert_array_equal(models[name].predict(x[:1024,:width]),
                                      reloaded[name].predict(x[:1024,:width]))
    with np.load(D/'candidate-probe.npz') as z:
        scope = {}
        for name,width in [('full',len(FEATURES)),('ablation',len(BASE_FEATURES))]:
            original = models[name].predict(z['original_x'][:,:width])
            off = models[name].predict(z['off_x'][:,:width])
            scope[name] = dict(changed_residual_rooms=int(np.count_nonzero(original!=off)),
                               rooms=len(original),max_residual_change_k=float(np.max(abs(original-off))))
        assert scope['ablation']['changed_residual_rooms']==0
    write(D/'fit.json',dict(rows=len(y),features=len(FEATURES),receipts=receipts,
                           sample_weight_sum=float(w.sum()),sample_weight_mean=float(w.mean()),
                           models_sha256=sha(D/'models.pkl'),fit=metrics,
                           candidate_residual_sensitivity=scope,
                           target_tail_fraction_over2=float(np.mean(abs(y)>2))))
    del x,y,w
    return models


def error_metrics(error,rooms):
    values = np.asarray(error)
    shaped = values.reshape(-1,rooms) if rooms else None
    return dict(rmse_k=float(np.sqrt(np.mean(values**2))),
                p95_k=float(np.quantile(abs(values),.95)),
                worst_room_p95_k=(float(np.quantile(abs(shaped),.95,axis=0).max())
                                   if shaped is not None else None),samples=int(values.size))


def grade(cases,models):
    model_hash = sha(D/'models.pkl')
    rows,pooled,first_actions = {},{},{}
    for case in cases:
        if case['split']!='test':
            continue
        arrays,receipt = cache(case)
        x,target = arrays['x'],arrays['residual']
        corrections,predictions,errors = {},{}, {'raw':-target}
        unclipped = {}
        runtimes = {}
        for name,width in [('full',len(FEATURES)),('ablation',len(BASE_FEATURES))]:
            started = time.monotonic()
            predicted = models[name].predict(x[:,:width])
            runtimes[name] = time.monotonic()-started
            unclipped[name] = predicted
            corrections[name] = np.clip(predicted,-2.,2.)
            predictions[name] = arrays['raw_next']+corrections[name]
            errors[name] = corrections[name]-target
        active = abs(x[:,len(BASE_FEATURES)])>=.25
        metrics = {name:error_metrics(error,receipt['rooms']) for name,error in errors.items()}
        active_metrics = ({name:error_metrics(error[active],None) for name,error in errors.items()}
                          if active.any() else {})
        row = dict(case=case,rows=len(target),metrics=metrics,active_metrics=active_metrics,
                   active_rows=int(active.sum()),gain=1-metrics['full']['rmse_k']/metrics['raw']['rmse_k'],
                   target_abs_quantiles=np.quantile(abs(target),[.5,.9,.95,.99,.999,1.]).tolist(),
                   target_tail_fraction_over2=float(np.mean(abs(target)>2)),
                   prediction_clipped_fraction={name:float(np.mean(abs(unclipped[name])>2))
                       for name in ('full','ablation')},predict_s=runtimes)
        path = D/'errors'/(case['id']+'.npz')
        np.savez_compressed(path,**errors,active=active)
        row['error_sha256'] = sha(path)
        rows[case['id']] = row
        group = case['building'] if case['kind']=='normal' else case['id']
        pooled.setdefault(group,[]).append(path)
        if case['kind']=='normal':
            pooled.setdefault('normal_all',[]).append(path)
        else:
            first_actions[case['id']] = dict(truth=arrays['truth'][:receipt['rooms']],
                 raw=arrays['raw_next'][:receipt['rooms']],
                 full=predictions['full'][:receipt['rooms']],ablation=predictions['ablation'][:receipt['rooms']])
        print('grade',case['id'],row['gain'],flush=True)
    aggregate = {}
    for group,paths in pooled.items():
        buffers={name:[] for name in ('raw','ablation','full')}
        for path in paths:
            with np.load(path) as z:
                for name in buffers:
                    buffers[name].append(z[name])
        aggregate[group] = {name:error_metrics(np.concatenate(values),None)
                            for name,values in buffers.items()}
        aggregate[group]['gain'] = 1-aggregate[group]['full']['rmse_k']/aggregate[group]['raw']['rmse_k']
    contrast_errors={name:[] for name in ('raw','ablation','full')}
    contrasts=[]
    for family,origin in [('v45',744),('v35',2292),('v35',4308)]:
        base=first_actions[f'{family}-{origin}-baseline']
        alternate=first_actions[f'{family}-{origin}-excited']
        truth=alternate['truth']-base['truth']
        row=dict(family=family,origin=origin,rooms=len(truth),truth_rms_k=float(np.sqrt(np.mean(truth**2))))
        for name in contrast_errors:
            error=(alternate[name]-base[name])-truth
            contrast_errors[name].append(error)
            row[name]=error_metrics(error,None)
        contrasts.append(row)
    assert sum(row['rooms'] for row in contrasts)==117
    pooled_contrasts={name:error_metrics(np.concatenate(values),None)
                       for name,values in contrast_errors.items()}
    normal=aggregate['normal_all']
    checks=dict(normal_gain_at_least20=normal['gain']>=.20,
                both_test_buildings_improve=all(aggregate[f'building_train_{i}']['gain']>0 for i in (7,8)),
                normal_p95_improves=normal['full']['p95_k']<normal['raw']['p95_k'],
                no_branch_arm_regression_above10pct=all(row['metrics']['full']['rmse_k']<=1.1*row['metrics']['raw']['rmse_k']
                        for row in rows.values() if row['case']['kind']=='branch'))
    assert sha(D/'models.pkl')==model_hash
    return dict(rows=rows,aggregate=aggregate,contrasts=contrasts,
                pooled_first_action_contrasts=pooled_contrasts,checks=checks,
                qualifies_new_counterfactual_branch_study=all(checks.values()),
                actual_controller_or_reward_qualified=False)


def main():
    check_manifest()
    protocol = read(D/'protocol.json')
    cases = read(D/'cases.json')
    (D/'features').mkdir(exist_ok=True)
    (D/'errors').mkdir(exist_ok=True)
    assert not (D/'report.json').exists() and not (D/'models.pkl').exists()
    guard()
    started = time.monotonic()
    training_probe(cases)
    # Fit caches precede held caches so no held outcome is consumed during fitting.
    for case in cases:
        if case['split']=='train':
            extract(case)
    check_manifest()
    models = fit(cases,protocol)
    for case in cases:
        if case['split']=='test':
            extract(case)
    result = grade(cases,models)
    check_manifest()
    result.update(protocol_sha256=sha(D/'protocol.json'),source_sha256=sha(Path(__file__)),
                  manifest_sha256=sha(D/'manifest.json'),fit=read(D/'fit.json'),
                  feature_names=FEATURES,base_features=len(BASE_FEATURES),
                  elapsed_s=time.monotonic()-started,
                  packages={key:importlib.metadata.version(key) for key in ('numpy','scipy','scikit-learn')},
                  scope_verification=read(D/'scope-verification.json'))
    write(D/'report.json',result)
    print('checks',result['checks'],flush=True)


if __name__=='__main__':
    main()
