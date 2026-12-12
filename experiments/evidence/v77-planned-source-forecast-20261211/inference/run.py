import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import ast
import copy
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear

D = Path('/tmp/coupled-plan-forecast-v77')
root = Path('/home/sora/Downloads/Smart_Buildings')
sys.path[:0] = [str(root/'scripts'), str(root), str(D)]
from response_model import predict_response
from smart_buildings.learning.thermal_load_policy import ThermalLoadPolicy

# Definitions and original five fit inputs only, without running the old study.
loader_source = Path('/tmp/variable-physical-graph-v73/run.py')
exec(loader_source.read_text().split('models={')[0])
D = Path('/tmp/coupled-plan-forecast-v77')
pr = read(D/'protocol.json')
source_fit_file = Path('/tmp/neighbor-source-v76/run.py')
source_fit_ast = ast.parse(source_fit_file.read_text())
source_fit_ast.body = [node for node in source_fit_ast.body
                       if isinstance(node, ast.FunctionDef) and node.name in ('design','fit')]
exec(compile(source_fit_ast, str(source_fit_file), 'exec'))

baseline_file = Path('/tmp/baseline-command-forecast-audit/run.py')
baseline_ast = ast.parse(baseline_file.read_text())
baseline_ast.body = [node for node in baseline_ast.body
                     if isinstance(node, ast.FunctionDef) and node.name == 'predict']
baseline_namespace = dict(np=np, p=p)
exec(compile(baseline_ast, str(baseline_file), 'exec'), baseline_namespace)
baseline_predict = baseline_namespace['predict']
with np.load(root/parent['reference_profile']/'trajectory.npz') as z:
    root_actions, root_discrete = z['actions'], z['discrete']


def check_manifest():
    manifest = read(D/'manifest.json')
    assert all(sha(Path(file)) == digest for file,digest in manifest.items())


def issue_state(origin):
    observer = ThermalLoadPolicy(meta['meta'], None, meta['config'])
    for t in range(origin+1):
        observation = rootobs[t].astype(float)
        temperature = observation[observer.t_indices]*observer._zone_std + observer._zone_mean
        now, free = observer._update(temperature)
        if t == origin:
            command, previous_observation = observer.history[-1]
            g, supply, coil = observer._physical(command, previous_observation, temperature)
            return dict(obs=observation.copy(), delayed=temperature.copy(), now=now.copy(),
                        delta=now-temperature, previous_net_q=coil+g*(supply-now),
                        matured_net_q=observer.previous_q.copy(), theta=observer.theta.copy(),
                        linear_drift=np.clip((temperature-(rootobs[t-6,observer.t_indices].astype(float)
                                            *observer._zone_std+observer._zone_mean))/6., -.25,.25))
        observer.history.append((dict(continuous_action=root_actions[t].copy(),
                                      discrete_action=root_discrete[t].copy()), observation.copy()))
    raise AssertionError('Origin state missing')


def fit_models():
    models = {}
    for neighbor,label in [(False,'own'),(True,'neighbor')]:
        coefficients, diagnostics = fit(train, neighbor)
        models[label] = coefficients
    with np.load('/tmp/neighbor-source-v76/models.npz') as z:
        np.testing.assert_array_equal(models['own'], z['full-own'])
        np.testing.assert_array_equal(models['neighbor'], z['full-neighbor'])
    return models


def evaluate_response(item, state, coefficients, neighbor, baseline_method, horizon=None):
    base, alternate = item['branches']
    steps = (160 if item['family']=='v45' else 36) if horizon is None else horizon
    plans = [dict(actions=raw['actions'], discrete=raw['discrete']) for raw in (base,alternate)]
    oracle_observations = None
    if baseline_method == 'oracle':
        baseline_start = base['temperature'][1:steps+1]
        baseline_end = base['temperature'][2:steps+2]
        oracle_observations = [base['observations'], alternate['observations']]
    else:
        forecast = baseline_predict(plans[0], steps, state, baseline_method)
        baseline_start, baseline_end = forecast['start'], forecast['end']
    return predict_response(plans[0], plans[1], baseline_start, baseline_end,
                            state['obs'], coefficients, G, p._physical,
                            neighbor, oracle_observations)


def metric(error, target):
    return dict(rmse_k=float(np.sqrt(np.mean(error**2))),
                p95_k=float(np.quantile(abs(error), .95)),
                worst_room_p95_k=float(np.quantile(abs(error), .95,axis=0).max()),
                response_rms_k=float(np.sqrt(np.mean(target**2))), samples=int(error.size))


def main():
    check_manifest()
    assert not (D/'report.json').exists()
    models = fit_models()
    np.savez_compressed(D/'models.npz', **models, adjacency=G)
    snapshot_checks = []
    for item in train:
        origin = item['origin']
        state = issue_state(origin)
        old = Path('/tmp/baseline-command-forecast-audit')/f"{item['family']}-{origin}.npz"
        with np.load(old) as z:
            for name,value in state.items():
                np.testing.assert_array_equal(value, z['initial_'+name])
        snapshot_checks.append(dict(family=item['family'], origin=origin, exact=True))
    rows, residuals, runtime = {}, {}, []
    for family in ('v45','v35'):
        for origin in pr['test_'+family]:
            item = load(family, origin)
            state = issue_state(origin)
            key = f'{family}-{origin}'
            target = item['y']
            predictions = {}
            source_diagnostics = {}
            for neighbor,label in [(False,'own'),(True,'neighbor')]:
                for method in ('arx','linear','oracle'):
                    name = label+'_'+method
                    response = evaluate_response(item, state, models[label], neighbor, method)
                    predictions[name] = response['temperature']
                    source_diagnostics[name] = response['diagnostics']
                    if method != 'oracle':
                        prefix = evaluate_response(item,state,models[label],neighbor,method,horizon=12)
                        np.testing.assert_array_equal(prefix['temperature'], response['temperature'][:12])
                        np.testing.assert_array_equal(prefix['power_kw'], response['power_kw'][:12])
            old_file = Path('/tmp/physical-lag-inference-v74')/(key+'.npz')
            assert sha(old_file) == read(old_file.parent/'terminal-hashes.json')[old_file.name]
            inputs[str(old_file)] = sha(old_file)
            with np.load(old_file) as z:
                np.testing.assert_array_equal(target,z['target'])
                predictions['v74_own'] = z['own']
                predictions['v74_graph'] = z['graph']
                np.testing.assert_allclose(predictions['own_linear'],z['own'],rtol=0,atol=1e-10)
            rows[key] = dict(metrics={}, source_diagnostics=source_diagnostics)
            for name,predicted in predictions.items():
                rows[key]['metrics'][name] = {}
                for tag,h in [('6',6),('12',12),('36',36),('full',len(target))]:
                    error = predicted[:h]-target[:h]
                    actual = target[:h]
                    rows[key]['metrics'][name][tag] = metric(error,actual)
                    residuals[(family,origin,name,tag)] = (error,actual)
            np.savez_compressed(D/(key+'.npz'),target=target, **predictions,
                                **{'state_'+name:value for name,value in state.items()})
            # Primary inference can only reach issue/past observations and explicit plans.
            root_future = rootobs[origin+1:].copy()
            try:
                for fill in (-1234.,1234.):
                    altered = copy.deepcopy(item)
                    for raw in altered['branches']:
                        raw['observations'][1:] = fill
                        raw['temperature'][1:] = fill
                    altered['y'][:] = fill
                    altered['q'][:] = fill
                    rootobs[origin+1:] = fill
                    poisoned_state = issue_state(origin)
                    for name in state:
                        np.testing.assert_array_equal(state[name],poisoned_state[name])
                    for neighbor,label in [(False,'own'),(True,'neighbor')]:
                        result = evaluate_response(altered,poisoned_state,models[label],neighbor,'arx')
                        np.testing.assert_array_equal(result['temperature'],predictions[label+'_arx'])
                    runtime.append(dict(family=family, origin=origin,fill=fill,state_exact=True,
                                        primary_predictions_exact=True))
            finally:
                rootobs[origin+1:] = root_future
            print(key,{label:rows[key]['metrics'][label]['12']['rmse_k']
                       for label in predictions},flush=True)
    pooled = {}
    for family in ('v45','v35','all'):
        pooled[family] = {}
        for h in ('6','12','36','full'):
            pooled[family][h] = {}
            for label in ('neighbor_arx','own_arx','neighbor_linear','own_linear',
                          'neighbor_oracle','own_oracle','v74_own','v74_graph'):
                selected = [(e,y) for (f,o,l,hh),(e,y) in residuals.items()
                            if l==label and hh==h and (family=='all' or f==family)]
                pooled[family][h][label] = metric(np.concatenate([e for e,y in selected]),
                                                 np.concatenate([y for e,y in selected]))
    checks = {f'{family}_first{h}_absolute_bounds':
              pooled[family][h]['neighbor_arx']['rmse_k']<=.3 and
              pooled[family][h]['neighbor_arx']['p95_k']<=.6
              for family in ('v45','v35') for h in ('6','12')}
    for file,digest in inputs.items():
        assert sha(Path(file)) == digest
    check_manifest()
    report = dict(protocol_sha256=sha(D/'protocol.json'),script_sha256=sha(Path(__file__)),
                  models_sha256=sha(D/'models.npz'),inputs=inputs,
                  source_coefficients_exact_v76=True, snapshot_checks=snapshot_checks,
                  runtime=runtime,per_origin=rows,pooled=pooled,checks=checks,
                  qualifies_model_further_research=all(checks.values()),
                  actual_control_or_public_gain=False,
                  packages={key:importlib.metadata.version(key) for key in ('numpy','scipy')})
    (D/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('checks',checks,flush=True)


if __name__=='__main__':
    main()
