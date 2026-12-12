import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import importlib.util
import json
from pathlib import Path
import numpy as np
D = Path('/tmp/coupled-plan-forecast-v77')
spec = importlib.util.spec_from_file_location('frozen_v77',D/'run.py')
v77 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v77)
v77.check_manifest()
report = v77.read(D/'report.json')
with np.load(D/'models.npz') as z:
    models = dict(own=z['own'],neighbor=z['neighbor'])
    adjacency = z['adjacency']
replayed, residuals, all_conditions = [], [], []
for family in ('v45','v35'):
    for origin in v77.pr['test_'+family]:
        key = f'{family}-{origin}'
        item = v77.load(family,origin)
        state = v77.issue_state(origin)
        base,alternate = item['branches']
        steps = len(item['y'])
        with np.load(D/(key+'.npz')) as saved:
            np.testing.assert_array_equal(saved['target'],item['y'])
            for name,value in state.items():
                np.testing.assert_array_equal(value,saved['state_'+name])
            for neighbor,label in [(False,'own'),(True,'neighbor')]:
                coefficients = models[label]
                for method in ('arx','linear','oracle'):
                    name = label+'_'+method
                    replay = v77.evaluate_response(item,state,coefficients,neighbor,method)
                    np.testing.assert_array_equal(replay['temperature'],saved[name])
                    for tag,h in [('6',6),('12',12),('36',36),('full',steps)]:
                        observed = v77.metric(saved[name][:h]-saved['target'][:h],saved['target'][:h])
                        assert observed == report['per_origin'][key]['metrics'][name][tag]
                    if method == 'oracle':
                        baseline_start = base['temperature'][1:steps+1]
                        baseline_end = base['temperature'][2:steps+2]
                    else:
                        plan = dict(actions=base['actions'],discrete=base['discrete'])
                        forecast = v77.baseline_predict(plan,steps,state,method)
                        baseline_start,baseline_end = forecast['start'],forecast['end']
                    prior = np.zeros(len(coefficients))
                    older = np.zeros(len(coefficients))
                    previous_power = np.zeros((2,len(coefficients)))
                    for j,current in enumerate(saved[name]):
                        sources=[]
                        for raw,start in [(base,baseline_start[j]),(alternate,baseline_start[j]+prior)]:
                            observation = raw['observations'][j] if method=='oracle' else state['obs']
                            command=dict(continuous_action=raw['actions'][j],discrete_action=raw['discrete'][j])
                            sources.append(v77.p._physical(command,observation,start))
                        g0,ts0,coil0=sources[0]
                        g1,ts1,coil1=sources[1]
                        # Independent direct branch end-temperature power equation.
                        power=np.stack(((coil1-coil0)/1000.,
                                         (g1*(ts1-baseline_end[j]-current)
                                          -g0*(ts0-baseline_end[j]))/1000.))
                        k,m,bc,ba,lc,la=coefficients[:,:6].T
                        reconstructed=((1-k)*prior+m*(prior-older)+bc*power[0]+ba*power[1]
                                       +lc*previous_power[0]+la*previous_power[1])
                        if neighbor:
                            nc,na,nlc,nla=coefficients[:,6:].T
                            reconstructed+=(nc*(adjacency@power[0])+na*(adjacency@power[1])
                                            +nlc*(adjacency@previous_power[0])+nla*(adjacency@previous_power[1]))
                        residual=float(np.max(abs(current-reconstructed)))
                        assert residual < 1e-10
                        residuals.append(residual)
                        older,prior=prior,current
                        previous_power=power
                    replayed.append(dict(family=family,origin=origin,model=name,steps=steps,
                                         prediction_replay_exact=True,metrics_exact=True))
                    all_conditions.extend(row['matrix_condition'] for row in replay['diagnostics'])
for file,digest in report['inputs'].items():
    assert v77.sha(Path(file))==digest
v77.check_manifest()
verification=dict(script_sha256=v77.sha(Path(__file__)),source_hashes_rechecked=True,
                  raw_targets_exact=True,source_coefficients_exact_v76=report['source_coefficients_exact_v76'],
                  independent_direct_branch_power_equation_max_residual_k=max(residuals),
                  max_matrix_condition=max(all_conditions),replayed=replayed,
                  future_truth_poison_checks=report['runtime'],
                  no_new_fit_parameters_or_controller=True)
(D/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
print(json.dumps(verification,indent=2))
