"""Verify reward capture and locate transition feedback changes by phase."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import json
from pathlib import Path
import importlib.util
import sys
import numpy as np
D=Path(__file__).resolve().parent
R=D.parents[2]
sys.path[:0]=[str(D),str(R/'scripts'),str(R)]
spec=importlib.util.spec_from_file_location('v85_fixed_screen',D/'run.py')
screen=importlib.util.module_from_spec(spec);spec.loader.exec_module(screen)
read=screen.read
sha=screen.sha
rows=[]
for building,weather in screen.PAIRS:
    result=read(D/f'{weather}.json')
    source=D/f'{weather}.npz'
    assert sha(source)==result['raw_sha256']
    assert sha(D/'manifest.json')==result['manifest_sha256']
    metadata=read(R/f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json')
    with np.load(source) as z:obs,actions,discrete,rewards=[z[k] for k in ('observations','actions','discrete','reward')]
    baseline=Path(result['baseline_source']);assert sha(baseline)==result['baseline_sha256']
    with np.load(baseline) as z:base_obs,base_actions,base_discrete,base_reward=[z[k][:2880+(k=='observations')] for k in ('observations','actions','discrete','reward')]
    assert len(rewards)==2880 and len(obs)==2881
    np.testing.assert_array_equal(obs[:289],base_obs[:289])
    np.testing.assert_array_equal(actions[:288],base_actions[:288])
    np.testing.assert_array_equal(discrete[:288],base_discrete[:288])
    np.testing.assert_array_equal(rewards[:288],base_reward[:288])
    names=metadata['meta']['observation_field_names']
    indices=[i for i,name in enumerate(names) if name.startswith(('hod_','dow_')) or name in ('num_occupants','comfort_mode_now','comfort_mode_soon') or 'outside_air_temperature' in name]
    np.testing.assert_array_equal(obs[:,indices],base_obs[:,indices])
    weights=np.array([metadata['weights'][key] for key in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
    screen.assert_reward_reconstruction(rewards,weights)
    screen.assert_reward_reconstruction(base_reward,weights)
    assert result['score']==float(-rewards[:,0].mean())
    assert result['baseline']==float(-base_reward[:,0].mean())
    np.testing.assert_allclose(result['component_deltas'],(rewards[:,1:].mean(0)-base_reward[:,1:].mean(0))*weights,rtol=1e-12,atol=1e-15)
    controller=screen.build(metadata)
    phases=[];changed=[]
    for tick in range(2880):
        previous=controller.changed_calls
        previous_evaluated=controller.evaluated_calls
        command=controller.get_action(obs[tick])
        np.testing.assert_array_equal(command['continuous_action'],actions[tick])
        np.testing.assert_array_equal(command['discrete_action'],discrete[tick])
        parent=controller.parent
        opening=bool(obs[tick,parent.comfort_now_idx]>.5 and parent.margin_steady_steps<=36)
        if controller.evaluated_calls>previous_evaluated:
            assert tick>=288 and not parent.observed_vacant and (opening or parent.preparing)
        if controller.changed_calls>previous:
            changed.append(tick)
        phases.append('preparation' if parent.preparing else 'opening' if opening else 'other')
    assert controller.changed_calls==result['changed'] and controller.evaluated_calls==result['evaluated']
    accounting={}
    for label in ('preparation','opening','other'):
        mask=np.array(phases)==label
        accounting[label]=dict(steps=int(mask.sum()),changed_calls=sum(phases[t]==label for t in changed),
            net_mean_loss_delta=float((-(rewards[:,0]-base_reward[:,0]))[mask].sum()/2880),
            mean_component_delta=((rewards[mask,1:]-base_reward[mask,1:]).sum(0)*weights/2880).tolist())
    rows.append(dict(pair=[building,weather],prefix_exact=288,all_commands_replayed=2880,
        source_sha256=sha(source),phase_accounting=accounting,
        accounting_limit='Descriptive partition of evolved feedback differences; future states can carry prior-phase effects. It is not isolated causal attribution.'))
    print(weather,'audit passed',flush=True)
screen.check()
report=dict(integrity_passes=True,rows=rows,script_sha256=sha(Path(__file__)),scope='Independent second replay, reward/exogenous/prefix/source checks, no new physical rollout or threshold change.')
(D/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
