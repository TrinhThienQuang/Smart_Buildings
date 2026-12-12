"""Check disabled parity and actual history consistency on existing V78 tapes."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import sys,json,time
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings')
D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
V79=R/'experiments/evidence/v79-action-residual-20261211'
sys.path[:0]=[str(D),str(R/'experiments/evidence/v81-learned-damper-20261211'),str(V78),str(V79),str(R)]
from candidate import TransitionTargetPolicy as LearnedDamperPolicy
read=lambda p:json.loads(Path(p).read_text())
options=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')['options']
options['recovery_model']=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json')
model=read(V79/'portable-model.json')
results=[]
for w in ('denver_5','singapore_6'):
    metadata=read(R/f'results/vacancy-thermal-20261208/full-building_train_7-{w}/metadata.json')
    with np.load(V78/f'prescreen-{w}.npz') as z:
        observations,actions,discrete=z['observations'],z['actions'],z['discrete']
    controller=LearnedDamperPolicy(metadata['meta'],None,metadata['config'],learned_model=model,enable_learning=False,**options)
    for t in range(8640):
        actual=controller.get_action(observations[t])
        np.testing.assert_array_equal(actual['continuous_action'],actions[t])
        np.testing.assert_array_equal(actual['discrete_action'],discrete[t])
    controller.reset()
    enabled=LearnedDamperPolicy(metadata['meta'],None,metadata['config'],learned_model=model,**options)
    elapsed=time.monotonic()
    for t in range(576):
        command=enabled.get_action(observations[t])
        assert np.isfinite(command['continuous_action']).all() and (abs(command['continuous_action'])<=1).all()
        for key,value in command.items():
            np.testing.assert_array_equal(enabled.parent.history[-1][0][key],value)
            np.testing.assert_array_equal(enabled.engine.policy.history[-1][0][key],value)
        np.testing.assert_array_equal(enabled.parent.saved_actions[-1],command['continuous_action'])
    results.append(dict(weather=w,disabled_exact=8640,enabled_scoped_history_steps=576,
                        evaluated=enabled.evaluated_calls,changed=enabled.changed_calls,
                        enabled_seconds=time.monotonic()-elapsed))
    print(results[-1],flush=True)
(D/'check.json').write_text(json.dumps(dict(passes=True,rows=results,scope='Existing telemetry only, no physical feedback score'),indent=2)+'\n')
