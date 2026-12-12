"""Replay the standalone NumPy controller on five official 16-day trajectories."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import hashlib
import sys
import time
import types
import numpy as np
import check_joint_core_runtime as core
from assess_predictive_trials import ROOT,read,write,sha
from smart_buildings.learning.layout_recovery_policy import LayoutRecoveryPolicy

C=ROOT/'experiments/evidence/v60-layout-load-recovery-20261211'
D=ROOT/'experiments/evidence/v63-layout-panel-20261211'


def main():
    assert read(D/'screen-panel.json')['passes']
    core.JointEnergyPolicy=LayoutRecoveryPolicy
    source,identities=core.standalone_core()
    module=types.ModuleType('standalone_v60_trial')
    module.__file__='<standalone V60 qualification>'
    sys.modules[module.__name__]=module
    exec(compile(source,module.__file__,'exec'),module.__dict__)
    p=read(ROOT/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')
    frozen=read(C/'model.json')
    rows=[]
    for b,w in p['pairs']:
        ref=ROOT/'results/v32-joint-without-pressure-20261210'/f'screen-{b}-{w}'
        m=read(ref/'metadata.json')
        sm=read(D/f'screen-{w}.json')
        path=ROOT/sm['source']
        assert sha(path)==sm['source_hash'] and sha(ref/'metadata.json')==read(ref/'summary.json')['metadata_sha256']
        with np.load(path) as z:
            obs,a,d=z['observations'],z['actions'],z['discrete']
        start=time.perf_counter()
        policy=module.LayoutRecoveryPolicy(m['meta'],None,m['config'],recovery_model=frozen,**p['options'])
        setup_ms=(time.perf_counter()-start)*1e3
        elapsed=[]
        for i in range(4608):
            start=time.perf_counter()
            cmd=policy.get_action(obs[i])
            elapsed.append((time.perf_counter()-start)*1e3)
            np.testing.assert_array_equal(cmd['continuous_action'],a[i])
            np.testing.assert_array_equal(cmd['discrete_action'],d[i])
        issues=list(policy.risk_issues)
        policy.reset()
        prefix=2305 if w=='fairbanks_1' else 288
        for i in range(prefix):
            cmd=policy.get_action(obs[i])
            np.testing.assert_array_equal(cmd['continuous_action'],a[i])
            np.testing.assert_array_equal(cmd['discrete_action'],d[i])
        rows.append(dict(pair=[b,w],exact_steps=4608,reset_steps=prefix,issues=issues,setup_ms=setup_ms,
                         action_timing_ms=np.quantile(elapsed,[.5,.95,.99,1.]).tolist()))
        print(w,rows[-1]['exact_steps'],flush=True)
    assert all(sha(ROOT/f)==v for f,v in identities.items())
    write(D/'runtime_numpy21.json',dict(python=sys.version,numpy=np.__version__,rows=rows,core_sha256=hashlib.sha256(source.encode()).hexdigest(),
                    model_sha256=sha(C/'model.json'),sources=identities,scope='Standalone Python/NumPy action and reset replay. Simulator and RPC not replayed under this runtime.'))


if __name__=='__main__':
    main()
