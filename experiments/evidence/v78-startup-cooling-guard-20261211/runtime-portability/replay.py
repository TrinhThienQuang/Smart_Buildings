"""Replay all V78 commands under isolated NumPy2.1 with no repository imports."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,importlib.util,json,hashlib,time,platform
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=D.parent
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not any(k=='smart_buildings' or k.startswith('smart_buildings.') for k in sys.modules)
for p,digest in read(D/'source-manifest.json').items():assert sha(Path(p))==digest,p
spec=importlib.util.spec_from_file_location('portable_standalone_core',D/'standalone_core.py');core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core)
rows=[]
for panel in [V78/'train/full-panel.json',V78/'transfer/dev-panel.json']:
 for row in read(panel)['rows']:
    b,w=row['pair'];src=Path(row['source']);assert sha(src)==row.get('sha256',row.get('source_hash'))
    meta=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json');assert meta['config']==core.FROZEN_CONFIG
    with np.load(src) as z:obs,a,d=[z[k] for k in ('observations','actions','discrete')]
    t0=time.process_time();p=core.make_policy(meta['meta']);construct=time.process_time()-t0;elapsed=[]
    for t in range(8640):
        tick=time.process_time();cmd=p.get_action(obs[t]);elapsed.append(time.process_time()-tick)
        if not np.array_equal(cmd['continuous_action'],a[t]) or not np.array_equal(cmd['discrete_action'],d[t]):
            info=dict(passes=False,pair=[b,w],first_mismatch=t,max_action_error=float(abs(cmd['continuous_action']-a[t]).max()),python=platform.python_version(),numpy=np.__version__,core_sha256=sha(D/'standalone_core.py'))
            (D/'numpy21-failure.json').write_text(json.dumps(info,indent=2)+'\n');raise AssertionError(info)
    p.reset()
    for t in range(24):
        cmd=p.get_action(obs[t]);np.testing.assert_array_equal(cmd['continuous_action'],a[t]);np.testing.assert_array_equal(cmd['discrete_action'],d[t])
    result=dict(pair=[b,w],exact_commands=8640,reset_exact_commands=24,source=str(src),source_sha256=sha(src),constructor_cpu_s=construct,total_calls_cpu_s=sum(elapsed),p99_call_cpu_s=float(np.quantile(elapsed,.99)),max_call_cpu_s=max(elapsed));rows.append(result);print(result,flush=True)
assert not any(k=='smart_buildings' or k.startswith('smart_buildings.') for k in sys.modules)
for path,digest in read(D/'source-manifest.json').items():assert sha(Path(path))==digest,path
report=dict(passes=True,rows=rows,commands=129600,reset_commands=360,python=platform.python_version(),numpy=np.__version__,repository_imports=False,core_sha256=sha(D/'standalone_core.py'),manifest_sha256=sha(D/'source-manifest.json'),script_sha256=sha(Path(__file__)),scope='Technical isolated standalone replay only. Does not change V78 score/gates or establish Kaggle target; no notebook generated.')
(D/'numpy21-replay.json').write_text(json.dumps(report,indent=2)+'\n');print('Exact isolated commands',report['commands'],flush=True)
