import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,numpy as np,sys,types
D=Path(__file__).resolve().parent
def factory(folder):
    mod=types.ModuleType(folder)
    sys.modules[folder]=mod
    exec(compile((D/folder/'controller.py').read_text(),folder,'exec'),mod.__dict__)
    return mod.make_policy
old,new,air=[factory(n) for n in ('balanced','clean','air')]
rows=[]
for w,count in [('fairbanks_8',2410),('denver_6',900),('phoenix_3',700)]:
    src=next(Path(row['source']) for row in json.loads((D.parent/'v114-water-closing-20261212/budget.json').read_text())['rows'] if row['pair'][1]==w)
    m=json.loads(src.with_suffix('.inputs.json').read_text())['meta']
    a,b,c=[make(m,None) for make in (old,new,air)]
    obs=np.load(src)['observations']
    changed=0
    for t,o in enumerate(obs[:count]):
        act=a.get_action(o); other=b.get_action(o); fresh=c.get_action(o)
        for k in act:
            assert np.array_equal(act[k],other[k]),(w,t,k)
        if not t:first=fresh
        assert np.array_equal(fresh['discrete_action'],other['discrete_action'])
        affected=np.flatnonzero(fresh['continuous_action']!=other['continuous_action'])
        assert set(affected)<=set(m['recirculation_indices']),(w,t,affected)
        changed+=len(affected)
        for k in fresh:assert np.array_equal(fresh[k],c.history[-1][0][k])
    c.reset()
    restart=c.get_action(obs[0])
    for k in first:assert np.array_equal(first[k],restart[k])
    rows.append(dict(weather=w,commands=count,clean_matches=True,only_air_changes=changed,reset_correct=True))
    print(rows[-1],flush=True)
(D/'check.json').write_text(json.dumps(rows,indent=2))
