"""Estimate only the fan/compressor change on unchanged room heat trajectories.
Abort on differences in air supply temperature or in any other command.
This check is kept separate from direct simulation receipts.
"""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,hashlib,types
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[2]))
sys.path.insert(0,str(D/'final'))
from controller import make_policy
from report import load,read,sha
costs=types.ModuleType('meter')
costs.__file__=str(D.parent/'v114-water-closing-20261212/budget.py')
exec(Path(costs.__file__).read_text().split('def analyze(path):')[0],costs.__dict__)
folder=D/'meter'
folder.mkdir(exist_ok=True)
def measure(weather):
    base=D/'balanced'/(weather+'.json')
    receipt,o,a,d,r=load(base)
    meta=read(base.with_suffix('.inputs.json'))['meta']
    policy=make_policy(meta,None)
    ac=[];ds=[]
    for x in o[:-1]:
        cmd=policy.get_action(x)
        ac.append(cmd['continuous_action']);ds.append(cmd['discrete_action'])
    new=np.stack(ac)
    assert np.array_equal(np.stack(ds),d)
    changes=np.where(a!=new)
    assert set(changes[1])<=set(meta['recirculation_indices']),(weather,set(changes[1])-set(meta['recirculation_indices']))
    a=a.astype(float)
    room=o[:,policy.t_indices].astype(float)*policy._zone_std+policy._zone_mean
    saving=np.zeros(len(a))
    e,g=costs.prices(meta,receipt['pair'])
    min_gap=999.
    for j,(ctrl,idx) in enumerate(zip(policy.ahu_controllers,policy.groups)):
        k=ctrl['recirc_idx']
        select=np.where(a[:,k]!=new[:,k])[0]
        if not len(select):continue
        assert (new[select,k]==-1.).all()
        assert d[select,j].all()
        outside=o[:,ctrl['oat_idx']].astype(float)
        recirc=np.minimum(.7,.5*(a[:,k]+1.))
        ts=295.+10.*a[:,ctrl['temp_idx']]
        pressure=np.maximum(200.,1000*(a[:,ctrl['pressure_idx']]+1.))
        damp=np.maximum(.1,(a[:,[z['damper_idx'] for z in ctrl['zones']]]+1.)/2)
        flow=np.minimum(20.,2.*np.sqrt(pressure/2000.)*damp.sum(1))
        start=(room[1:,idx]*damp).sum(1)/damp.sum(1)
        original=recirc*start+(1.-recirc)*outside[:-1]
        slack=float(np.min((np.minimum(outside[:-1],original)-ts)[select]))
        assert slack>.001,(weather,slack)
        min_gap=min(slack,min_gap)
        i=select[select<len(a)-1]
        # The last reading has no delayed end temperature. Give it zero credit.
        end=(room[i+2][:,idx]*damp[i]).sum(1)/damp[i].sum(1)
        oat=outside[i+1]
        old=np.maximum(0.,oat+recirc[i]*(end-oat)-ts[i])
        fresh=np.maximum(0.,oat-ts[i])
        saving[i]+=flow[i]*(1207.2/3.5*(old-fresh)-pressure[i]*recirc[i]/.9)*e[i]
    result=dict(weather=weather,steps=len(a),base_sha=sha(base.with_suffix('.npz')),controller_sha256=sha(D/'final/controller.py'),
        changed=int(len(changes[0])),only_recirculation_changed=True,min_gap_K=min_gap,
        excluded_last_step_changes=int(sum(changes[0]==len(a)-1)),before=receipt['score'],meter_delta=float(saving.mean()),
        estimated_score=float(receipt['score']-saving.mean()),kind='Recalculated fan and compressor power on recorded balanced thermal history, not an independent rollout.')
    for name in ['air','final']:
        f=D/name/(weather+'.json')
        if not f.exists():continue
        alt,oo,aa,dd,rr=load(f)
        assert np.array_equal(new,aa) and np.array_equal(d,dd)
        assert np.array_equal(o[:,policy.t_indices],oo[:,policy.t_indices])
        assert np.array_equal(rr[:,1],r[:,1])
        result.update(meter_check_mean_abs_error=float(np.mean(abs((rr[:-1,0]-r[:-1,0])-saving[:-1]))),
            measured_score=alt['score'],verified_identical_actions=8640,matched_source=str(f.relative_to(D)),measured_raw_sha256=alt['raw_sha256'])
    (folder/(weather+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)
for w in sys.argv[1:]:measure(w)
