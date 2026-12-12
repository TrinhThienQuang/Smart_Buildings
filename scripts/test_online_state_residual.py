"""Evaluate a bounded per-room online correction with explicit delayed label maturity."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
import numpy as np
from estimate_delayed_state import ROOT,read,write,sha,episode,extract,V57,V45,V63
D=ROOT/'experiments/evidence/v69-causal-residual-20261211'
V35=ROOT/'experiments/evidence/v35-controlled-excitation-20261211'


def online(x):
    n,rooms,_=x.shape
    raw=np.zeros((n,rooms))
    gram=np.zeros((rooms,7,7))
    rhs=np.zeros((rooms,7))
    coef=np.zeros_like(rhs)
    ridge=np.diag([2.,.05,.05,.05,.25,.25,.25])
    previous=None
    for t,features in enumerate(x):
        # The residual of issue t-1 is available from the current sensor.
        latest=features[:,5]
        if previous is not None:
            gram*=.98
            rhs*=.98
            gram+=previous[:,:,None]*previous[:,None,:]
            rhs+=previous*np.clip(latest,-2.,2.)[:,None]
        if t%6==0:
            coef=np.linalg.solve(gram+ridge,rhs[:,:,None])[:,:,0]
        change=features[:,9]*(features[:,10]+features[:,11]-features[:,12])
        col=np.column_stack((np.ones(rooms),latest,features[:,6],features[:,7],features[:,0],features[:,1],change))
        previous=np.clip(col,-2.,2.)
        raw[t]=np.clip((coef*previous).sum(1),-1.,1.)
    return raw


def score(name):
    first=288
    if name in ('fairbanks_1','phoenix_5'):
        sm=read(V63/f'full-{name}.json')
        path=ROOT/sm['source']
        assert sha(path)==sm['source_hash']
        m=read(ROOT/'results/vacancy-thermal-20261208'/('full-building_train_1-'+name)/'metadata.json')
    elif name.isdigit():
        row=read(V57/'report.json')['sources'][int(name)]
        folder=ROOT/row['profile']
        s,m,_,_=episode(folder,read(folder/'summary.json')['options'],8640)
        assert m['building'] in ('building_train_7','building_train_8') and s['trajectory_sha256']==row['sha256']
        path=folder/'trajectory.npz'
    else:
        first_text,arm=name.split('-')
        origin=int(first_text)
        assert origin in (744,2292,4308) and arm in ('baseline','excited')
        pr=read(V35/'protocol.json')
        folder=ROOT/pr['reference_profile']
        _,m,base,_=episode(folder,pr['options'],8640)
        root=V45 if origin==744 else ROOT/pr['result_root']
        branch=root/f'origin-{origin}'
        path=branch/(arm+'.npz')
        sm=read(branch/'summary.json')
        digest=sm['sha256'][path.name] if origin==744 else sm['branch_hashes'][arm]
        assert sha(path)==digest
        first=origin+1
    with np.load(path) as z:
        obs,a,d=z['observations'],z['actions'],z['discrete']
    if '-' in name:
        np.testing.assert_array_equal(obs[0],base[origin])
        obs=np.concatenate((base[:origin],obs))
        with np.load(folder/'trajectory.npz') as z:
            a=np.concatenate((z['actions'][:origin],a))
            d=np.concatenate((z['discrete'][:origin],d))
    # Collect from the first point with the required 2-hour temperature history.
    start=24
    x,y=extract(m,obs,a,d,start,1)
    steps=len(a)-start
    x=x.reshape(steps,-1,x.shape[-1])
    y=y.reshape(steps,-1)
    np.testing.assert_allclose(x[1:,:,5],y[:-1],rtol=1.e-7,atol=1e-7)
    corrected=online(x)
    if name=='744-excited':
        cut=len(x)-64
        altered=x.copy()
        altered[cut+1:]=0.
        np.testing.assert_array_equal(corrected[:cut+1],online(altered)[:cut+1])
    ix=slice(first-start,None)
    target=y[ix]
    residuals=np.stack((target,target-x[ix,:,5],target-corrected[ix]),axis=-1)
    active=np.abs(x[ix,:,0])>=.25
    path=D/(name+'.npz')
    np.savez_compressed(path,errors=residuals.astype('float32'),active=active)
    write(D/(name+'.json'),dict(source=str(name),building=m['building'],rows=target.size,first=first,raw_sha256=sha(path)))
    print(name,target.size,flush=True)


def report():
    lookup={}
    for f in D.glob('*.npz'):
        sm=read(f.with_suffix('.json'))
        assert sha(f)==sm['raw_sha256']
        with np.load(f) as z:
            err=z['errors'].astype(float).reshape(-1,3)
            active=z['active'].ravel()
        k=sm['building'] if f.stem.isdigit() else f.stem
        lookup.setdefault(k,[]).append((err,active))
    lookup['held']=lookup['building_train_7']+lookup['building_train_8']
    metrics={}
    for key,parts in lookup.items():
        error=np.concatenate([a for a,_ in parts])
        active=np.concatenate([b for _,b in parts])
        rms=np.mean(error**2,axis=0)**.5
        metrics[key]=dict(rows=len(error),rmse=rms.tolist(),p95=np.quantile(abs(error),.95,axis=0).tolist(),
            active_rows=int(active.sum()),active_rmse=(np.mean(error[active]**2,axis=0)**.5).tolist() if active.any() else None,
            gain=1-rms[2]/rms[0])
    h=metrics['held']
    passed=(h['gain']>=.20 and h['p95'][2]<h['p95'][0] and h['active_rmse'][0]-h['active_rmse'][2]>=.02
            and all(metrics[k]['gain']>0 for k in ('building_train_7','building_train_8','fairbanks_1','phoenix_5'))
            and all(metrics[f'{i}-{a}']['gain']>=.05 for i in (744,2292,4308) for a in ('baseline','excited')))
    write(D/'report.json',dict(metrics=metrics,passes=bool(passed),order=['legacy','last_error','online']))
    print({k:v['gain'] for k,v in metrics.items()},passed,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='report':
        report()
    else:
        score(sys.argv[1])
