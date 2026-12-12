import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json
import hashlib
import sys
import importlib.metadata
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
root=Path('/home/sora/Downloads/Smart_Buildings')
sys.path[:0]=[str(root/'scripts'),str(root)]
from estimate_delayed_state import adjacency
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
D=Path('/tmp/physical-lag-inference-v74')
read=lambda f:json.loads(Path(f).read_text())
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
pr=read(D/'protocol.json')
parent=read(root/'experiments/evidence/v35-controlled-excitation-20261211/protocol.json')
meta=read(root/parent['reference_profile']/'metadata.json')
p=AlignedBandPolicy(meta['meta'],None,meta['config'],**parent['options'])
n=len(p.zones)
G=adjacency(meta['meta'],[z['vav_id'] for z in p.zones])
with np.load(root/parent['reference_profile']/'trajectory.npz') as z:
    rootobs=z['observations']
inputs={str(root/parent['reference_profile']/'trajectory.npz'):sha(root/parent['reference_profile']/'trajectory.npz')}

def load(family,origin):
    if family=='v45':
        folder=root/f'experiments/evidence/v45-orthogonal-spatial-20261211/origin-{origin}'
        expected=read(root/'experiments/evidence/v45-orthogonal-spatial-20261211/report.json')['rows'][str(origin)]['sha256']
        steps=160
    else:
        folder=root/f'results/v35-controlled-excitation-20261211/origin-{origin}'
        expected=read(folder/'summary.json')['branch_hashes']
        steps=36
    branches=[]
    for name in ('baseline','excited'):
        f=folder/(name+'.npz')
        h=sha(f)
        assert h==expected[name+'.npz' if family=='v45' else name]
        inputs[str(f)]=h
        with np.load(f) as z:
            raw={key:z[key] for key in z.files}
        raw['temperature']=raw['observations'][:,p.t_indices].astype(float)*p._zone_std+p._zone_mean
        branches.append(raw)
    base,alt=branches
    np.testing.assert_array_equal(base['observations'][0],alt['observations'][0])
    np.testing.assert_array_equal(base['observations'][0],rootobs[origin])
    y=alt['temperature'][2:steps+2]-base['temperature'][2:steps+2]
    powers=[]
    for raw in branches:
        qq=[]
        for j in range(steps):
            cmd={'continuous_action':raw['actions'][j],'discrete_action':raw['discrete'][j]}
            g,supply,coil=p._physical(cmd,raw['observations'][j],raw['temperature'][j+1])
            qq.append([coil/1000.,g*(supply-raw['temperature'][j+2])/1000.])
        powers.append(np.asarray(qq))
    return dict(family=family,origin=origin,branches=branches,y=y,q=powers[1]-powers[0])

train=[load(family,o) for family in ('v45','v35') for o in pr['train_'+family]]

def fit(spatial):
    coefficients=[]
    for z in range(n):
        designs=[]
        targets=[]
        weights=[]
        for item in train:
            y,q=item['y'],item['q']
            before=np.vstack((np.zeros((1,n)),y[:-1]))
            older=np.vstack((np.zeros((2,n)),y[:-2]))
            columns=[-before[:,z],before[:,z]-older[:,z]]
            if spatial:
                columns.append(before@G[z]-before[:,z])
            oldq=np.concatenate((np.zeros_like(q[:1]),q[:-1]))
            columns.extend([q[:,0,z],q[:,1,z],oldq[:,0,z],oldq[:,1,z]])
            designs.append(np.column_stack(columns))
            targets.append(np.diff(np.r_[0.,y[:,z]]))
            weights.append(np.full(len(y),1/len(y)))
        X=np.vstack(designs)
        target=np.concatenate(targets)
        w=np.concatenate(weights)
        scale=np.sqrt(np.average(X**2,weights=w,axis=0))
        scale=np.where(scale>1e-12,scale,1.)
        lower_bounds=np.array([0.,0.]+([0.] if spatial else [])+[0.,0.,-3.,-3.])*scale
        upper_bounds=np.array([.5,.95]+([.25] if spatial else [])+[3.,3.,0.,0.])*scale
        design=np.vstack((X/scale*np.sqrt(w[:,None]),np.sqrt(.001*w.sum())*np.eye(len(scale))))
        label=np.r_[target*np.sqrt(w),np.zeros(len(scale))]
        fit=lsq_linear(design,label,bounds=(lower_bounds,upper_bounds),tol=1e-12,max_iter=300)
        assert fit.success
        coefficients.append(fit.x/scale)
    return np.stack(coefficients)

models={False:fit(False),True:fit(True)}
# Independent full-fit execution of the frozen train-only diagnostic function.
import ast
memory_source=Path('/tmp/physical-forcing-memory-diagnosis/run.py')
helpers=ast.parse(memory_source.read_text())
helpers.body=[node for node in helpers.body if isinstance(node,ast.FunctionDef) and node.name in ('design','fit_memory')]
check_namespace=dict(np=np,n=n,G=G,lsq_linear=lsq_linear)
exec(compile(helpers,str(memory_source),'exec'),check_namespace)
independent_graph,independent_corr=check_namespace['fit_memory'](train,True)
np.testing.assert_array_equal(models[True],independent_graph)
np.savez_compressed(D/'models.npz',graph=models[True],own=models[False],adjacency=G)

def predict(item,coef,spatial,oracle=False):
    base,alt=item['branches']
    obs0=base['observations'][0].astype(float)
    t0=base['temperature'][0]
    past=rootobs[item['origin']-6,p.t_indices].astype(float)*p._zone_std+p._zone_mean
    drift=np.clip((t0-past)/6.,-.25,.25)
    prior=np.zeros(n)
    older=np.zeros(n)
    output=[]
    previous_power=np.zeros((2,n))
    source_index=3 if spatial else 2
    bc,ba,lc,la=coef[:,source_index:].T
    for j in range(len(base['actions'])-2):
        base_start=base['temperature'][j+1] if oracle else t0+(j+1)*drift
        base_end=base['temperature'][j+2] if oracle else t0+(j+2)*drift
        physical=[]
        for raw,start in [(base,base_start),(alt,base_start+prior)]:
            obs=raw['observations'][j].astype(float) if oracle else obs0
            cmd={'continuous_action':raw['actions'][j],'discrete_action':raw['discrete'][j]}
            physical.append(p._physical(cmd,obs,start))
        g0,ts0,coil0=physical[0]
        g1,ts1,coil1=physical[1]
        k,m=coef[:,:2].T
        numerator=(1-k)*prior+m*(prior-older)
        if spatial:
            numerator+=coef[:,2]*(G@prior-prior)
        coil_delta_kw=(coil1-coil0)/1000.
        affine_air_delta_kw=((g1*ts1-g0*ts0)-(g1-g0)*base_end)/1000.
        numerator+=bc*coil_delta_kw+ba*affine_air_delta_kw
        numerator+=lc*previous_power[0]+la*previous_power[1]
        current=numerator/(1+ba*g1/1000.)
        previous_power=np.stack((coil_delta_kw,affine_air_delta_kw-g1*current/1000.))
        output.append(current)
        older,prior=prior,current
    return np.asarray(output)


def radius(coef,spatial):
    k,m=coef[:,:2].T
    A=np.diag(1-k+m)
    if spatial:
        A+=coef[:,2,None]*(G-np.eye(n))
    matrix=np.block([[A,np.diag(-m)],[np.eye(n),np.zeros((n,n))]])
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def metrics(error,y):
    return dict(rmse_k=float(np.sqrt(np.mean(error**2))),p95_k=float(np.quantile(abs(error),.95)),worst_room_p95_k=float(np.quantile(abs(error),.95,axis=0).max()),response_rms_k=float(np.sqrt(np.mean(y**2))),samples=int(error.size))

results={}
residuals={}
for family in ('v45','v35'):
    for origin in pr['test_'+family]:
        item=load(family,origin)
        key=f'{family}-{origin}'
        y=item['y']
        preds={}
        for spatial,coef in models.items():
            label='graph' if spatial else 'own'
            preds[label]=predict(item,coef,spatial)
            preds[label+'_oracle']=predict(item,coef,spatial,True)
        f=Path('/tmp/variable-physical-graph-v73')/(key+'.npz')
        assert sha(f)==read(Path('/tmp/variable-physical-graph-v73')/'terminal-hashes.json')[f.name]
        inputs[str(f)]=sha(f)
        with np.load(f) as z:
            np.testing.assert_allclose(y,z['target'],rtol=0,atol=1e-10)
            preds['v73_graph_current']=z['graph']
            preds['v73_own_current']=z['own']
        results[key]={}
        for label,pred in preds.items():
            results[key][label]={}
            for tag,h in [('6',6),('12',12),('36',36),('full',len(y))]:
                error=pred[:h]-y[:h]
                yy=y[:h]
                results[key][label][tag]=metrics(error,yy)
                residuals[(family,origin,label,tag)]=(error,yy)
        np.savez_compressed(D/(key+'.npz'),target=y,**preds)

pooled={}
for family in ('v45','v35','all'):
    pooled[family]={}
    for h in ('6','12','36','full'):
        pooled[family][h]={}
        for label in ('graph','own','graph_oracle','own_oracle','v73_graph_current','v73_own_current'):
            selected=[(e,y) for (f,o,l,hh),(e,y) in residuals.items() if l==label and hh==h and (family=='all' or f==family)]
            if selected:
                pooled[family][h][label]=metrics(np.concatenate([e for e,y in selected]),np.concatenate([y for e,y in selected]))
        if 'graph' in pooled[family][h] and 'own' in pooled[family][h]:
            pooled[family][h]['gain_vs_own']=1-pooled[family][h]['graph']['rmse_k']/pooled[family][h]['own']['rmse_k']
checks={'pooled_first12_gain_vs_v73_graph_at_least10pct':1-pooled['all']['12']['graph']['rmse_k']/pooled['all']['12']['v73_graph_current']['rmse_k']>=.1,'both_family_first12_absolute_bounds':all(pooled[f]['12']['graph']['rmse_k']<=.3 and pooled[f]['12']['graph']['p95_k']<=.6 for f in ('v45','v35'))}
# Primary inference must ignore all future truth arrays, including labels.
import copy
runtime=[]
for family in ('v45','v35'):
    for origin in pr['test_'+family]:
        original=load(family,origin)
        for spatial,coef in models.items():
            expected=predict(original,coef,spatial)
            for fill in (-1234.,1234.):
                altered=copy.deepcopy(original)
                for branch in altered['branches']:
                    branch['observations'][1:]=fill
                    branch['temperature'][1:]=fill
                altered['y'][:]=fill
                altered['q'][:]=fill
                observed=predict(altered,coef,spatial)
                np.testing.assert_array_equal(expected,observed)
            runtime.append(dict(family=family,origin=origin,graph=spatial,steps=len(expected),future_truth_invariant=True))
checks['future_truth_invariance_all_models']=all(row['future_truth_invariant'] for row in runtime)
for file,digest in inputs.items():
    assert sha(Path(file))==digest
report=dict(protocol_sha256=sha(D/'protocol.json'),script_sha256=sha(Path(__file__)),models_sha256=sha(D/'models.npz'),runtime=runtime,independent_graph_coefficients_exact=True,memory_source_sha256=sha(memory_source),packages={k:importlib.metadata.version(k) for k in ('numpy','scipy')},inputs=inputs,model_parameters_quantiles={('graph' if spatial else 'own'):np.quantile(coef,[0,.5,1],axis=0).tolist() for spatial,coef in models.items()},passive_spectral_radius={('graph' if spatial else 'own'):radius(coef,spatial) for spatial,coef in models.items()},pooled=pooled,per_origin=results,diagnostic_checks=checks,all_diagnostic_checks=all(checks.values()),actual_control_or_public_gain=False)
(D/'report.json').write_text(json.dumps(report,indent=2)+'\n')
for family in pooled:
    print(family,{h:{label:round(v['rmse_k'],6) for label,v in mm.items() if isinstance(v,dict)} for h,mm in pooled[family].items()})
print('checks',checks)
