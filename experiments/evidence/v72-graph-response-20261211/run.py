import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
root = Path('/home/sora/Downloads/Smart_Buildings')
sys.path[:0] = [str(root/'scripts'),str(root)]
from estimate_delayed_state import adjacency
from smart_buildings.learning.aligned_band_policy import AlignedBandPolicy
import ast
legacy_source = root/'scripts/identify_orthogonal_spatial_response.py'
legacy_tree = ast.parse(legacy_source.read_text())
legacy_tree.body = [node for node in legacy_tree.body if isinstance(node, ast.FunctionDef) and node.name in ('fit','predict')]
legacy_namespace = {'np':np}
exec(compile(legacy_tree,str(legacy_source),'exec'),legacy_namespace)
legacy_fit,legacy_predict = legacy_namespace['fit'],legacy_namespace['predict']
out = Path('/tmp/graph-lag-research-gap')
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
pr = read(out/'protocol.json')
parent = read(root/'experiments/evidence/v35-controlled-excitation-20261211/protocol.json')
meta = read(root/parent['reference_profile']/'metadata.json')
p = AlignedBandPolicy(meta['meta'],None,meta['config'],**parent['options'])
graph = adjacency(meta['meta'],[z['vav_id'] for z in p.zones])
n = len(p.zones)
inputs = {}

def data(family, origin):
    if family=='v45':
        folder = root/f'experiments/evidence/v45-orthogonal-spatial-20261211/origin-{origin}'
        expected = read(root/'experiments/evidence/v45-orthogonal-spatial-20261211/report.json')['rows'][str(origin)]['sha256']
    else:
        folder = root/f'results/v35-controlled-excitation-20261211/origin-{origin}'
        expected = read(folder/'summary.json')['branch_hashes']
    arrays = []
    for branch in ('baseline','excited'):
        f = folder/(branch+'.npz')
        h = sha(f)
        assert h == expected[branch+'.npz' if family=='v45' else branch]
        inputs[str(f)] = h
        with np.load(f) as z:
            arrays.append({k:z[k] for k in z.files})
    base,alt = arrays
    np.testing.assert_array_equal(base['observations'][0],alt['observations'][0])
    steps = 160 if family=='v45' else 36
    obs0 = base['observations'][0].astype(float)
    temp0 = obs0[p.t_indices]*p._zone_std+p._zone_mean
    powers=[]
    for raw in arrays:
        qq=[]
        for t in range(steps):
            action={'continuous_action':raw['actions'][t],'discrete_action':raw['discrete'][t]}
            g,supply,coil=p._physical(action,obs0,temp0)
            qq.append([coil/1000.,g*(supply-temp0)/1000.])
        powers.append(np.asarray(qq))
    q = powers[1]-powers[0]
    y = (alt['observations'][2:steps+2,p.t_indices].astype(float)-base['observations'][2:steps+2,p.t_indices].astype(float))*p._zone_std
    indices = list(p.valve_indices)+[z['damper_idx'] for z in p.zones]
    x = alt['actions'][:steps,indices].astype(float)-base['actions'][:steps,indices].astype(float)
    return x,q,y

train=[data('v45',origin) for origin in pr['train']]

def features(y,q,z,spatial):
    before=np.vstack((np.zeros((1,n)),y[:-1]))
    older=np.vstack((np.zeros((2,n)),y[:-2]))
    columns=[-before[:,z],before[:,z]-older[:,z]]
    if spatial:
        columns.append(before@graph[z]-before[:,z])
    columns.extend([q[:,0,z],q[:,1,z]])
    return np.column_stack(columns)

def fit(spatial):
    coefficients=[]
    for z in range(n):
        X=np.vstack([features(y,q,z,spatial) for _,q,y in train])
        target=np.concatenate([np.diff(np.r_[0.,y[:,z]]) for _,_,y in train])
        scale=np.sqrt((X*X).mean(0))
        scale=np.where(scale>1e-12,scale,1.)
        upper=np.array([.5,.95]+([.25] if spatial else [])+[3.,3.])
        Xn=X/scale
        design=np.vstack((Xn,np.sqrt(.001*len(X))*np.eye(len(scale))))
        label=np.r_[target,np.zeros(len(scale))]
        result=lsq_linear(design,label,bounds=(np.zeros(len(scale)),upper*scale),tol=1e-12,max_iter=300)
        assert result.success
        coefficients.append(result.x/scale)
    return np.stack(coefficients)


def transition(coef,q,prior,older,spatial):
    k,m=coef[:,:2].T
    current=(1-k)*prior+m*(prior-older)
    if spatial:
        current+=coef[:,2]*(graph@prior-prior)
    current+=coef[:,-2]*q[0]+coef[:,-1]*q[1]
    return current


def predict(coef,q,spatial,prior=None,older=None):
    prior=np.zeros(n) if prior is None else prior.copy()
    older=np.zeros(n) if older is None else older.copy()
    values=[]
    for power in q:
        current=transition(coef,power,prior,older,spatial)
        values.append(current)
        older,prior=prior,current
    return np.array(values)

models={False:fit(False),True:fit(True)}
legacy={False:legacy_fit([(x,y) for x,_,y in train],False),True:legacy_fit([(x,y) for x,_,y in train],True)}

def radius(coef,spatial):
    k,m=coef[:,:2].T
    A=np.diag(1-k+m)
    if spatial:
        A+=coef[:,2,None]*(graph-np.eye(n))
    M=np.block([[A,np.diag(-m)],[np.eye(n),np.zeros((n,n))]])
    return float(np.max(np.abs(np.linalg.eigvals(M))))

def metric(error,y):
    return dict(rmse=float(np.sqrt(np.mean(error**2))),response_rms=float(np.sqrt(np.mean(y**2))),p95=float(np.quantile(abs(error),.95)),samples=int(error.size))

with np.load(root/'experiments/evidence/v45-orthogonal-spatial-20261211/test_predictions.npz') as saved:
    for spatial,label in [(False,'own'),(True,'spatial')]:
        np.testing.assert_allclose(legacy[spatial],saved[label+'_coefficients'],rtol=1e-9,atol=1e-9)
results={}
residuals={}
for family, origins in [('v45',pr['test_v45']),('v35',pr['test_v35'])]:
    for origin in origins:
        x,q,y=data(family,origin)
        predictions={}
        for spatial,coef in models.items():
            predictions['graph' if spatial else 'own_physical']=predict(coef,q,spatial)
        for spatial,coef in legacy.items():
            predictions['legacy_dense' if spatial else 'legacy_own']=legacy_predict(x,coef,spatial)
        key=f'{family}-{origin}'
        result={'full':{},'first':{},'rolling_paired_difference_state_latency2':{}}
        for label,pred in predictions.items():
            result['full'][label]=metric(pred-y,y)
            result['first'][label]={str(h):metric(pred[:h]-y[:h],y[:h]) for h in (6,12,36)}
            residuals[(key,label,'full')]=(pred-y,y)
        # At t, recorded response through t-2 only is available. Bridge two
        # prescribed actions then forecast h outputs without future sensors.
        for spatial,coef in models.items():
            label='graph' if spatial else 'own_physical'
            result['rolling_paired_difference_state_latency2'][label]={}
            for h in (6,12,36):
                errs=[]
                targets=[]
                for t in range(2,len(y)-h+1):
                    prior=y[t-3] if t>=3 else np.zeros(n)
                    older=y[t-4] if t>=4 else np.zeros(n)
                    # At issue t, y[t-2] is last available delayed end reading.
                    # Initial state is t-2, two predicted intervals bridge to t.
                    prior=y[t-2]
                    older=y[t-3] if t>=3 else np.zeros(n)
                    pred=predict(coef,q[t-1:t+h],spatial,prior,older)[1:]
                    errs.append(pred-y[t:t+h])
                    targets.append(y[t:t+h])
                if errs:
                    e=np.concatenate(errs)
                    yy=np.concatenate(targets)
                    result['rolling_paired_difference_state_latency2'][label][str(h)]=metric(e,yy)
                    residuals[(key,label,str(h))]=(e,yy)
        np.savez_compressed(out/(key+'.npz'),target=y,causal_power_delta_kw=q,**predictions)
        results[key]=result

pooled={}
for family in ('v45','v35','all'):
    pooled[family]={}
    for h in ('6','12','36','full'):
        pooled[family][h]={}
        for label in ('graph','own_physical'):
            selected=[(e,y) for (key,l,hor),(e,y) in residuals.items() if l==label and hor==h and (family=='all' or key.startswith(family+'-'))]
            if selected:
                pooled[family][h][label]=metric(np.concatenate([e for e,_ in selected]),np.concatenate([y for _,y in selected]))
        if len(pooled[family][h])==2:
            pooled[family][h]['gain']=1-pooled[family][h]['graph']['rmse']/pooled[family][h]['own_physical']['rmse']
np.savez_compressed(out/'models.npz',graph=models[True],own_physical=models[False],adjacency=graph,legacy_own=legacy[False],legacy_dense=legacy[True])
radii={'graph':radius(models[True],True),'own_physical':radius(models[False],False)}
passed=radii['graph']<=1.001 and pooled['all']['12']['gain']>=.1 and all(pooled[f]['12']['gain']>=0 and pooled[f]['12']['graph']['response_rms']>=.05 for f in ('v45','v35'))
report=dict(rolling_scope='Paired counterfactual difference sensor state is unavailable in single-trajectory deployment. Rolling metrics only diagnose warmed incremental response; first zero-increment predictions retain issue relevance.',legacy_source_sha256=sha(legacy_source),python=sys.version,numpy=np.__version__,protocol_sha256=sha(out/'protocol.json'),script_sha256=sha(Path(__file__)),inputs=inputs,spectral_radius=radii,models_sha256=sha(out/'models.npz'),pooled=pooled,per_origin=results,passes=bool(passed),no_new_simulation=True)
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(spectral_radius=radii,pooled=pooled,passes=bool(passed)),indent=2))
