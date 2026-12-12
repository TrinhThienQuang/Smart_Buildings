import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import json,hashlib,ast
import numpy as np
from scipy.optimize import lsq_linear
source=Path('/tmp/variable-physical-graph-v73/run.py')
# This prefix loads only the five historical fit branch labels.
exec(source.read_text().split('models={')[0])
D=Path('/tmp/neighbor-source-v76')
pr=read(D/'protocol.json')


def design(item,z,neighbor):
    y,q=item['y'],item['q']
    previous=np.vstack((np.zeros((1,n)),y[:-1]))
    older=np.vstack((np.zeros((2,n)),y[:-2]))
    oldq=np.concatenate((np.zeros_like(q[:1]),q[:-1]))
    columns=[-previous[:,z],previous[:,z]-older[:,z],q[:,0,z],q[:,1,z],oldq[:,0,z],oldq[:,1,z]]
    if neighbor:
        columns.extend([q[:,0,:]@G[z],q[:,1,:]@G[z],oldq[:,0,:]@G[z],oldq[:,1,:]@G[z]])
    return np.column_stack(columns),np.diff(np.r_[0.,y[:,z]])


def fit(items,neighbor):
    coefs=[]
    diagnostics=[]
    for z in range(n):
        pairs=[design(item,z,neighbor) for item in items]
        X=np.vstack([x for x,y in pairs])
        target=np.concatenate([y for x,y in pairs])
        w=np.concatenate([np.full(len(y),1/len(y)) for x,y in pairs])
        scale=np.sqrt(np.average(X**2,weights=w,axis=0))
        scale=np.where(scale>1e-12,scale,1.)
        low=np.array([0,0,0,0,-3,-3]+([0,0,-3,-3] if neighbor else []))*scale
        high=np.array([.5,.95,3,3,0,0]+([3,3,0,0] if neighbor else []))*scale
        weighted=X/scale*np.sqrt(w[:,None])
        sv=np.linalg.svd(weighted,compute_uv=False)
        matrix=np.vstack((weighted,np.sqrt(.001*w.sum())*np.eye(len(scale))))
        label=np.r_[target*np.sqrt(w),np.zeros(len(scale))]
        solution=lsq_linear(matrix,label,bounds=(low,high),tol=1e-12,max_iter=300)
        assert solution.success
        coef=solution.x/scale
        coefs.append(coef)
        residual_prior=[]
        residual_after=[]
        for x,y in pairs:
            residual=y-x@coef
            residual_prior.extend(residual[:-1])
            residual_after.extend(residual[1:])
        passive_roots=np.roots([1.,-(1-coef[0]+coef[1]),coef[1]])
        cross_correlation=[]
        if neighbor:
            for col in range(6,10):
                correlations=np.corrcoef(X[:,:6].T,X[:,col])[-1,:6]
                cross_correlation.append(float(np.nanmax(abs(correlations))))
        diagnostics.append(dict(room=int(z+1),weighted_rank=int((sv>sv[0]*1e-6).sum()),columns=X.shape[1],singular_ratio=float(sv[-1]/sv[0]),passive_radius=float(max(abs(passive_roots))),residual_lag1=float(np.corrcoef(residual_prior,residual_after)[0,1]),neighbor_max_abs_corr_with_own=cross_correlation))
    return np.stack(coefs),diagnostics


def predict(item,coef,neighbor):
    prior=np.zeros(n)
    older=np.zeros(n)
    oldq=np.zeros((2,n))
    result=[]
    for q in item['q']:
        k,m,bc,ba,lc,la=coef[:,:6].T
        current=(1-k)*prior+m*(prior-older)+bc*q[0]+ba*q[1]+lc*oldq[0]+la*oldq[1]
        if neighbor:
            nc,na,nlc,nla=coef[:,6:].T
            current+=nc*(G@q[0])+na*(G@q[1])+nlc*(G@oldq[0])+nla*(G@oldq[1])
        result.append(current)
        older,prior=prior,current
        oldq=q
    return np.asarray(result)


def metric(error,y):
    return dict(rmse_k=float(np.sqrt(np.mean(error**2))),p95_k=float(np.quantile(abs(error),.95)),worst_room_p95_k=float(np.quantile(abs(error),.95,axis=0).max()),response_rms_k=float(np.sqrt(np.mean(y**2))),samples=int(error.size))

full_own,full_own_diagnostics=fit(train,False)
v74=Path('/tmp/physical-lag-inference-v74/models.npz')
with np.load(v74) as z:
    np.testing.assert_array_equal(full_own,z['own'])
full_neighbor,full_neighbor_diagnostics=fit(train,True)
models={'full-own':full_own,'full-neighbor':full_neighbor}
results=[]
residuals={}
for fold in range(len(train)):
    fitting=[item for i,item in enumerate(train) if i!=fold]
    item=train[fold]
    key=f"{item['family']}-{item['origin']}"
    row=dict(fold=key,fit_origins=[f"{v['family']}-{v['origin']}" for v in fitting],metrics={})
    for neighbor,label in [(False,'own'),(True,'neighbor')]:
        coef,diag=fit(fitting,neighbor)
        models[key+'-'+label]=coef
        pred=predict(item,coef,neighbor)
        y=item['y']
        summary=dict(design_diagnostics=diag,coefficient_quantiles=np.quantile(coef,[0,.5,1],axis=0).tolist(),errors={})
        for tag,h in [('6',6),('12',12),('full',len(y))]:
            error=pred[:h]-y[:h]
            yy=y[:h]
            summary['errors'][tag]=metric(error,yy)
            residuals[(item['family'],item['origin'],label,tag)]=(error,yy)
        row['metrics'][label]=summary
    row['first12_gain']=1-row['metrics']['neighbor']['errors']['12']['rmse_k']/row['metrics']['own']['errors']['12']['rmse_k']
    results.append(row)
pooled={}
for family in ('v45','v35','all'):
    pooled[family]={}
    for h in ('6','12','full'):
        pooled[family][h]={}
        for label in ('own','neighbor'):
            selected=[(e,y) for (f,o,l,hh),(e,y) in residuals.items() if l==label and hh==h and (family=='all' or f==family)]
            pooled[family][h][label]=metric(np.concatenate([e for e,y in selected]),np.concatenate([y for e,y in selected]))
        pooled[family][h]['gain']=1-pooled[family][h]['neighbor']['rmse_k']/pooled[family][h]['own']['rmse_k']
for file,digest in inputs.items():
    assert sha(Path(file))==digest
np.savez_compressed(D/'models.npz',**models,adjacency=G)
report=dict(protocol_sha256=sha(D/'protocol.json'),script_sha256=sha(Path(__file__)),v73_loader_sha256=sha(source),v74_train_only_coefficients_sha256=sha(v74),full_own_coefficients_exact_v74=True,models_sha256=sha(D/'models.npz'),inputs=inputs,adjacency_self_edge_rooms=(np.flatnonzero(np.diag(G)>0)+1).tolist(),full_fit_own_diagnostics=full_own_diagnostics,full_fit_neighbor_diagnostics=full_neighbor_diagnostics,full_fit_coefficients_quantiles={'own':np.quantile(full_own,[0,.5,1],axis=0).tolist(),'neighbor':np.quantile(full_neighbor,[0,.5,1],axis=0).tolist()},per_origin=results,pooled=pooled,no_original_held_branch_labels_loaded=True,conditional_known_forcing_only=True)
(D/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'pooled':pooled,'folds':[{k:v for k,v in r.items() if k!='metrics'} for r in results]},indent=2))
