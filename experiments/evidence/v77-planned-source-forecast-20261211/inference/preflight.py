import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import hashlib,json
import numpy as np
from response_model import solve_increment
D=Path(__file__).resolve().parent
with np.load('/tmp/neighbor-source-v76/models.npz') as z:
    own,neighbor,graph=z['full-own'],z['full-neighbor'],z['adjacency']
rng=np.random.default_rng(177)
n=len(own)
prior=rng.normal(0,.2,n)
older=rng.normal(0,.2,n)
oldq=rng.normal(0,1,(2,n))
base=(rng.uniform(0,1500,n),rng.uniform(280,300,n),rng.uniform(0,10000,n))
alt=(rng.uniform(0,1500,n),rng.uniform(280,300,n),rng.uniform(0,10000,n))
end=rng.uniform(290,300,n)
checks={}
for label,coef,use_graph in [('own',own,False),('neighbor',neighbor,True)]:
    current,power,info=solve_increment(coef,graph,prior,older,oldq,base,alt,end,use_graph)
    checks[label+'_rhs']=info
    zero,zero_power,_=solve_increment(coef,graph,np.zeros(n),np.zeros(n),np.zeros((2,n)),base,base,end,use_graph)
    np.testing.assert_array_equal(zero,np.zeros(n))
    np.testing.assert_array_equal(zero_power,np.zeros((2,n)))
    order=rng.permutation(n)
    permuted,ppower,_=solve_increment(coef[order],graph[np.ix_(order,order)],prior[order],older[order],oldq[:,order],tuple(v[order] for v in base),tuple(v[order] for v in alt),end[order],use_graph)
    np.testing.assert_allclose(permuted,current[order],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(ppower,power[:,order],rtol=1e-12,atol=1e-12)
zero_neighbor=np.column_stack((own,np.zeros((n,4))))
left,lpower,_=solve_increment(own,graph,prior,older,oldq,base,alt,end,False)
right,rpower,_=solve_increment(zero_neighbor,graph,prior,older,oldq,base,alt,end,True)
np.testing.assert_array_equal(left,right)
np.testing.assert_array_equal(lpower,rpower)
checks.update(zero_difference_exact=True,permutation_covariance=True,zero_neighbor_matches_own_exact=True,no_held_branch_labels_loaded=True)
checks['source_sha256']=hashlib.sha256((D/'response_model.py').read_bytes()).hexdigest()
(D/'preflight.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
