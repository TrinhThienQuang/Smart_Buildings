from pathlib import Path
import json, numpy as np, sys
D=Path(__file__).parent.resolve()
sys.path.insert(0,str(D/'balanced'))
from controller import make_policy
for row in json.loads((D.parent/'v114-water-closing-20261212/budget.json').read_text())['rows']:
    src=Path(row['source'])
    if len(sys.argv)>1:
        src=D/sys.argv[1]/(row['pair'][1]+'.npz')
        if not src.is_file():continue
    meta=json.loads(src.with_suffix('.inputs.json').read_text())['meta']
    pol=make_policy(meta,None)
    with np.load(src) as z:
        obs=z['observations'].astype(float);a=z['actions'][:-1].astype(float); d=z['discrete'][:-1];r=z['reward']
    temp=obs[:,pol.t_indices]*pol._zone_std+pol._zone_mean
    net=steps=bad=0
    for j,(ctrl,grp) in enumerate(zip(pol.ahu_controllers,pol.groups)):
        press=np.maximum(200,1000*(1+a[:,ctrl['pressure_idx']]))
        flow=2*np.maximum(.1,(1+a[:,[c['damper_idx'] for c in ctrl['zones']]])/2)*np.sqrt(press[:,None]/2000)
        tot=flow.sum(1)
        ret,now,end=[(temp[q:q+len(a),grp]*flow).sum(1)/tot for q in (0,1,2)]
        tot=np.minimum(20.,tot)*d[:,j]
        oat=obs[:-2,ctrl['oat_idx']]; nxt=obs[1:-1,ctrl['oat_idx']]
        rec=np.minimum(.7,(a[:,ctrl['recirc_idx']]+1)/2)
        sat=295+10*a[:,ctrl['temp_idx']]
        go=(tot>0)&(sat<=oat-.05)&(ret>oat+press*3.5/1207.2/.9+.3)&(rec>0)
        diff=tot*(1207.2/3.5*(np.maximum(0,nxt+rec*(end-nxt)-sat)-np.maximum(0,nxt-sat))-press*rec/.9)
        net+=diff[go].sum()
        steps+=int(go.sum())
        bad+=int((go&(now<sat)).sum())
    print(row['pair'][1],steps,bad,round(net/8640*5.55*4/len(pol.groups)/10,2),round(net/8640*5.55e-7*4/len(pol.groups)/row['score']*100,3))
