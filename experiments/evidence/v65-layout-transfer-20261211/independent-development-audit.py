"""Bounded snapshot of completed V65 development receipts. No worker changes."""
import datetime,json,runpy
from pathlib import Path
import numpy as np
ns=runpy.run_path('/tmp/v65-independent-audit.py')
R,D,read,sha,checkhash,loadraw,rewardcheck=[ns[k] for k in ('R','D','read','sha','checkhash','loadraw','rewardcheck')]
assert ns['report']['complete'] and ns['report']['passed'] and ns['report']['panel_aggregation']['passes']
pairs=read(R/'experiments/evidence/v27-aligned-development-20261210/protocol.json')['pairs'];rows=[];missing=[];errors=[]
for b,w in pairs:
    receipt=D/('dev-'+w+'-candidate.json')
    if not receipt.exists():missing.append([b,w]);continue
    try:
        q=read(receipt);n=8640;assert q['pair']==[b,w] and q['steps']==n and q['control']=='candidate' and q['replayed_commands']==n
        base=R/'results/vacancy-thermal-20261208'/f'full-{b}-{w}';meta=read(base/'metadata.json');sm=read(base/'summary.json')
        checkhash(base/'metadata.json',sm['metadata_sha256']);checkhash(base/'trajectory.npz',sm['trajectory_sha256'])
        assert meta['seed']==sm['seed']==42 and meta['steps']==sm['steps']==n and meta['options']==sm['options']==ns['canonical_options'] and meta['config']==ns['config']
        for name,h in meta['sources'].items():checkhash(R/name,h)
        scenario=R/'smart_buildings/training_scenarios'/b/w/'config.gin';assert sha(scenario)==q['config_sha256'] and meta['sources'][str(scenario.relative_to(R))]==q['config_sha256']
        raw=receipt.with_suffix('.npz');checkhash(raw,q['sha256']);assert q['baseline_sha256']==sm['trajectory_sha256']
        o,a,d,r=loadraw(raw,n,meta);bo,ba,bd,br=loadraw(base/'trajectory.npz',n,meta)
        names=meta['meta']['observation_field_names'];ex=[i for i,k in enumerate(names) if k.startswith(('hod_','dow_')) or k in ('comfort_mode_now','comfort_mode_soon','num_occupants') or 'outside_air_temperature' in k]
        np.testing.assert_array_equal(o[:,ex],bo[:,ex]);np.testing.assert_array_equal(o[0],bo[0])
        weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum();rr=rewardcheck(r,weights);brr=rewardcheck(br,weights)
        score=float(-r[:,0].mean());base_score=float(-br[:,0].mean());comp=r[:,1:].mean(0)*weights;bc=br[:,1:].mean(0)*weights
        assert score==q['score'] and base_score==q['baseline']==sm['score'] and 1-score/base_score==q['gain']
        np.testing.assert_array_equal(comp,q['components']);np.testing.assert_array_equal(comp-bc,q['component_deltas']);np.testing.assert_allclose(bc,[sm[k] for k in ('comfort_loss','energy_loss','carbon_loss')],rtol=1e-12,atol=1e-15)
        rows.append(dict(pair=[b,w],steps=n,score=score,baseline=base_score,gain=q['gain'],components=comp.tolist(),component_deltas=(comp-bc).tolist(),all_exogenous_equal=True,exogenous_fields=len(ex),all_initial_observations_equal=True,shapes={k:list(v.shape) for k,v in [('observations',o),('actions',a),('discrete',d),('reward',r)]},dtypes={k:str(v.dtype) for k,v in [('observations',o),('actions',a),('discrete',d),('reward',r)]},reward_reconstruction=rr,baseline_reward_reconstruction=brr,raw_sha256=q['sha256'],receipt_sha256=sha(receipt),baseline_metadata_sha256=sm['metadata_sha256'],baseline_trajectory_sha256=sm['trajectory_sha256']))
    except Exception as e:errors.append(dict(pair=[b,w],error=repr(e)))
out=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Independent bounded read-only snapshot of completed V65 development episodes. No policy replay repeated. Frozen candidate and physical sources and stress full panel independently verified first. Reused development, no hidden/Public claim.',passed=not errors,complete=len(rows)==10 and not errors,verified_cases=len(rows),pending=missing,errors=errors,rows=rows,script_sha256=sha(Path(__file__)))
if out['complete']:
    b=np.array([x['baseline'] for x in rows]);c=np.array([x['score'] for x in rows]);gain=float(1-c.sum()/b.sum());wins=int((c<b).sum());worst=float((c/b-1).max());loo=float(max(np.delete(c-b,i).mean() for i in range(10)))
    out['aggregate']=dict(gain=gain,wins=wins,worst_relative_regression=worst,worst_loo_delta=loo,passes=bool(gain>=.10 and wins>=8 and worst<=.03 and loo<=0))
    if (D/'dev-panel.json').exists():
        panel=read(D/'dev-panel.json');assert panel['gain']==gain and panel['wins']==wins and panel['worst_relative_regression']==worst and panel['worst_loo']==loo and panel['passes']==out['aggregate']['passes'];out['aggregate']['matches_runner_panel']=True;out['aggregate']['panel_sha256']=sha(D/'dev-panel.json')
Path('/tmp/v65-development-independent-audit.json').write_text(json.dumps(out,indent=2)+'\n')
print('Development snapshot',json.dumps({k:out[k] for k in ('passed','complete','verified_cases','pending','errors')},indent=2))
if errors:raise SystemExit(1)
