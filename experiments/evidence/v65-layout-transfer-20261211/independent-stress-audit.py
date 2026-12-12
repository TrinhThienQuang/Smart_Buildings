"""Read-only independent V65 receipts/inputs audit; writes only /tmp report."""
import datetime,hashlib,json,sys
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=R/'experiments/evidence/v65-layout-transfer-20261211'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checkhash(p,s):
    actual=sha(p);assert actual==s,(str(p),actual,s)
def rewardcheck(r,w):
    assert r.dtype==np.float64 and np.isfinite(r).all()
    f=r.astype(np.float32);np.testing.assert_array_equal(f.astype(float),r)
    ulp=np.abs(np.spacing(f).astype(float));linear=r[:,1:]@w
    bound=.5*(ulp[:,0]+ulp[:,1:]@abs(w))+8*np.finfo(float).eps*(abs(linear)+abs(r[:,0]))
    err=abs(linear+r[:,0]);assert (err<=bound).all()
    return dict(max_absolute_reconstruction_error=float(err.max()),max_allowed_bound=float(bound.max()))
def loadraw(p,n,m):
    with np.load(p,allow_pickle=False) as z:
        assert set(z.files)=={'observations','actions','discrete','reward'}
        o,a,d,r=[z[k] for k in ('observations','actions','discrete','reward')]
    assert o.shape==(n+1,len(m['meta']['observation_field_names']))
    assert a.shape==(n,m['meta']['n_continuous_action']) and d.shape==(n,m['meta']['n_discrete_action']) and r.shape==(n,4)
    assert o.dtype==a.dtype==np.float32 and d.dtype==np.int32
    assert np.isfinite(o).all() and np.isfinite(a).all() and (abs(a)<=1).all() and np.isin(d,[0,1]).all()
    return o,a,d,r
canonical_options=read(R/'results/vacancy-thermal-20261208/full-building_train_1-fairbanks_1/metadata.json')['options']
config=read(R/'configs/frozen_adaptive_champion.json')
manifest_files=[];bindings={};seen=set()
def manifest(p):
    if p in seen:return
    seen.add(p);obj=read(p);manifest_files.append(str(p.relative_to(R)))
    for name,digest in obj.items():
        assert isinstance(digest,str) and len(digest)==64
        pp=R/name;checkhash(pp,digest);bindings[str(pp.relative_to(R))]=digest
        if pp.name=='manifest.json':
            sub=read(pp)
            if sub and all(isinstance(v,str) and len(v)==64 and set(v)<=set('0123456789abcdef') for v in sub.values()):manifest(pp)
manifest(D/'manifest.json')
train=read(R/'experiments/evidence/v63-layout-panel-20261211/full-panel.json');assert train['passes']
thermal=read(R/'experiments/evidence/v26-aligned-stress-20261210/protocol.json')['cases']
sparse=read(R/'experiments/synthetic/v31-sparse-arrival-20261210/manifest.json')['cases']
rows=[];pending=[];errors=[]
for index,case in enumerate(thermal+sparse):
    label='stress-'+case['name']+'-candidate';receipt=D/(label+'.json')
    if not receipt.exists():pending.append(label);continue
    try:
        q=read(receipt);b,w=q['pair'];n=2880 if index<4 else 4608
        canonical=R/'results/vacancy-thermal-20261208'/f'full-{b}-{w}';meta=read(canonical/'metadata.json');sm=read(canonical/'summary.json')
        checkhash(canonical/'metadata.json',sm['metadata_sha256']);checkhash(canonical/'trajectory.npz',sm['trajectory_sha256'])
        assert meta['seed']==42 and meta['options']==canonical_options and meta['config']==config
        for s,h in meta['sources'].items():checkhash(R/s,h)
        scenario=R/case['config'];checkhash(scenario,case['config_sha256']);assert q['config_sha256']==case['config_sha256']
        proto=R/case['prototype']
        for name in ('floor_plan.npy','zone_map.npy','config.yaml'):assert sha(scenario.parent/name)==sha(proto/name)
        if index<4:
            for name,h in read(R/'experiments/synthetic/v23-20261209/asset_bindings.json').items():checkhash(Path(name),h)
            baseline=R/'results/v23-stress-20261209'/('v22-'+case['name']);bm=read(baseline/'metadata.json');bs=read(baseline/'summary.json')
            for k in ('seed','weights','config','meta','packages','python'):assert bm[k]==meta[k],k
            assert bm['options']==canonical_options and bm['steps']==n and bm['seed']==42 and not bm['baseline']
            checkhash(baseline/'metadata.json',bs['metadata_sha256']);basepath=baseline/'trajectory.npz';basehash=bs['trajectory_sha256'];checkhash(basepath,basehash)
            assert bm['sources'][case['config']]==case['config_sha256']
            for name,h in bm['sources'].items():checkhash(R/name,h)
            bo,ba,bd,br=loadraw(basepath,n,meta)
        else:
            checkhash(proto/'config.gin',case['prototype_config_sha256'])
            for name,h in case['assets'].items():checkhash(R/name,h)
            base_receipt=D/('stress-'+case['name']+'-v22.json');bs=read(base_receipt);basepath=base_receipt.with_suffix('.npz');basehash=bs['sha256'];checkhash(basepath,basehash)
            assert bs['control']=='v22' and bs['config_sha256']==case['config_sha256'] and bs['pair']==q['pair'] and bs['steps']==n and bs['replayed_commands']==n
            bo,ba,bd,br=loadraw(basepath,n,meta)
        raw=receipt.with_suffix('.npz');checkhash(raw,q['sha256']);assert q['baseline_sha256']==basehash
        o,a,d,r=loadraw(raw,n,meta)
        weights=np.array([meta['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);weights/=weights.sum()
        rr=rewardcheck(r,weights);brr=rewardcheck(br,weights)
        score=float(-r[:,0].mean());base=float(-br[:,0].mean());comp=r[:,1:].mean(0)*weights;bc=br[:,1:].mean(0)*weights
        assert score==q['score'] and base==q['baseline'] and 1-score/base==q['gain']
        np.testing.assert_array_equal(comp,q['components']);np.testing.assert_array_equal(comp-bc,q['component_deltas'])
        if index>=4:
            assert bs['score']==base;np.testing.assert_array_equal(bs['components'],bc)
        else:
            assert bs['score']==base
            np.testing.assert_allclose(bc,[bs[k] for k in ('comfort_loss','energy_loss','carbon_loss')],rtol=1e-12,atol=1e-15)
        names=meta['meta']['observation_field_names'];ex=[i for i,k in enumerate(names) if k.startswith(('hod_','dow_')) or k in ('comfort_mode_now','comfort_mode_soon','num_occupants') or 'outside_air_temperature' in k]
        np.testing.assert_array_equal(o[:,ex],bo[:,ex]);np.testing.assert_array_equal(o[0],bo[0]);assert q['replayed_commands']==n and q['steps']==n and q['control']=='candidate'
        rows.append(dict(case=case['name'],steps=n,observation_shape=list(o.shape),action_shape=list(a.shape),discrete_shape=list(d.shape),dtypes={k:str(v.dtype) for k,v in [('observations',o),('actions',a),('discrete',d),('reward',r)]},score=score,baseline_score=base,gain=1-score/base,components=comp.tolist(),component_deltas=(comp-bc).tolist(),reward_reconstruction=rr,baseline_reward_reconstruction=brr,exogenous_fields=len(ex),all_exogenous_equal=True,all_initial_observations_equal=True,canonical_v22_options_equal=True,raw_sha256=q['sha256'],baseline_sha256=basehash))
    except Exception as e:errors.append(dict(case=case['name'],error=repr(e)))
report=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Independent read-only audit of current completed stress receipts, actual raw arrays, reward algebra, pair inputs and frozen source bindings. Policy full replay inspected in runner, not independently repeated. No hidden or Public inference.',passed=not errors,complete=len(rows)==8 and not errors,verified_cases=len(rows),pending=pending,errors=errors,source_manifest_files=manifest_files,verified_source_bindings=len(bindings),canonical_v22_options=canonical_options,runner_sha256=sha(R/'scripts/check_layout_transfer.py'),rows=rows,code_audit={'pairing':'Thermal baseline is old canonical V22 on identical config/assets, seed42, exact participant metadata. Sparse controls run separately using canonical V22 meta options and candidate runs the identical synthetic config. Initial obs and every weather/clock/mode/aggregate occupancy observation compared exactly. Independent audit verifies these same arrays and canonical options.','reward':'Captured response from same official compute_reward invocation used by step; no second reward query. Each step reward asserted identical to captured agent scalar. Independent audit confirms float32 protobuf serialization, ULP reconstruction bound, score, weighted components and relative gains.','parity':'Runner creates new same controller from current facing metadata, replay invokes get_action on each stored own observation, compares all continuous and discrete arrays with np.array_equal for every command; assertion precedes receipt publication. Audit inspects this implementation and receipt counts, does not independently re-execute full policy replay.','source_bindings':'Runner sources validates top manifest at start/end. This audit additionally recurses nested manifest files and canonical V22 physical source metadata. Frozen protocols may contain historical unused source references, which are evidence context rather than imports.','scope_limit':'Aggregate count equality establishes participant-facing occupant tape equality. Per-room private occupancy identity additionally follows same fixed simulation config/RNG seeds and code, but the raw public trajectories do not directly capture per-room counts.','gates':'Stress worst relative regression <=5% each. Development launch guarded by full stress report passes. Reused ten-case development >=10% reduction, >=8wins, <=3%regression and every LOO difference<=0. No candidate parameters tuned on stress.'})
Path('/tmp/v65-independent-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ('passed','complete','verified_cases','pending','errors','verified_source_bindings')},indent=2))
print([(x['case'],x['gain']) for x in rows])
if errors:sys.exit(1)
if report['complete']:
    panel=read(D/'stress-panel.json')
    expected=[read(D/('stress-'+case['name']+'-candidate.json')) for case in thermal+sparse]
    assert panel['rows']==expected
    baseline=np.array([r['baseline_score'] for r in rows]);candidate=np.array([r['score'] for r in rows])
    gain=float(1-candidate.sum()/baseline.sum());wins=int((candidate<baseline).sum());worst=float((candidate/baseline-1).max());loo=float(max(np.delete(candidate-baseline,i).mean() for i in range(8)))
    assert gain==panel['gain'] and wins==panel['wins'] and worst==panel['worst_relative_regression'] and loo==panel['worst_loo'] and bool(worst<=.05)==panel['passes']
    report['panel_aggregation']=dict(score_gain=gain,wins=wins,worst_relative_regression=worst,worst_leave_one_out_delta=loo,passes=bool(worst<=.05),panel_sha256=sha(D/'stress-panel.json'),all_rows_exact=True)
    Path('/tmp/v65-independent-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Independent complete stress aggregation',report['panel_aggregation'])
