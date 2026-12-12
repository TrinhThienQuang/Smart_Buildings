"""Validate monthly receipts and compare each run against the exact submitted V108."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
D=Path(__file__).resolve().parent
root=D.parents[2]
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(ref):
    meta=read(ref)
    raw=ref.with_suffix('.npz')
    assert meta['steps']==8640 and meta['seed']==42 and sha(raw)==meta['raw_sha256']
    assert meta['inputs_sha256']==sha(ref.with_suffix('.inputs.json'))
    with np.load(raw) as z:
        o,a,d,r=[z[k] for k in ('observations','actions','discrete','reward')]
    assert np.isfinite(r).all() and np.isfinite(a).all() and np.max(abs(a))<=1 and np.isin(d,[0,1]).all()
    assert abs(-r[:,0].mean()-meta['score'])<1.e-12
    np.testing.assert_allclose(r[:,1:].mean(0)*[.6,.2,.2],meta['components'],rtol=1e-7)
    return meta,o,a,d,r

def compare(variant):
    work=D/variant
    rows=[]
    digest=sha(work/'controller.py')
    for base in read(D.parent/'v111-measured-panel-20261211/assessment.json')['rows']:
        w=base['pair'][1]
        dest=work/(w+'.json')
        if not dest.exists():continue
        ref=root/base['receipt']
        old,oo,oa,od,orr=load(ref)
        new,o,a,d,r=load(dest)
        assert new['controller_sha256']==digest
        assert old['controller_sha256']=='1d2f2c2f3913db31b504b3eb317b7b5318d2e07d0a7173a4a7a2493db55252cc'
        assert new['pair']==old['pair']==base['pair']
        meta=read(dest.with_suffix('.inputs.json'))['meta']
        names=meta['observation_field_names']
        idx=[i for i,k in enumerate(names) if k.startswith(('hod_','dow_')) or k in ('comfort_mode_soon','comfort_mode_now','num_occupants') or 'outside_air_temperature_sensor' in k]
        assert np.array_equal(oo[0],o[0]) and np.array_equal(oo[:,idx],o[:,idx])
        flag=o[:,names.index('comfort_mode_now')]>.5
        close=np.flatnonzero(flag[:-1]&~flag[1:])
        assert not d[close].any()
        t=330+20*a[:,meta['water_indices'][0]]
        delta=r[:,0]-orr[:,0]
        share=1-new['score']/old['score']
        contrib=(np.array(old['components'])-new['components']).tolist()
        details=dict(weather=w,building=base['pair'][0],before=old['score'],after=new['score'],gain=share,
            savings_comfort_energy_carbon=contrib,savings_at_closing=float(delta[close].sum()/8640),
            savings_elsewhere=float((delta.sum()-delta[close].sum())/8640),closing_count=len(close),
            mean_water_target_K=float(t.mean()),closing_comfort=float(.6*r[close,1].sum()),raw_sha256=sha(dest.with_suffix('.npz')),
            original_sha256=old['raw_sha256'],paired_inputs=True,old_receipt=str(ref.relative_to(root)),new_receipt=str(dest.relative_to(root)))
        other=D/'balanced'/(w+'.json')
        if variant!='balanced' and other.exists():
            p,bo,ba,bd,br=load(other)
            details['gain_vs_water_closing']=1-new['score']/p['score']
            details['recirc_changes']=int(np.count_nonzero(ba[:,meta['recirculation_indices']]!=a[:,meta['recirculation_indices']]))
            details['max_room_temperature_change_vs_balanced']=float(np.max(np.abs(o[:,[i for i,name in enumerate(names) if name.endswith('zone_air_temperature_sensor')]]-bo[:,[i for i,name in enumerate(names) if name.endswith('zone_air_temperature_sensor')]])))
        rows.append(details)
        print(w,round(old['score'],8),round(new['score'],8),round(100*share,4),'%','component savings x1e6',np.round(np.array(contrib)*1.e6,2),details.get('recirc_changes',''))
    if not rows:return
    before=float(np.mean([r['before'] for r in rows]))
    after=float(np.mean([r['after'] for r in rows]))
    gain=1-after/before
    report=dict(controller_sha256=digest,n=len(rows),before=before,after=after,gain=gain,
        n_better=sum(r['gain']>0 for r in rows),rows=rows,
        component_savings=np.mean([r['savings_comfort_energy_carbon'] for r in rows],axis=0).tolist())
    if len(rows)==10:
        assert abs(before-.00698461109931098)<1.e-12
        gains={k:1-sum(r['after'] for r in rows if r['building']==k)/sum(r['before'] for r in rows if r['building']==k) for k in {r['building'] for r in rows}}
        report.update(projection_relative=.00958*(1-gain),projection_absolute=.00958-(before-after),
            projection_by_building={k:.00958*(1-g) for k,g in gains.items()},
            actual_public=False,reference_public=.00958,source='Actual paired 8640-step local episodes, development buildings 7 and 8. Forecast sensitivities only.')
    print({k:v for k,v in report.items() if k!='rows'})
    (work/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':compare(sys.argv[1])
