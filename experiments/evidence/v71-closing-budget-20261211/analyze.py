import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path('/home/sora/Downloads/Smart_Buildings')
OUT=Path('/tmp/closure-budget-agent')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[]
for folder in sorted((ROOT/'results/vacancy-thermal-20261208').glob('full-*')):
    if not folder.is_dir():continue
    meta=folder/'metadata.json';tape=folder/'trajectory.npz'
    m=json.loads(meta.read_text());names=m['meta']['observation_field_names']
    with np.load(tape) as z:o,r=z['observations'],z['reward']
    if len(r)!=8640:continue
    mode=o[:,names.index('comfort_mode_now')]>.5
    # First noncomfort observation e. Last comfortable action is e-1.
    edges=np.flatnonzero(mode[:-1]&~mode[1:])+1
    w=np.array([m['weights'][k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')]);w/=w.sum()
    assert np.allclose(-r[:,0],r[:,1:]@w,rtol=1e-6,atol=1e-8)
    score=-r[:,0].mean();energy=r[:,2:]@w[1:]
    row=dict(controller='V22',building=m['building'],weather=m['weather'],score=score,components=(r[:,1:].mean(0)*w).tolist(),closing_events=len(edges),source=str(tape.relative_to(ROOT)),sha256=digest(tape),metadata_sha256=digest(meta),windows={})
    for minutes in (30,60,120):
        n=minutes//5
        endings=[int(e) for e in edges if e>=n and mode[e-n:e].all()]
        ix=np.concatenate([np.arange(e-n,e) for e in endings]) if endings else np.array([],int)
        learned=np.concatenate([np.arange(e-n,e) for e in endings if e>edges[0]]) if len(endings)>1 else np.array([],int)
        # One-call shift estimates reward alignment sensitivity at transition.
        row['windows'][str(minutes)]=dict(calls=len(ix),closing_events=len(endings),gross_energy_share=float(energy[ix].sum()/(-r[:,0].sum())),gross_energy_score=float(energy[ix].sum()/len(r)),first_closing_excluded_energy_share=float(energy[learned].sum()/(-r[:,0].sum())),one_call_earlier_energy_share=float(energy[ix-1].sum()/(-r[:,0].sum())),one_call_later_energy_share=float(energy[ix+1].sum()/(-r[:,0].sum())),weighted_comfort_share=float((r[ix,1]*w[0]).sum()/(-r[:,0].sum())))
    rows.append(row)
# V60 full physical tapes use the exact same baseline metadata by pair.
for receipt in sorted((ROOT/'experiments/evidence/v63-layout-panel-20261211').glob('full-*.json')):
    q=json.loads(receipt.read_text())
    if 'pair' not in q:continue
    b,wth=q['pair'];base=next(r for r in rows if r['building']==b and r['weather']==wth)
    meta=ROOT/'results/vacancy-thermal-20261208'/f'full-{b}-{wth}'/'metadata.json'
    m=json.loads(meta.read_text());names=m['meta']['observation_field_names'];p=ROOT/q['source']
    assert digest(p)==q['source_hash']
    with np.load(p) as z:o,r=z['observations'],z['reward']
    w=np.array([.6,.2,.2]);mode=o[:,names.index('comfort_mode_now')]>.5;edges=np.flatnonzero(mode[:-1]&~mode[1:])+1
    energy=r[:,2:]@w[1:]
    row=dict(controller='V60',building=b,weather=wth,score=float(-r[:,0].mean()),components=(r[:,1:].mean(0)*w).tolist(),closing_events=len(edges),source=str(p.relative_to(ROOT)),sha256=digest(p),metadata_sha256=digest(meta),windows={})
    for minutes in (30,60,120):
        n=minutes//5;endings=[int(e) for e in edges if e>=n and mode[e-n:e].all()];ix=np.concatenate([np.arange(e-n,e) for e in endings]);learned=np.concatenate([np.arange(e-n,e) for e in endings if e>edges[0]])
        row['windows'][str(minutes)]=dict(calls=len(ix),closing_events=len(endings),gross_energy_share=float(energy[ix].sum()/(-r[:,0].sum())),gross_energy_score=float(energy[ix].sum()/len(r)),first_closing_excluded_energy_share=float(energy[learned].sum()/(-r[:,0].sum())),one_call_earlier_energy_share=float(energy[ix-1].sum()/(-r[:,0].sum())),one_call_later_energy_share=float(energy[ix+1].sum()/(-r[:,0].sum())),weighted_comfort_share=float((r[ix,1]*w[0]).sum()/(-r[:,0].sum())))
    rows.append(row)
panels=[]
for c in ('V22','V60'):
    rr=[r for r in rows if r['controller']==c];sc=sum(r['score'] for r in rr)
    panels.append(dict(controller=c,cases=len(rr),mean_score=sc/len(rr),windows={str(minutes):dict(gross_energy_share=sum(r['windows'][str(minutes)]['gross_energy_score'] for r in rr)/sc,first_closing_excluded_energy_share=sum(r['windows'][str(minutes)]['first_closing_excluded_energy_share']*r['score'] for r in rr)/sc) for minutes in (30,60,120)}))
out=dict(scope='Diagnostic allocation of existing observed energy and carbon losses in terminal occupied windows. Gross energy share includes all plant energy and assumes zero replacement, zero comfort cost and zero rebound. No attainable improvement claim.',alignment='For action t, observations[t] is available and reward[t] is the environment reward after step. Closing e is first observations[e] with comfort_mode_now false. Window covers actions e-n..e-1 inclusive. +/-1-call sensitivity included.',rows=rows,panels=panels)
(OUT/'report.json').write_text(json.dumps(out,indent=2))
print(json.dumps(panels,indent=2))
for r in rows:print(r['controller'],r['building'],r['weather'],*[round(r['windows'][str(n)]['gross_energy_share']*100,3) for n in (30,60,120)])
