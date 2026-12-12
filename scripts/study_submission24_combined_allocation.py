"""Evaluate the physical heating-allocation and late-cooling mechanisms jointly."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import types
import numpy as np
from study_submission24_economics import ROOT,BASE,sha,write

OUT=ROOT/'experiments/evidence/v108-combined-allocation-20261211'
PARENT=ROOT/'experiments/evidence/v106-heating-allocation-union-20261211/controller-zone.py'
WRAPPER=Path(__file__).resolve()
CASES=[
    ('building_train_1','fairbanks_1',8640),
    ('building_train_8','fairbanks_8',8640),
    ('building_train_7','atlanta_8',8640),
    ('building_train_2','singapore_1',2016),
]


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError(OUT/'protocol.json')
    source=PARENT.read_text()
    ratio='float(np.clip(self.remaining_hours/duration,0.,1.))'
    assert source.count(ratio)==2
    source=source.replace(ratio,f'({ratio}**0.5)')
    compile(source,'combined-allocation','exec')
    controller=OUT/'controller-combined.py';controller.write_text(source)
    write(OUT/'protocol.json',dict(
        hypothesis='Combine the observed useful physical per-room heating allocation with backloaded cooling preparation. They operate in largely different thermal regimes, but their joint result must be directly measured.',
        components='V106 preserves the legacy allocation and admits the zonal-flow option only on lower physical one-step proxy cost. V101power0.5 changes only cooling ramp curvature; original durations, stored-cooling depth, target bands and model remain unchanged.',
        prior_evidence='Heating union cold14day loss0.0487706008 vs24 0.0491105033, gain0.6921%; hot2016commands exact. Late curve hot7day gain0.3342%. These gains are not added into a combined score.',
        cases=[dict(pair=[b,w],steps=n) for b,w,n in CASES],seed=42,
        search_scope='Only building1cold/hot data selected these two simple mechanisms. The building7/8 layouts were used in older research but have not selected any new numeric coefficient for this combined controller.',
        decision='Assess complete actual weighted loss on every listed horizon against same-duration notebook24 and V22 references. Preserve all regressions. Larger validation and projection work is justified only by a useful aggregate improvement with no material comfort/total-loss regression.',
        handoff='No notebook from this stage alone. A final source must have broad directly measured fullmonth evidence and a reasonable Kaggle projection with margin below0.0095; legacy/proxy rows must stay explicitly labeled.',
        controller_sha256=sha(controller),wrapper_sha256=sha(WRAPPER),runner_sha256=sha(ROOT/'scripts/run_submission24_month.py'),
        parent_sha256=sha(PARENT),base_sha256=sha(BASE),submission_modified=False,public_score=False))
    print(OUT/'protocol.json',flush=True)


def check():
    plan=json.loads((OUT/'protocol.json').read_text())
    assert sha(OUT/'controller-combined.py')==plan['controller_sha256']
    assert sha(WRAPPER)==plan['wrapper_sha256']
    assert sha(ROOT/'scripts/run_submission24_month.py')==plan['runner_sha256']
    return plan


def hot_replay():
    check()
    profile=ROOT/'experiments/evidence/v101-cooling-curve-20261211/late-0'
    receipt=json.loads(profile.with_suffix('.json').read_text())
    assert sha(profile.with_suffix('.npz'))==receipt['raw_sha256']
    meta=json.loads((ROOT/'results/vacancy-thermal-20261208/full-building_train_1-phoenix_5/metadata.json').read_text())['meta']
    mod=types.ModuleType('combined_hot_replay');sys.modules[mod.__name__]=mod
    exec(compile((OUT/'controller-combined.py').read_text(),'combined-hot','exec'),mod.__dict__)
    policy=mod.make_policy(meta,None)
    with np.load(profile.with_suffix('.npz'),allow_pickle=False) as raw:
        first=None
        for tick,obs in enumerate(raw['observations'][:-1]):
            command=policy.get_action(obs)
            if not(np.array_equal(command['continuous_action'],raw['actions'][tick]) and np.array_equal(command['discrete_action'],raw['discrete'][tick])):
                first=tick;break
        count=len(raw['actions']) if first is None else first
    result=dict(exact=first is None,exact_commands=count,first_mismatch=first,
                reused_source=str(profile.with_suffix('.npz')),raw_sha256=receipt['raw_sha256'],score=receipt['score'],
                baseline24=receipt['baseline24'],gain_vs24=receipt['gain'],controller_sha256=sha(OUT/'controller-combined.py'),
                meaning='Reuse the prior actual hot score only if every command matches its own recorded physical history from reset. Otherwise a new physical run is required.')
    write(OUT/'hot-replay.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','hot-replay'])
    parser.add_argument('--case',type=int,choices=range(len(CASES)))
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='hot-replay':hot_replay()
    else:
        check();building,weather,steps=CASES[args.case]
        subprocess.run([sys.executable,str(ROOT/'scripts/run_submission24_month.py'),
                        '--controller',str(OUT/'controller-combined.py'),'--building',building,'--weather',weather,
                        '--steps',str(steps),'--output',str(OUT/f'combined-{args.case}.json')],check=True)
