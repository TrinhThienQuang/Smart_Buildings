"""A four-point joint parameter screen; no submission export in this script."""
import argparse
import ast
import json
from pathlib import Path
import re
import numpy as np
import study_submission24_economics as runner

ROOT=runner.ROOT
BASE=runner.BASE
OUT=ROOT/'experiments/evidence/v100-joint-schedule-search-20261211'
WRAPPER=Path(__file__).resolve()
ORIGINAL_WRITE=runner.write
BOUNDS={'recovery_hours':[1.,5.], 'storage_k':[0.,4.], 'setback_k':[5.,25.]}


def configure(index):
    runner.OUT=OUT
    runner.STEPS=4032 if index==0 else 2016
    # The common runner still owns all initial/exogenous/reward checks.
    def write(path,value):
        if isinstance(value,dict) and 'scope' in value:
            value['scope']=f'{runner.STEPS/288:g}-day training physical parameter screen; not a Kaggle score or submission qualification.'
            value['joint_search_wrapper_sha256']=runner.sha(WRAPPER)
        ORIGINAL_WRITE(path,value)
    runner.write=write


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise FileExistsError(OUT/'protocol.json')
    source=BASE.read_text()
    match=re.search(r'^FROZEN_OPTIONS = (.+)$',source,re.MULTILINE)
    assert match
    original=ast.literal_eval(match.group(1))
    rng=np.random.default_rng(20261211)
    columns={key:(rng.permutation(4)+rng.random(4))/4 for key in BOUNDS}
    settings={}
    sources={}
    for i in range(4):
        label=f'joint{i+1}'
        options=dict(original)
        changes={key:round(lo+(hi-lo)*columns[key][i],4) for key,(lo,hi) in BOUNDS.items()}
        options.update(changes);settings[label]=changes
        candidate=source[:match.start(1)]+repr(options)+source[match.end(1):]
        compile(candidate,label,'exec')
        path=OUT/f'controller-{label}.py';path.write_text(candidate)
        sources[str(path.relative_to(ROOT))]=runner.sha(path)
    ORIGINAL_WRITE(OUT/'protocol.json',dict(
        hypothesis='Search interactions among night heat retention, cooling preparation and stored cooling instead of adding single tiny heuristic corrections.',
        sampling='Four Latin-hypercube points, fixed RNG seed20261211; no development scores enter candidate generation.',
        bounds=BOUNDS,settings=settings,seed=42,
        cases=[dict(pair=list(runner.CASES[0]),steps=4032),dict(pair=list(runner.CASES[1]),steps=2016)],
        selection='Use actual weighted loss and all costs to the episode end. Compare each case with the same-duration notebook24 reference. Select best mean relative gain only if >=1%, neither case regresses over1%, comfort component delta <=0.0003 on either case. All failures remain recorded.',
        next='Any selected setting must pass longer separate-layout/weather/seed comparisons directly against notebook24 and V22. A Kaggle projection must retain a margin below0.0095, not just a rounded point estimate. No automatic notebook build.',
        runner_sha256=runner.sha(Path(runner.__file__)),wrapper_sha256=runner.sha(WRAPPER),base_sha256=runner.sha(BASE),sources=sources,
        submission_modified=False,public_score=False))
    print(json.dumps(settings),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--variant',choices=['joint1','joint2','joint3','joint4'])
    parser.add_argument('--case',type=int,choices=[0,1])
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
    else:
        plan=json.loads((OUT/'protocol.json').read_text())
        assert plan['wrapper_sha256']==runner.sha(WRAPPER)
        configure(args.case)
        runner.run(args.variant,args.case)
        assert plan['wrapper_sha256']==runner.sha(WRAPPER)
