"""Use each room's own target in the minimum heating-airflow calculation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import types
import numpy as np
from study_submission24_economics import ROOT,BASE,sha,write

OUT=ROOT/'experiments/evidence/v105-zone-heating-gap-20261211'
WRAPPER=Path(__file__).resolve()


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError(OUT/'protocol.json')
    source=BASE.read_text()
    patterns=['max(0.5, min(tw, 308.15)-float(np.max(lower)))',
              'max(.5,min(tw,308.15)-float(np.max(lower)))',
              'max(.5, min(tw, 308.15)-float(np.max(lower)))']
    for before in patterns:
        assert source.count(before)==1
        source=source.replace(before,'np.maximum(.5, min(tw, 308.15)-lower)')
    compile(source,'zone-heating','exec')
    controller=OUT/'controller-zone.py';controller.write_text(source)
    write(OUT/'protocol.json',dict(
        hypothesis='During preparation, room heating targets can differ. Using the group maximum target in every room heating-flow denominator can oversize airflow in low-target rooms. Calculate the gap from each room own target instead.',
        equation='flow_heat_i=max(request_i,0)/(1206*max(0.5,min(Twater,308.15)-lower_i)); retain original per-room water/flow/discharge caps and fan-pressure/damper rules.',
        unchanged='All notebook24 options, thermal identification, schedules, setpoint bands, cooling request formula, cost coefficients and recovery model. Correct the same formula in legacy/fast/frontier implementations; frontier stays disabled.',
        motivation='This is an allocation mechanism test, not another target/temperature-grid refinement. Earlier temperature-preserving optimization on20V30states is not a global bound on variable-target notebook24 preparation.',
        cases=[dict(pair=['building_train_1','fairbanks_1'],steps=4032),dict(pair=['building_train_1','phoenix_5'],steps=2016)],
        selection='Cold14day weighted loss gain vs notebook24>=1%, comfort increase<=0.0003. Hot7day must not regress by>0.5%; reuse only if all actual saved-history actions are exactly equal, otherwise perform a new physical rollout.',
        next='A pass requires fullmonth direct feedback on other layouts/weather/seeds, enough margin in the Kaggle projection, runtime/review and a new self-contained notebook. No immediate export.',
        controller_sha256=sha(controller),wrapper_sha256=sha(WRAPPER),runner_sha256=sha(ROOT/'scripts/run_submission24_month.py'),
        source_sha256=sha(BASE),submission_modified=False,public_score=False))
    print(OUT/'protocol.json',flush=True)


def verify_bindings():
    plan=json.loads((OUT/'protocol.json').read_text())
    assert plan['controller_sha256']==sha(OUT/'controller-zone.py')
    assert plan['wrapper_sha256']==sha(WRAPPER)
    assert plan['runner_sha256']==sha(ROOT/'scripts/run_submission24_month.py')
    return plan


def hot_replay():
    verify_bindings()
    profile=ROOT/'experiments/evidence/submission27-opening-reserve-20261211/screen-reserve-building_train_1-phoenix_5'
    receipt=json.loads(profile.with_suffix('.json').read_text())
    assert receipt['raw_sha256']==sha(profile.with_suffix('.npz'))
    meta=json.loads((ROOT/'results/vacancy-thermal-20261208/full-building_train_1-phoenix_5/metadata.json').read_text())['meta']
    mod=types.ModuleType('zone_heating_replay');sys.modules[mod.__name__]=mod
    exec(compile((OUT/'controller-zone.py').read_text(),'zone-heating','exec'),mod.__dict__)
    policy=mod.make_policy(meta,None)
    with np.load(profile.with_suffix('.npz'),allow_pickle=False) as z:
        first=None
        for tick,obs in enumerate(z['observations'][:-1]):
            command=policy.get_action(obs)
            if not(np.array_equal(command['continuous_action'],z['actions'][tick]) and np.array_equal(command['discrete_action'],z['discrete'][tick])):
                first=tick;break
        count=len(z['actions']) if first is None else first
    result=dict(exact=first is None,exact_commands=count,first_mismatch=first,baseline24=receipt['score'],
                raw_sha256=receipt['raw_sha256'],controller_sha256=sha(OUT/'controller-zone.py'),
                meaning='Exact full action induction on its own saved observations permits deterministic original physical result reuse only when exact=True.',public_score=False)
    write(OUT/'hot-replay.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','hot-replay'])
    parser.add_argument('--case',type=int,choices=[0,1],default=0)
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='hot-replay':hot_replay()
    else:
        plan=verify_bindings();case=plan['cases'][args.case];building,weather=case['pair']
        subprocess.run([sys.executable,str(ROOT/'scripts/run_submission24_month.py'),
                        '--controller',str(OUT/'controller-zone.py'),'--building',building,'--weather',weather,
                        '--steps',str(case['steps']),'--output',str(OUT/f'zone-{args.case}.json')],check=True)
