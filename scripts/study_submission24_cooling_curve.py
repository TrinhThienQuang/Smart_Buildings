"""Test front/back loading cooling preparation with fixed start/end targets."""
import argparse
import json
from pathlib import Path
import study_submission24_economics as runner

ROOT=runner.ROOT
BASE=runner.BASE
OUT=ROOT/'experiments/evidence/v101-cooling-curve-20261211'
WRAPPER=Path(__file__).resolve()
POWERS={'late':.5,'early':2.}


def configure():
    runner.OUT=OUT
    runner.CASES=[('building_train_1','phoenix_5')]
    runner.REFERENCES=[ROOT/'experiments/evidence/submission27-opening-reserve-20261211/screen-reserve-building_train_1-phoenix_5']
    runner.STEPS=2016


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise FileExistsError(OUT/'protocol.json')
    source=BASE.read_text()
    ratio='float(np.clip(self.remaining_hours/duration,0.,1.))'
    assert source.count(ratio)==2
    sources={}
    for label,power in POWERS.items():
        # The exact matches belong to cooling ramp and stored-cooling ramp.
        # The separately spaced heating ramp is deliberately unchanged.
        candidate=source.replace(ratio,f'({ratio}**{power!r})')
        compile(candidate,label,'exec')
        target=OUT/f'controller-{label}.py';target.write_text(candidate)
        sources[str(target.relative_to(ROOT))]=runner.sha(target)
    runner.write(OUT/'protocol.json',dict(
        hypothesis='The linear air-temperature ramp can distribute compressor/fan work poorly relative to slower wall heat storage. Change its curvature without adding below-target cold storage or changing duration.',
        powers=POWERS,formula='target=final+(initial-final)*(remaining/duration)**power, with the existing stored-cooling final target preserved.',
        interpretation='Power2 frontloads preparation; power0.5 backloads it. No thermal lookahead, new sensor, private state, or per-building lookup.',
        unchanged='All notebook24 parameters, heating ramp, vacancies, model fitting and occupied bands.',
        cases=runner.CASES,steps=runner.STEPS,seed=42,
        selection='A candidate needs >=0.5% total-loss gain and comfort component delta<=0.0002 on the full seven-day hot training case to justify further physical evaluation.',
        next='Only a passing candidate receives tropical different-layout evaluation and full-duration checks, followed by a genuine candidate Kaggle projection with margin. No notebook export from this screen.',
        runner_sha256=runner.sha(Path(runner.__file__)),wrapper_sha256=runner.sha(WRAPPER),base_sha256=runner.sha(BASE),sources=sources,
        submission_modified=False,public_score=False))
    print(OUT/'protocol.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--variant',choices=POWERS)
    args=parser.parse_args()
    configure()
    if args.action=='prepare':
        prepare()
    else:
        plan=json.loads((OUT/'protocol.json').read_text())
        assert plan['wrapper_sha256']==runner.sha(WRAPPER)
        runner.run(args.variant,0)
        assert plan['wrapper_sha256']==runner.sha(WRAPPER)
