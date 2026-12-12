"""Scale the allocator's total-power proxy by the observed number of rooms.

Under exchangeable unknown occupancy, expected per-room comfort weight is
inversely proportional to room count. The old proxy was calibrated to the
39-room training layout. No building name enters the controller correction.
"""
import argparse
import json
from pathlib import Path
import study_submission24_economics as runner

ROOT=runner.ROOT
OUT=ROOT/'experiments/evidence/v99-normalized-effort-20261211'
BASE=runner.BASE
WRAPPER=Path(__file__).resolve()


def configure():
    runner.OUT=OUT
    runner.CASES=[('building_train_2','singapore_1')]
    runner.REFERENCES=[ROOT/'experiments/evidence/submission27-opening-reserve-20261211/screen-reserve-building_train_2-singapore_1']
    runner.STEPS=2016


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise FileExistsError(OUT/'protocol.json')
    source=BASE.read_text()
    before='    @staticmethod\n    def _cost(pred, lo, hi, electricity=0., heat=0.):'
    after='    def _cost(self, pred, lo, hi, electricity=0., heat=0.):'
    assert source.count(before)==1
    source=source.replace(before,after)
    before='+electricity/6000+heat/10000)'
    after='+(electricity/6000+heat/10000)*(len(self.zones)/39.))'
    assert source.count(before)==1
    source=source.replace(before,after)
    before='+(fan+cooling)/6000+coil.sum(axis=1)/10000'
    after='+((fan+cooling)/6000+coil.sum(axis=1)/10000)*(len(self.zones)/39.)'
    assert source.count(before)==1
    source=source.replace(before,after)
    compile(source,'normalized-effort','exec')
    target=OUT/'controller-scaled.py';target.write_text(source)
    runner.write(OUT/'protocol.json',dict(
        hypothesis='Correct the total-power versus summed-room-comfort objective for layout size under uniform expected per-room occupancy.',
        formula='Multiply both electricity and coil-heat proxy prices by N/39; N is the number of metadata-mapped rooms. The 39-room layout remains algebraically unchanged.',
        parameters='No fitted parameter, building-specific lookup, new model weights or occupancy labels.',
        primary_case=runner.CASES,steps=runner.STEPS,seed=42,
        selection='Direct seven-day tropical training loss must improve by at least 0.5%, with comfort component increase <=0.0002. A pass leads to a longer, separate-layout comparison, never immediate export.',
        next='Test separate larger and smaller layouts with the same formula, then full-month actual notebook24 comparisons and seed/weather diversity before a Kaggle projection.',
        base_sha256=runner.sha(BASE),runner_sha256=runner.sha(Path(runner.__file__)),wrapper_sha256=runner.sha(WRAPPER),
        sources={str(target.relative_to(ROOT)):runner.sha(target)},submission_modified=False,public_score=False))
    print(OUT/'protocol.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run'])
    args=parser.parse_args()
    configure()
    if args.action=='prepare':
        prepare()
    else:
        plan=json.loads((OUT/'protocol.json').read_text())
        assert plan['wrapper_sha256']==runner.sha(WRAPPER)
        runner.run('scaled',0)
        assert plan['wrapper_sha256']==runner.sha(WRAPPER)
