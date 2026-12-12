"""Test cooling the whole fan group inside its band at unchanged peak pressure.

The older V26 cooled requesting rooms only; it increased mean flow without
reducing AHU runtime. This hypothesis synchronizes the group's thermal stock.
"""
import argparse
import json
from pathlib import Path
import study_submission24_economics as runner

ROOT=runner.ROOT
BASE=runner.BASE
OUT=ROOT/'experiments/evidence/v102-synchronized-cooling-20261211'
WRAPPER=Path(__file__).resolve()
DEPTHS={'half':.5,'one':1.}
ORIGINAL_LOAD=runner.load
POLICY=None

ADDITION='''

SYNCHRONIZED_DEPTH = __DEPTH__

class SynchronizedCoolingPolicy(AdaptiveReserveThermalPolicy):
    def reset(self):
        super().reset()
        self.sync_eligible = 0
        self.sync_selected = 0
        self.sync_pressure_rejects = 0
        self.sync_thermal_rejects = 0

    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        baseline = super()._allocate(ctrl, inds, now, free, lower, upper, tw, oat)
        if (SYNCHRONIZED_DEPTH <= 0 or baseline is None
                or not self.phase_current_mode or self.observed_vacant
                or self.preparing or self.startup_session_steps <= 36
                or np.max(baseline[4], initial=0.) > 1.e-7):
            return baseline
        self.sync_eligible += 1
        synchronized = np.maximum(lower + .2, upper - SYNCHRONIZED_DEPTH)
        candidate = super()._allocate(ctrl, inds, now, free, lower, synchronized, tw, oat)
        if candidate is None:
            return baseline
        if candidate[1] > baseline[1] + 1.:
            self.sync_pressure_rejects += 1
            return baseline
        if (np.max(candidate[4], initial=0.) > 1.e-7
                or np.any(candidate[5] < lower - .02)):
            self.sync_thermal_rejects += 1
            return baseline
        self.sync_selected += 1
        return candidate

def make_policy(metadata, action_spec=None, **overrides):
    return SynchronizedCoolingPolicy(metadata, action_spec, FROZEN_CONFIG,
        recovery_model=RECOVERY_MODEL, **dict(FROZEN_OPTIONS, **overrides))
'''


def configure():
    runner.OUT=OUT
    runner.CASES=[('building_train_1','phoenix_5')]
    runner.REFERENCES=[ROOT/'experiments/evidence/submission27-opening-reserve-20261211/screen-reserve-building_train_1-phoenix_5']
    runner.STEPS=2016


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise FileExistsError(OUT/'protocol.json')
    sources={}
    for label,depth in DEPTHS.items():
        source=BASE.read_text()+ADDITION.replace('__DEPTH__',repr(depth))
        compile(source,label,'exec')
        path=OUT/f'controller-{label}.py';path.write_text(source)
        sources[str(path.relative_to(ROOT))]=runner.sha(path)
    runner.write(OUT/'protocol.json',dict(
        hypothesis='Coordinate the rooms served by an already-needed fan, so different rooms do not repeatedly restart it at staggered times. Use spare flow capacity at no higher header pressure.',
        depths=DEPTHS,eligibility='Scheduled occupied, past first36calls, not vacant/preparing, baseline active with zero reheat. New predicted upper targets remain at least0.2K above the original lower bound. Reject any new reheat or predicted lower-bound violation beyond0.02K; reject pressure increase over1Pa.',
        baseline='Exact frozen notebook24; all observers learn the actual selected commands through the original history path.',
        distinction='V26 increased cooling only on requesting rooms. This changes the entire AHU group and constrains its pressure, with actual runtime and total weighted loss measured.',
        cases=runner.CASES,steps=runner.STEPS,seed=42,
        selection='Full7day loss must improve by >=1%, comfort-component increase<=0.0002, and observed AHU runtime must decrease. Otherwise reject unchanged synchronization variant.',
        next='A pass needs different-layout tropical feedback and fullmonth weather/seed validation. No score is inferred from lower runtime alone, no notebook is generated here.',
        runner_sha256=runner.sha(Path(runner.__file__)),wrapper_sha256=runner.sha(WRAPPER),base_sha256=runner.sha(BASE),sources=sources,
        submission_modified=False,public_score=False))
    print(OUT/'protocol.json',flush=True)


def capture_policy(label):
    mod=ORIGINAL_LOAD(label)
    original=mod.make_policy
    def make(*args,**kwargs):
        global POLICY
        POLICY=original(*args,**kwargs)
        return POLICY
    mod.make_policy=make
    return mod


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--variant',choices=DEPTHS)
    args=parser.parse_args()
    configure()
    if args.action=='prepare':
        prepare()
    else:
        plan=json.loads((OUT/'protocol.json').read_text())
        assert plan['wrapper_sha256']==runner.sha(WRAPPER)
        runner.load=capture_policy
        runner.run(args.variant,0)
        runner.write(OUT/f'{args.variant}-0.diagnostics.json',dict(
            eligible=POLICY.sync_eligible,selected=POLICY.sync_selected,
            pressure_rejects=POLICY.sync_pressure_rejects,thermal_rejects=POLICY.sync_thermal_rejects,
            wrapper_sha256=runner.sha(WRAPPER)))
        assert plan['wrapper_sha256']==runner.sha(WRAPPER)
