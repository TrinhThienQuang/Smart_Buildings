"""Keep the original allocation and admit a zonal-flow candidate on merit."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
import textwrap
from study_submission24_economics import ROOT,BASE,sha,write
import study_submission24_zone_heating as replay_helper

OUT=ROOT/'experiments/evidence/v106-heating-allocation-union-20261211'
WRAPPER=Path(__file__).resolve()
HELPER=Path(replay_helper.__file__).resolve()

SELECTION='''

def _choose_heating_allocation(self, ctrl, inds, now, free, lower, upper, tw, oat):
    original = _legacy_heating_allocation(self, ctrl, inds, now, free, lower, upper, tw, oat)
    # Identical targets or zero heating request cannot benefit from this change.
    if (not np.any(free < lower) or np.all(lower == lower[0])
            or not hasattr(self, '_physical_solution')):
        return original
    candidate = _zonal_heating_allocation(self, ctrl, inds, now, free, lower, upper, tw, oat)
    if candidate is None:
        return original
    b = self.theta[inds, 1] / 1000.
    old_cost, _ = self._physical_solution(original, b, now, free, lower, upper, tw, oat)
    new_cost, prediction = self._physical_solution(candidate, b, now, free, lower, upper, tw, oat)
    if new_cost < old_cost - 1.e-10:
        return (*candidate[:5], prediction)
    return original

FastThermalLoadPolicy._allocate = _choose_heating_allocation
'''


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError(OUT/'protocol.json')
    source=BASE.read_text()
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='FastThermalLoadPolicy')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_allocate')
    function=textwrap.dedent(''.join(source.splitlines(keepends=True)[method.lineno-1:method.end_lineno]))
    function=function.replace('def _allocate(', 'def _zonal_heating_allocation(',1)
    old_gap='max(.5,min(tw,308.15)-float(np.max(lower)))'
    assert function.count(old_gap)==1
    function=function.replace(old_gap,'np.maximum(.5,min(tw,308.15)-lower)')
    fallback='return super()._allocate(ctrl,inds,now,free,lower,upper,tw,oat)'
    assert function.count(fallback)==1
    function=function.replace(fallback,'return _legacy_heating_allocation(self,ctrl,inds,now,free,lower,upper,tw,oat)')
    assert 'super()' not in function
    source+='\n\n_legacy_heating_allocation = FastThermalLoadPolicy._allocate\n\n'+function+'\n'+SELECTION
    compile(source,'heating-union','exec')
    target=OUT/'controller-zone.py';target.write_text(source)
    write(OUT/'protocol.json',dict(
        hypothesis='A per-room minimum heating flow may save fan/outside-air heating, but warmer recirculated air can make a larger legacy flow cheaper than reheat. Retain both options and select using the same physical predicted comfort/energy objective.',
        algorithm='Run the unchanged legacy inverse allocation; only for unequal targets with positive heating demand also calculate the per-room-gap candidate. Re-evaluate both with the existing physical_solution helper and accept only strictly lower modeled cost. No new fitted weight or temperature target.',
        limitations='Monotonic one-step proxy cost is not an actual reward guarantee; future thermal coupling can differ. Actual official feedback is required. No claim that V105 unconditional variant passes.',
        cases=[dict(pair=['building_train_1','fairbanks_1'],steps=4032),dict(pair=['building_train_1','phoenix_5'],steps=2016)],
        selection='Cold14day weighted loss gain vs notebook24>=1%, comfort-component increase<=0.0003. Hot7day regression<=0.5%; exact full action induction is required for any hot baseline reuse.',
        next='Choose a passing heating mechanism only after actual feedback, then evaluate fullmonth on other layouts and update measured projections before notebook preparation.',
        controller_sha256=sha(target),wrapper_sha256=sha(WRAPPER),helper_sha256=sha(HELPER),runner_sha256=sha(ROOT/'scripts/run_submission24_month.py'),
        source_sha256=sha(BASE),submission_modified=False,public_score=False))
    print(OUT/'protocol.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','hot-replay'])
    parser.add_argument('--case',type=int,choices=[0,1],default=0)
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    else:
        plan=json.loads((OUT/'protocol.json').read_text())
        assert sha(WRAPPER)==plan['wrapper_sha256'] and sha(HELPER)==plan['helper_sha256']
        assert sha(OUT/'controller-zone.py')==plan['controller_sha256']
        assert sha(ROOT/'scripts/run_submission24_month.py')==plan['runner_sha256']
        if args.action=='hot-replay':
            replay_helper.OUT=OUT;replay_helper.WRAPPER=WRAPPER
            replay_helper.hot_replay()
        else:
            case=plan['cases'][args.case];building,weather=case['pair']
            subprocess.run([sys.executable,str(ROOT/'scripts/run_submission24_month.py'),
                            '--controller',str(OUT/'controller-zone.py'),'--building',building,'--weather',weather,
                            '--steps',str(case['steps']),'--output',str(OUT/f'zone-{args.case}.json')],check=True)
