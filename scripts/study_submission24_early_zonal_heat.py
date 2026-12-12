"""Test whether efficient zonal airflow changes the value of earlier heating."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
from study_submission24_economics import ROOT,BASE,sha,write
import study_submission24_zone_heating as replay_helper

OUT=ROOT/'experiments/evidence/v109-early-zonal-heat-20261211'
PARENT=ROOT/'experiments/evidence/v106-heating-allocation-union-20261211/controller-zone.py'
WRAPPER=Path(__file__).resolve()
HELPER=Path(replay_helper.__file__).resolve()
CASES=[('building_train_8','fairbanks_8'),('building_train_1','fairbanks_1')]


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError(OUT/'protocol.json')
    source=PARENT.read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='HeatingTimingPolicy')
    lines=source.splitlines(keepends=True)
    old=''.join(lines[node.lineno-1:node.end_lineno])
    new=old
    replacements={
        "('baseline', 'late_half_hour', 'ramp_one_hour')":"('baseline', 'late_half_hour', 'ramp_one_hour', 'ramp_two_hours')",
        '        self.heating_timing = heating_timing\n':'        self.heating_timing = heating_timing\n        self.heating_preparation_hours = 2. if heating_timing == \'ramp_two_hours\' else 1.\n',
        'self.remaining_hours > 1.+1e-5':'self.remaining_hours > self.heating_preparation_hours+1e-5',
        'or not bool(obs[self.comfort_soon_idx] > .5))':'or self.remaining_hours > self.heating_preparation_hours+1e-5\n                or (self.heating_preparation_hours <= 1. and not bool(obs[self.comfort_soon_idx] > .5)))',
        '        final = zlo+.1\n':'        final = (max(zlo+.1, final_lower+self.comfort_margin)\n                 if self.heating_preparation_hours > 1. else zlo+.1)\n',
        '            initial, duration = self.heating_timing_origins[key]\n':'''            initial, duration = self.heating_timing_origins[key]
            if (self.remaining_hours <= 1.+1e-5 and duration > 1.+1e-5
                    and initial >= final-1.e-8):
                # Rooms already warm at2h retain the ordinary1h preparation.
                current = float(obs[zone['temp_idx']])*self._zone_std+self._zone_mean
                initial, duration = min(current, final), max(self.remaining_hours, 1./12.)
                self.heating_timing_origins[key] = (initial, duration)
            if self.remaining_hours > 1.+1e-5 and initial >= final-1.e-8:
                return zlo, zhi
''',
        '        return min(zlo, new_lower), zhi\n':'''        if self.heating_preparation_hours > 1. and self.remaining_hours > 1.+1e-5:
            return max(zlo, new_lower), zhi
        return min(zlo, new_lower), zhi
''',
    }
    # get_source span excludes trailing newline on some AST versions.
    if not new.endswith('\n'):new+='\n'
    for before,after in replacements.items():
        assert new.count(before)==1,before
        new=new.replace(before,after)
    source=''.join(lines[:node.lineno-1])+new+''.join(lines[node.end_lineno:])
    before="'heating_timing': 'ramp_one_hour'"
    assert source.count(before)==1
    source=source.replace(before,"'heating_timing': 'ramp_two_hours'")
    compile(source,'early-zonal-heat','exec')
    target=OUT/'controller-zone.py';target.write_text(source)
    write(OUT/'protocol.json',dict(
        hypothesis='The old max-target flow denominator erased the ventilation-efficiency benefit of gradually heating colder rooms. With zonal flow allocation, start a2h ramp in cold rooms, then account for all later heat and holiday costs over30days.',
        rationale='At a35C discharge limit a colder target room accepts more net heat per unit airflow. Earlier low-target heating may use less outside air and spread recovery, despite longer envelope heat loss; actual total loss determines the answer.',
        mechanism='Add explicit ramp_two_hours option. Use observed per-zone occupied lower target, allow raise during remaining2..1h only for rooms initially below it. Initially warm rooms retain the old1h preparation. Existing selective recovery, vacancy guards and all cooling/storage settings remain unchanged.',
        prior_failure='V43 fixed3h/4K cold-debt rule on the old allocator worsened loss. This is a different joint mechanism with zonal airflow, explicit2h heating targets and no fitted debt threshold. The old failure is not relabeled as passed.',
        cases=[dict(pair=list(pair),steps=8640) for pair in CASES],seed=42,
        initial_evaluation='Run B8/Fairbanks8 full30days first. Compare actual weighted loss with both original24 and the measured V108 allocation controller; require a useful additional gain before expanding to more cases. No single firstweek promotion.',
        handoff='No notebook from this isolated test. Need robust measured climate/layout/seed transfer and a reasonable Kaggle projection with margin below0.0095.',
        controller_sha256=sha(target),wrapper_sha256=sha(WRAPPER),helper_sha256=sha(HELPER),runner_sha256=sha(ROOT/'scripts/run_submission24_month.py'),
        parent_sha256=sha(PARENT),base_sha256=sha(BASE),submission_modified=False,public_score=False))
    print(OUT/'protocol.json',flush=True)


def check():
    plan=json.loads((OUT/'protocol.json').read_text())
    assert sha(OUT/'controller-zone.py')==plan['controller_sha256']
    assert sha(WRAPPER)==plan['wrapper_sha256'] and sha(HELPER)==plan['helper_sha256']
    assert sha(ROOT/'scripts/run_submission24_month.py')==plan['runner_sha256']
    return plan


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','hot-replay'])
    parser.add_argument('--case',type=int,choices=range(len(CASES)),default=0)
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='hot-replay':
        check();replay_helper.OUT=OUT;replay_helper.WRAPPER=WRAPPER
        replay_helper.hot_replay()
    else:
        check();building,weather=CASES[args.case]
        subprocess.run([sys.executable,str(ROOT/'scripts/run_submission24_month.py'),
                        '--controller',str(OUT/'controller-zone.py'),'--building',building,'--weather',weather,
                        '--output',str(OUT/f'early-{args.case}.json')],check=True)
