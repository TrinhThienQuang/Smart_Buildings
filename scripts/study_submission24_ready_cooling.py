"""Backload stored cooling only within the existing opening-temperature buffer."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys

from study_submission24_economics import ROOT, BASE, sha, write

OUT = ROOT / 'experiments/evidence/v110-ready-cooling-20261211'
PARENT = ROOT / 'experiments/evidence/v106-heating-allocation-union-20261211/controller-zone.py'
WRAPPER = Path(__file__).resolve()
CASES = [('building_train_1', 'phoenix_5'), ('building_train_2', 'singapore_1')]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        raise FileExistsError(OUT / 'protocol.json')
    source = PARENT.read_text()
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.ClassDef) and n.name == 'StoredCoolingPolicy')
    lines = source.splitlines(keepends=True)
    old = ''.join(lines[node.lineno-1:node.end_lineno])
    before = '            target=final+(max(initial,final)-final)*float(np.clip(self.remaining_hours/duration,0.,1.))'
    after = '''            width=max(initial,final)-final
            power=1.
            if width>1.e-8 and duration>1./12.+1.e-8:
                # Keep the final preparation step within the ordinary upper target.
                upper=float(self.comfort_temp_window[1])-self.comfort_margin
                headroom=float(np.clip((upper-final)/width,0.,1.))
                if headroom>0.:
                    last_ratio=(1./12.)/duration
                    power=float(np.clip(np.log(headroom)/np.log(last_ratio),.5,1.))
            ratio=float(np.clip(self.remaining_hours/duration,0.,1.))
            target=final+width*ratio**power'''
    assert old.count(before) == 1
    source = ''.join(lines[:node.lineno-1]) + old.replace(before, after) + '\n' + ''.join(lines[node.end_lineno:])
    compile(source, 'ready-cooling', 'exec')
    controller = OUT / 'controller-ready.py'
    controller.write_text(source)
    write(OUT / 'protocol.json', dict(
        hypothesis='Late cooling can save envelope heat ingress, but without sufficient stored-cold buffer it can leave rooms above the occupied target. Derive curvature from the existing buffer instead of applying power0.5 everywhere.',
        mechanism='Keep the ordinary cooling ramp linear. For an existing stored-cooling target, choose power in[0.5,1] so the last five-minute preparation target does not exceed the ordinary occupied upper target when the original linear ramp permits it. No new storage depth, duration, margin or climate-specific coefficient.',
        parent_sha256=sha(PARENT), base_sha256=sha(BASE), controller_sha256=sha(controller),
        wrapper_sha256=sha(WRAPPER), runner_sha256=sha(ROOT/'scripts/run_submission24_month.py'),
        cases=[dict(pair=list(pair), steps=2016) for pair in CASES], seed=42,
        decision='Measure actual7day loss on hot and tropical training climates. Retain only if useful compared with original24 and V108 without a material comfort regression. Any final panel must be measured on the selected exact source, or reused after complete own-history action equality.',
        handoff='No notebook from these two cases. Full-month panel and adequate Kaggle projection margin still required.',
        submission_modified=False, public_score=False))
    print(OUT / 'protocol.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--case', type=int, choices=range(len(CASES)), default=0)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    else:
        plan = json.loads((OUT/'protocol.json').read_text())
        assert sha(WRAPPER) == plan['wrapper_sha256']
        assert sha(OUT/'controller-ready.py') == plan['controller_sha256']
        assert sha(ROOT/'scripts/run_submission24_month.py') == plan['runner_sha256']
        building, weather = CASES[args.case]
        subprocess.run([sys.executable, str(ROOT/'scripts/run_submission24_month.py'),
                        '--controller', str(OUT/'controller-ready.py'),
                        '--building', building, '--weather', weather, '--steps', '2016',
                        '--output', str(OUT/f'ready-{args.case}.json')], check=True)
