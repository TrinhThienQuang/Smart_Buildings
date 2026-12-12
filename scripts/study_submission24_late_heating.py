"""Test a slower initial one-hour heating ramp without moving its endpoint."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys

from study_submission24_economics import ROOT, sha, write

OUT = ROOT/'experiments/evidence/v112-late-heating-20261211'
PARENT = ROOT/'experiments/evidence/v108-combined-allocation-20261211/controller-combined.py'
WRAPPER = Path(__file__).resolve()
CASES = [('building_train_1', 'fairbanks_1'), ('building_train_8', 'fairbanks_8')]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise FileExistsError(OUT/'protocol.json')
    source = PARENT.read_text()
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.ClassDef) and n.name == 'HeatingTimingPolicy')
    lines = source.splitlines(keepends=True)
    old = ''.join(lines[node.lineno-1:node.end_lineno])
    ratio = 'float(np.clip(self.remaining_hours/duration, 0., 1.))'
    assert old.count(ratio) == 1
    source = ''.join(lines[:node.lineno-1]) + old.replace(ratio, '('+ratio+'**.5)') + '\n' + ''.join(lines[node.end_lineno:])
    compile(source, 'late-heating', 'exec')
    controller = OUT/'controller-late.py'
    controller.write_text(source)
    write(OUT/'protocol.json', dict(
        hypothesis='Earlier2h heating increased full-month energy. Test a gradual later one-hour ramp, keeping the learned selective2h recovery override for risky rooms and the original final opening target.',
        mechanism='Only the HeatingTimingPolicy ramp ratio changes from r to sqrt(r). Cold rooms begin the same one-hour interval at the same temperature and reach the same final target, with less heat in its first part. The existing risk-based SelectiveRecoveryPolicy can still raise their targets. No change to cooling, airflow selection, model, margins, vacancy, opening guard or preparation length.',
        prior_evidence='V1092h heating failed. EarlierV30late-half-hour rule is a different discontinuous timing policy; its results are not relabeled. This new joint candidate must be evaluated on actual full-month loss.',
        cases=[dict(pair=list(p), steps=8640) for p in CASES], seed=42,
        decision='Run B1/Fairbanks1 full30days first. Expand only if total-loss gain vs the fixed V108 parent>=0.5% and comfort-component increase<=0.0001. Otherwise reject. These screening thresholds do not qualify a notebook or a Kaggle score.',
        controller_sha256=sha(controller), parent_sha256=sha(PARENT), wrapper_sha256=sha(WRAPPER),
        runner_sha256=sha(ROOT/'scripts/run_submission24_month.py'),
        submission_modified=False, public_score=False))
    print(OUT/'protocol.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare','run'])
    parser.add_argument('--case', type=int, choices=range(len(CASES)), default=0)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    else:
        plan = json.loads((OUT/'protocol.json').read_text())
        assert sha(WRAPPER) == plan['wrapper_sha256']
        assert sha(OUT/'controller-late.py') == plan['controller_sha256']
        assert sha(ROOT/'scripts/run_submission24_month.py') == plan['runner_sha256']
        building,weather = CASES[args.case]
        subprocess.run([sys.executable,str(ROOT/'scripts/run_submission24_month.py'),
                        '--controller',str(OUT/'controller-late.py'),
                        '--building',building,'--weather',weather,
                        '--output',str(OUT/f'late-{args.case}.json')],check=True)
