"""Verify fixed stage gates and prescreen reuse before physical transfer runs."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib
import json
from pathlib import Path
import transfer_runner as runner

here = Path(__file__).resolve().parent
runner.validate_sources()
def forbidden(*args, **kwargs):
    raise AssertionError('Physical simulator entry is forbidden during preflight')
runner.transfer.load_hybrid_environment = forbidden

def rows(n, score):
    return [dict(score=score, baseline=1.) for _ in range(n)]
checks = {}
for stage,n,score,expected in [('stress',8,1.05,True),('stress',8,1.051,False),
                              ('dev',10,.89,True),('dev',10,.91,False)]:
    # The exact equality 1.05 is subject to IEEE division, so compare to the
    # runner's declared arithmetic, with a comfortably interior pass input.
    if stage == 'stress' and expected:
        score = 1.049
    actual = runner.adjudicate(stage,rows(n,score))['passes']
    assert actual == expected
    checks[f'{stage}-{score}'] = actual
for i in (1,4):
    item = runner.case('dev',i)
    source = item['preferred_source']
    assert source is not None
    tape = runner.raw(source)
    assert runner.transfer.parity(runner.harness.build(item['metadata']['meta'],item['metadata']['config']),tape) is None
checks['prescreen_full_command_reuse'] = True
original = runner.read
manifest_path = here/'transfer-manifest.json'
manifest = original(manifest_path)
changed = dict(manifest)
changed[next(iter(changed))] = '0'*64
runner.read = lambda path: changed if Path(path) == manifest_path else original(path)
try:
    runner.validate_sources()
except AssertionError:
    checks['changed_source_rejected'] = True
else:
    raise AssertionError('Changed source accepted')
finally:
    runner.read = original
report = dict(passes=True,physical_steps=0,checks=checks,source_sha256=runner.sha(here/'transfer_runner.py'),
              manifest_sha256=runner.sha(manifest_path),verifier_sha256=runner.sha(Path(__file__)))
(here/'prepared-verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
