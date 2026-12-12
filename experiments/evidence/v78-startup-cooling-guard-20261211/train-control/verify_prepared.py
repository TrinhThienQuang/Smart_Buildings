"""Check source bindings, fixed gates and fail-closed paths without simulation."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[variable] = '1'
import copy
import importlib.util
import inspect
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('prepared_v78_train_runner', HERE / 'train_runner.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def forbidden_environment(*args, **kwargs):
    raise AssertionError('Preflight attempted to create a physical environment')


runner.qualification.load_hybrid_environment = forbidden_environment
runner.validate_sources()
assert tuple(inspect.signature(runner.qualification.simulate).parameters) == ('b', 'w', 'n', 'm', 'prefix', 'base')


def rows(scores, aligned=1.):
    return [dict(score=value, components=[.01, .02, value - .03],
                 references=dict(v22=[1., .01], aligned=[aligned, .01])) for value in scores]


cases = [
    ('all_gates_pass', rows([.94] * 5), True),
    ('mean_gain_too_small', rows([.96] * 5), False),
    ('too_few_wins', rows([.6, .94, 1.01, 1.01, 1.01]), False),
    ('pair_regression', rows([.8, .8, .8, .8, 1.051]), False),
    ('aligned_regression', rows([.94] * 5, aligned=.88), False),
    ('leave_one_out_failure', rows([.69, .999, .999, .999, 1.04]), False),
]
checks = []
for name, values, expected in cases:
    result = runner.adjudicate(values)
    assert result['passes'] == expected, name
    checks.append(dict(check=name, passes=expected, gain=result['mean_gain'], wins=result['wins'], worst_loo=result['worst_loo_delta']))

# Tampered source binding must fail before environment construction.
original_read = runner.read
altered = copy.deepcopy(original_read(HERE / 'train-manifest.json'))
first = next(iter(altered))
altered[first] = '0' * 64
runner.read = lambda path: altered if Path(path) == HERE / 'train-manifest.json' else original_read(path)
try:
    runner.validate_sources()
except AssertionError:
    tamper_rejected = True
else:
    raise AssertionError('Tampered source binding accepted')
finally:
    runner.read = original_read

# Missing prescreen artifact is a genuine prerequisite for run(), and the
# prescreen entry remains read-only even if the jobs finish during preflight.
try:
    bindings = runner.prescreen()
except (FileNotFoundError, AssertionError) as error:
    prescreen_state = dict(ready=False, observed=type(error).__name__)
else:
    prescreen_state = dict(ready=True, receipt_bindings=len(bindings))

report = dict(source_bindings_valid=True, helper_signature_unchanged=True,
              gate_cases=checks, tamper_rejected=tamper_rejected,
              prescreen=prescreen_state, new_physical_steps=0,
              wrapper_sha256=runner.sha(HERE / 'train_runner.py'),
              train_protocol_sha256=runner.sha(HERE / 'train-protocol.json'),
              train_manifest_sha256=runner.sha(HERE / 'train-manifest.json'),
              verifier_sha256=runner.sha(Path(__file__)), passes=True)
(HERE / 'prepared-verification.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
