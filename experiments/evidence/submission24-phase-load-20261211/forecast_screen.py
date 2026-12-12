"""Chronological diagnostic on fixed actual V78 commands; not a reward result."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import json
import sys
import types
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
V78 = ROOT / 'experiments/evidence/v78-startup-cooling-guard-20261211'
module = types.ModuleType('phase_forecast_screen')
sys.modules[module.__name__] = module
nb = json.loads((ROOT / 'notebooks/24_candidate_phase_load.ipynb').read_text())
exec(''.join(nb['cells'][2]['source']), module.__dict__)


class Shadow(module.PhaseCalibratedThermalPolicy):
    def _allocate(self, *args):
        # Calculate the recommendation, then issue the unchanged real reference
        # command. Its recorded future sensor is a valid forecast label.
        super()._allocate(*args)
        return module.SubmissionThermalPolicy._allocate(self, *args)


rows = []
for building, weather in [('building_train_1', 'fairbanks_1'),
                          ('building_train_1', 'phoenix_5'),
                          ('building_train_7', 'atlanta_8')]:
    meta = json.loads((ROOT / f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json').read_text())['meta']
    receipt = json.loads((V78 / ('transfer/dev-atlanta_8-candidate.json' if building == 'building_train_7'
                                else f'train/full-{weather}.json')).read_text())
    with np.load(receipt['source'], allow_pickle=False) as tape:
        observations, actions, discrete = (tape[key] for key in ('observations', 'actions', 'discrete'))
    policy = Shadow(meta, None, module.FROZEN_CONFIG, recovery_model=module.RECOVERY_MODEL,
                    **dict(module.FROZEN_OPTIONS, opening_load_compensation=False, startup_heating_guard=False))
    for tick in range(4032):
        command = policy.get_action(observations[tick])
        # Exact reference commands establish labels belong to the tested forecast.
        if not (np.array_equal(command['continuous_action'], actions[tick])
                and np.array_equal(command['discrete_action'], discrete[tick])):
            raise AssertionError((building, weather, tick))
    n = policy.phase_load_matured_calls
    row = dict(pair=[building, weather], steps=4032, forecast_room_calls=n,
               raw_rmse=float(np.sqrt(policy.phase_raw_squared_error/n)),
               corrected_rmse=float(np.sqrt(policy.phase_corrected_squared_error/n)))
    row['rmse_reduction'] = 1. - row['corrected_rmse']/row['raw_rmse']
    rows.append(row)
    print(json.dumps(row), flush=True)
(OUT / 'forecast-screen.json').write_text(json.dumps(dict(
    rows=rows, scope='Fixed reference actual-command chronological forecast check only. '
    'No score, new action outcome or Kaggle gain inferred.'), indent=2) + '\n')
