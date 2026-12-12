from pathlib import Path
import sys

_candidates = (
    Path('/kaggle/input/competitions/neurips-2026-smart-buildings'),
    Path('/kaggle/input/neurips-2026-smart-buildings'),
)
DATA_ROOT = next((p for p in _candidates if (p / 'smart_buildings').is_dir()), None)
if DATA_ROOT is None:
    raise FileNotFoundError('Attach the Smart Buildings competition data to this notebook.')
for directory in (DATA_ROOT, DATA_ROOT / 'kaggle_evaluation'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from kaggle_evaluation import smart_buildings_inference_server as sb_server

class TransferPolicy(sb_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.controller = make_policy(building_meta_data, action_spec)

    def get_action(self, obs):
        return self.controller.get_action(obs)

sb_server.SmartBuildingsInferenceServer(TransferPolicy).run(
    competition_data_folder=str(DATA_ROOT),
)
