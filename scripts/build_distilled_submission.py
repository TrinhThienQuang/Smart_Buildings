#!/usr/bin/env python3
"""Package the already validated MLP V5 + frozen adaptive plant, without tuning."""
from __future__ import annotations
import hashlib
import json
from build_mlp_notebooks import ROOT, _notebook, _md_cell, _code_cell

MODEL_SHA = '14b98c7e6ba03379553bd64e2728070009730ec8f3ee09ef897f2d53a6c13953'
CONFIG_SHA = 'a4b5ef33f5b47b46d17a6f600cb80337f65184960e97aeab285d361957607038'
POLICY_SHA = '1b243673f716b37349b70fc7e34cb866c4e21f31284236d689ef7eca28644cb7'
FEATURE_SHA = 'ebdcb7dbc2587b776f2f7d2dc8e4d38cb7524f25af2c3e14e14fb77d0482477a'


def build_policy_source():
    source = (ROOT/'smart_buildings/learning/zone_mlp.py').read_text()
    if hashlib.sha256(source.encode()).hexdigest() != FEATURE_SHA:
        raise ValueError('Feature implementation differs from validated V5; do not silently repackage')
    inference = source.split('def train_mlp_torch(', 1)[0]
    # Everything below is inference only, NumPy + stdlib. The teacher source
    # is read from the exact trained bundle and verified before execution.
    return inference + '\n' + f'''import hashlib
import json
import sys
import types
from dataclasses import asdict

EXPECTED_MODEL_SHA256 = {MODEL_SHA!r}
EXPECTED_CONFIG_SHA256 = {CONFIG_SHA!r}
EXPECTED_POLICY_SHA256 = {POLICY_SHA!r}
EXPECTED_FEATURE_SHA256 = {FEATURE_SHA!r}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bundle(input_root):
    matches = sorted(Path(input_root).rglob('distillation_training.json'))
    if len(matches) != 1:
        raise ValueError('Attach exactly one full Output exp-quang-mlp V5/run378024315; no old model outputs')
    root = matches[0].parent
    report = json.loads(matches[0].read_text())
    if (report.get('schema') != 'adaptive-zone-distillation-v1'
        or report.get('status') != 'trained_not_closed_loop_validated'
        or report.get('model_sha256') != EXPECTED_MODEL_SHA256
        or report.get('teacher_config_sha256') != EXPECTED_CONFIG_SHA256
        or report.get('teacher_source_sha256') != EXPECTED_POLICY_SHA256
        or report.get('feature_source_sha256') != EXPECTED_FEATURE_SHA256):
        raise ValueError('Not the validated full MLP V5 bundle')
    for relative, expected in [('zone_mlp.npz', EXPECTED_MODEL_SHA256),
                               ('teacher/best_config.json', EXPECTED_CONFIG_SHA256),
                               ('teacher/adaptive_plant_policy.py', EXPECTED_POLICY_SHA256)]:
        if digest(root / relative) != expected:
            raise ValueError('Artifact hash mismatch: ' + relative)
    teacher_source = (root / 'teacher/adaptive_plant_policy.py').read_text()
    module = types.ModuleType('submission_frozen_adaptive_' + EXPECTED_POLICY_SHA256[:12])
    sys.modules[module.__name__] = module
    exec(compile(teacher_source, str(root / 'teacher/adaptive_plant_policy.py'), 'exec'), module.__dict__)
    config = json.loads((root / 'teacher/best_config.json').read_text())
    if set(config) != set(asdict(module.AdaptivePlantConfig())) or not all(np.isfinite(v) for v in config.values()):
        raise ValueError('Incomplete or invalid teacher config')
    model = MLPNumpyModel.load(root / 'zone_mlp.npz')
    if model.feature_version != 'zone-v2':
        raise ValueError('Expected zone-v2 model')
    return {{'root': root, 'module': module, 'config': module.AdaptivePlantConfig(**config), 'model': model}}


def make_controller(bundle, metadata, action_spec):
    base = bundle['module'].AdaptivePlantPolicy
    model = bundle['model']
    class DistilledZone(base):
        name = 'adaptive_plant_mlp_zone_v5'
        def __init__(self):
            super().__init__(metadata, action_spec, config=bundle['config'])
            self.encoder = ZoneMLPFeatureEncoder(metadata, 'zone-v2')
        def reset(self):
            super().reset()
            if getattr(self, 'encoder', None) is not None:
                self.encoder.reset()
        def get_action(self, obs):
            action = super().get_action(obs)
            pred = model.predict(self.encoder.transform_step(obs))
            if pred.shape != (len(self.encoder.zones), 2) or not np.isfinite(pred).all():
                raise ValueError('Invalid MLP zone prediction')
            action['continuous_action'][self.encoder.action_indices] = pred
            if (action['continuous_action'].shape != (self.n_continuous,)
                or not np.isfinite(action['continuous_action']).all()
                or np.any(np.abs(action['continuous_action']) > 1)
                or action['discrete_action'].shape != (self.n_discrete,)
                or not np.isin(action['discrete_action'], [0, 1]).all()):
                raise ValueError('Invalid raw submission action; no fallback')
            return action
    return DistilledZone()
'''


def build_notebook():
    policy = build_policy_source()
    server = '''import os
from pathlib import Path
import sys
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
COMP_DIR = Path('/kaggle/input/competitions/neurips-2026-smart-buildings')
for path in (COMP_DIR, COMP_DIR/'kaggle_evaluation'):
    if str(path) not in sys.path: sys.path.insert(0, str(path))
from kaggle_evaluation import smart_buildings_inference_server

BUNDLE = load_bundle('/kaggle/input')
identity = {'method':'frozen adaptive Plant + MLP Zone',
            'model_sha256':EXPECTED_MODEL_SHA256,
            'config_sha256':EXPECTED_CONFIG_SHA256,
            'policy_sha256':EXPECTED_POLICY_SHA256,
            'training_run':378024315,'validation_run':378030003}
Path('/kaggle/working/mlp_submission_identity.json').write_text(json.dumps(identity,indent=2)+'\\n')
print(json.dumps(identity,indent=2), flush=True)

class TransferPolicy(smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.controller = make_controller(BUNDLE, building_meta_data, action_spec)
    def get_action(self, obs):
        return self.controller.get_action(obs)

smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run(
    competition_data_folder=str(COMP_DIR))
'''
    return _notebook([
        _md_cell('intro', '# 17 — Nộp MLP V5 + Plant adaptive cố định\n\n'
                 '**Dùng lại notebook Kaggle exp-quang-submit-mlp**. Import file này thay code cũ; giữ nguyên notebook submission adaptive champion. '
                 '**Input:** Smart Buildings Competition + **toàn bộ Output exp-quang-mlp Version5/run378024315**. '
                 'Không dùng rollout hoặc trọng số MLP V4. CPU/None, Internet Off, session mới.\n\n'
                 'Model này đạt validation10 mean0.019582425, teacher0.019837183, thắng5/10, gate giữ chất lượng đạt. '
                 'Cải thiện1.28% chủ yếu từ Fairbanks8; **chưa có Public score mới**. '
                 'Đây là bản nộp đối chứng MLP; không cam kết vượt Public0.02128.'),
        _code_cell('policy',policy),_code_cell('server',server),
        _md_cell('usage','## Chạy và nộp\n\n'
                 'Save Version → Save & Run All đúng một lần. Đợi gateway chạy xong; xác nhận model hash14b98c7e…13953, '
                 'configa4b5ef33…607038 và file submission.parquet. Gateway thành công chưa phải điểm Public. '
                 'Sau đó tự chọn Submit to Competition, dùng submission.parquet của đúng saved version; description để trống. '
                 'Đừng chọn file JSON. Giữ bản adaptive0.02128 để đối chiếu; chưa đổi final selection. '
                 'Không train lại hoặc thay tham số. Sai/thiếu artifact thì dừng, không dùng model đầu tiên hoặc fallback về PID/default.')])


if __name__=='__main__':
    path=ROOT/'notebooks/mlp/17_submit_adaptive_zone_mlp.ipynb'
    path.write_text(json.dumps(build_notebook(),ensure_ascii=False,indent=1)+'\n')
    print(path)
