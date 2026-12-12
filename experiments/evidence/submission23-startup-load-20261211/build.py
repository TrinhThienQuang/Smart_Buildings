"""Package the user-requested candidate as one standalone Kaggle notebook."""
from pathlib import Path
import json,hashlib,ast,datetime
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent
V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211';V94=R/'experiments/evidence/v94-causal-opening-load-20261211';V91=R/'experiments/evidence/v91-observed-presence-heating-20261211'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
base=V78/'runtime-portability/standalone_core.py'
for name,digest in json.loads((V78/'runtime-portability/source-manifest.json').read_text()).items():assert sha(Path(name))==digest,name
source=base.read_text()
for path in [V94/'policy.py',V91/'policy.py']:
 text=path.read_text().replace('from startup_cooling_guard_policy import StartupCoolingGuardPolicy\n','')
 source+='\n'+text
source+='''
class SubmissionThermalPolicy(ObservedPresenceHeatingPolicy, CausalOpeningLoadPolicy):
    """Combine causal load calibration and observed-presence startup protection."""
    pass

CANDIDATE_TAG = 'startup_load_v1_20261211'

def make_policy(metadata, action_spec=None, **overrides):
    return SubmissionThermalPolicy(metadata, action_spec, FROZEN_CONFIG,
        recovery_model=RECOVERY_MODEL, **dict(FROZEN_OPTIONS, **overrides))
'''
compile(source,'candidate_controller.py','exec')
imports=[]
for node in ast.walk(ast.parse(source)):
 if isinstance(node,ast.Import):imports.extend(n.name for n in node.names)
 elif isinstance(node,ast.ImportFrom):imports.append(node.module)
assert set(imports)<={'__future__','numpy','collections','dataclasses','typing','math','json','pathlib','re'},imports
setup='''import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[variable] = '1'
'''
gateway='''from pathlib import Path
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
'''
compile(gateway,'candidate_gateway.py','exec')
intro='''# 23 — Ứng viên Smart Buildings để nộp Kaggle

Notebook chứa sẵn toàn bộ controller và model nhỏ, không cần train hay gắn Output của notebook khác.

1. Import file này vào notebook Kaggle của cuộc thi Smart Buildings.
2. Gắn dữ liệu cuộc thi, chọn **CPU / Accelerator: None**, **Internet: Off**.
3. **Save Version → Save & Run All**, rồi tự chọn **Submit to Competition**.

Bản này ghép controller phục hồi nhiệt tốt nhất hiện có với bù sai số tải đầu giờ và bảo vệ sưởi trong lúc tín hiệu hiện diện còn trễ. Mọi cập nhật online dùng metadata, quan sát hiện tại và lịch sử đã nhận được.

**Trạng thái:** ứng viên để chấm tiếp, mục tiêu gần **0,0095**. Điểm Kaggle chưa được xác nhận; tổ hợp này chưa chạy lại toàn bộ panel. Các phép thử trước chỉ là bằng chứng tương đối, không phải điểm của tổ hợp mới.
'''
def cell(kind,identifier,text):
 result=dict(cell_type=kind,id=identifier,metadata={},source=text.splitlines(keepends=True))
 if kind=='code':result.update(execution_count=None,outputs=[])
 return result
notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),cells=[cell('markdown','candidate-intro',intro),cell('code','runtime-setup',setup),cell('code','standalone-controller',source),cell('code','competition-server',gateway)])
target=R/'notebooks/23_candidate_startup_load.ipynb';assert not target.exists()
target.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
(D/'candidate_controller.py').write_text(source);(D/'candidate_gateway.py').write_text(gateway)
manifest=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),notebook=str(target),notebook_sha256=sha(target),controller_sha256=sha(D/'candidate_controller.py'),gateway_sha256=sha(D/'candidate_gateway.py'),sources={str(p):sha(p) for p in [base,V94/'policy.py',V91/'policy.py',Path(__file__)]},selection='User requested one approximate candidate now, relaxed further extensive local testing, and will submit manually. Combine fully exercised V78 base, V94 opening correction, and V91 observed-presence heating guard. Separate component results are not added or claimed as the combined score.',combined_fullpanel_tested=False,public_score_verified=False,kaggle_submission_performed=False)
(D/'build-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(target);print('notebook bytes',target.stat().st_size)
