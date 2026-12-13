#!/usr/bin/env python3
"""Build the next Kaggle candidate from notebook 23 and causal phase learning."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'experiments/evidence/submission24-phase-load-20261211'
PARENT = ROOT / 'notebooks/thermal_control/23_candidate_startup_load.ipynb'
TARGET = ROOT / 'notebooks/thermal_control/24_candidate_phase_load.ipynb'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    notebook = deepcopy(json.loads(PARENT.read_text()))
    addition = (EVIDENCE / 'phase_load_policy.py').read_text()
    source = ''.join(notebook['cells'][2]['source']) + '\n\n' + addition
    notebook['cells'][0]['source'] = [
        '# Smart Buildings: Điều khiển tải nhiệt thích nghi\n',
        '\n',
        'Bộ điều khiển học sai lệch nhiệt độ theo từng mốc 5 phút trong giai đoạn '
        'chuẩn bị và đầu buổi, từ các lần vận hành trước. Ước lượng được giảm '
        'trọng số khi dữ liệu biến động.\n',
        '\n',
        'Gắn **Smart Buildings Competition**, dùng **CPU / Internet Off**, '
        'rồi **Save Version → Save & Run All → Submit to Competition**. '
        'Không cần Output hoặc model từ notebook khác.\n',
        '\n',
        'Đây là ứng viên tiếp theo sau notebook 23. Điểm Kaggle và mục tiêu '
        '**< 0,0095** chỉ được xác nhận sau khi chấm.\n',
    ]
    notebook['cells'][0]['id'] = 'phase-load-instructions'
    notebook['cells'][2]['source'] = source.splitlines(keepends=True)
    notebook['cells'][2]['id'] = 'phase-load-controller'
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
            compile(''.join(cell['source']), cell['id'], 'exec')
    TARGET.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')
    manifest = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        notebook=str(TARGET.relative_to(ROOT)), notebook_sha256=sha(TARGET),
        controller_sha256=hashlib.sha256(source.encode()).hexdigest(),
        sources={str(path.relative_to(ROOT)): sha(path) for path in
                 (PARENT, EVIDENCE / 'phase_load_policy.py', Path(__file__))},
        change='Phase-matched signed load calibration during preparation and opening calls 3..36, '
               'using delayed actual-command forecasts, separate absence histories and robust shrinkage.',
        public_score_verified=False, kaggle_submission_performed=False,
        full_panel_run=False,
        scope='User requested one best-effort next notebook, without extensive local sweeps or testing. '
              'Local forecast or runtime checks cannot establish a Kaggle score.')
    (EVIDENCE / 'build-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(TARGET)


if __name__ == '__main__':
    build()
