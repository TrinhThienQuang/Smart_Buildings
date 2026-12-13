#!/usr/bin/env python3
"""Assemble the selected candidate after the coarse physical reward experiments."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'notebooks/thermal_control/23_candidate_startup_load.ipynb'
PHASE = ROOT / 'experiments/evidence/submission24-phase-load-20261211'
RESERVE = ROOT / 'experiments/evidence/submission27-opening-reserve-20261211'
ADAPTIVE = ROOT / 'experiments/evidence/submission28-adaptive-opening-20261211'
OUT = ROOT / 'experiments/evidence/submission24-adaptive-opening-final-20261211'
TARGET = ROOT / 'notebooks/thermal_control/24_submit_adaptive_opening.ipynb'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble():
    notebook = deepcopy(read(BASE))
    sources = [PHASE / 'phase_load_policy.py', RESERVE / 'opening_reserve.py',
               ADAPTIVE / 'adaptive_opening.py']
    source = ''.join(notebook['cells'][2]['source'])
    for path in sources:
        source += '\n\n' + path.read_text()
    source += '''

class AdaptiveReserveThermalPolicy(AdaptiveOpeningPolicy, OpeningReservePolicy):
    """Bù tải, bảo vệ lúc chưa có lịch sử và học thời điểm có người."""
    pass

CANDIDATE_TAG = 'adaptive_opening_reserve_20261211'

def make_policy(metadata, action_spec=None, **overrides):
    return AdaptiveReserveThermalPolicy(metadata, action_spec, FROZEN_CONFIG,
        recovery_model=RECOVERY_MODEL, **dict(FROZEN_OPTIONS, **overrides))
'''
    compile(source, 'adaptive_opening_controller', 'exec')
    notebook['cells'][2]['source'] = source.splitlines(keepends=True)
    notebook['cells'][2]['id'] = 'adaptive-opening-controller'
    notebook['cells'][0]['source'] = [
        '# Smart Buildings: Điều khiển đầu giờ thích nghi\n',
        '\n',
        'Bộ điều khiển học thời điểm tòa nhà bắt đầu có người để kết thúc '
        'bảo vệ đầu giờ sớm khi tòa nhà vẫn trống. Trong những buổi đầu chưa '
        'có đủ lịch sử, bộ điều khiển chuẩn bị thêm một ít dự trữ lạnh. '
        'Sai lệch tải nhiệt được cập nhật từ cảm biến của các buổi trước.\n',
        '\n',
        'Gắn **Smart Buildings Competition**, chọn **CPU / Internet Off**, '
        'sau đó **Save Version → Save & Run All → Submit to Competition**. '
        'Notebook tự chứa toàn bộ controller; không cần Output từ notebook khác.\n',
        '\n',
        'Đây là ứng viên nộp tiếp sau notebook 23. Mục tiêu **< 0,0095** '
        'chỉ được xác nhận khi Kaggle chấm xong.\n',
    ]
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
            compile(''.join(cell['source']), cell['id'], 'exec')
    return notebook, sources


def build():
    # Select from complete actual feedback results, not forecast RMSE alone.
    assessment = read(OUT / 'final-assessment.json')
    assert assessment['all_cases_improve']
    cold = read(ADAPTIVE / 'screen-adaptive-building_train_1-fairbanks_1.json')
    cold_base = read(PHASE / 'screen-23-building_train_1-fairbanks_1.json')
    assert cold['steps'] == cold_base['steps'] == 8640
    assert cold['score'] < cold_base['score']
    for path in [ADAPTIVE / 'screen-adaptive-building_train_1-fairbanks_1.npz']:
        assert sha(path) == cold['raw_sha256']
    for weather, building in [('phoenix_5', 'building_train_1'),
                              ('singapore_1', 'building_train_2')]:
        report = read(RESERVE / f'screen-reserve-{building}-{weather}.json')
        assert report['steps'] == 2016
        assert sha(RESERVE / f'screen-reserve-{building}-{weather}.npz') == report['raw_sha256']
    timing = read(ADAPTIVE / 'timing-screen.json')
    assert timing['late_presence_calls'] == 0
    notebook, sources = assemble()
    source_hash = hashlib.sha256(''.join(notebook['cells'][2]['source']).encode()).hexdigest()
    assert assessment['controller_sha256'] == source_hash
    TARGET.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')
    OUT.mkdir(exist_ok=True)
    manifest = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        notebook=str(TARGET.relative_to(ROOT)), notebook_sha256=sha(TARGET),
        sources={str(path.relative_to(ROOT)): sha(path)
                 for path in [BASE, *sources, Path(__file__)]},
        selection='Complete official physical reward comparisons plus prospective '
                  'attendance timing evaluation. Exact combined-command replay is '
                  'still required before assigning component experiment scores to this notebook.',
        public_score_verified=False, kaggle_submission_performed=False,
        final_assessment_sha256=sha(OUT / 'final-assessment.json'),
        cold_gain_vs23=1.-cold['score']/cold_base['score'])
    (OUT / 'build-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(TARGET)


if __name__ == '__main__':
    build()
