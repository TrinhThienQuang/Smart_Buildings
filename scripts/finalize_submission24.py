"""Package the selected, measured controller in the readable submission notebook."""
import ast
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from present_submission24 import controller_source, WithoutDocumentation, code, md

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT/'notebooks/thermal_control/24_submit_adaptive_opening.ipynb'
SELECTED = ROOT/'experiments/evidence/v108-combined-allocation-20261211/controller-combined.py'
PANEL = ROOT/'experiments/evidence/v111-measured-panel-20261211/assessment.json'
OUT = ROOT/'experiments/evidence/notebook24-handoff-20261211'
SELECTED_SHA256 = '1d2f2c2f3913db31b504b3eb317b7b5318d2e07d0a7173a4a7a2493db55252cc'
PREVIOUS_SHA256 = 'c4cd9bc4d3562c0f15e6347c796bca86f48026bb478e6ea7937962ec12bb7081'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic_ast(source):
    return ast.dump(WithoutDocumentation().visit(ast.parse(source)), include_attributes=False)


def main():
    assert sha(SELECTED) == SELECTED_SHA256
    panel = json.loads(PANEL.read_text())
    assert panel['complete'] and panel['actual_months'] == 10 and not panel['uses_proxy_scores']
    assert panel['controller_sha256'] == SELECTED_SHA256
    OUT.mkdir(exist_ok=True)
    backup = OUT/'previous24.ipynb'
    if not backup.exists():
        assert sha(TARGET) == PREVIOUS_SHA256
        backup.write_bytes(TARGET.read_bytes())
    assert sha(backup) == PREVIOUS_SHA256
    previous = json.loads(backup.read_text())
    notebook = deepcopy(previous)

    # Use the tested cooling curve in both places; retain the one-hour heating ramp.
    ratio = 'float(np.clip(self.remaining_hours/duration,0.,1.))'
    changed = 0
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        changed += source.count(ratio)
        cell['source'] = source.replace(ratio, '('+ratio+'**0.5)').splitlines(keepends=True)
    assert changed == 2

    selected = SELECTED.read_text()
    alias = next(n for n in ast.parse(selected).body
                 if isinstance(n, ast.Assign) and len(n.targets) == 1
                 and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id == '_legacy_heating_allocation')
    allocation = ''.join(selected.splitlines(keepends=True)[alias.lineno-1:])
    allocation = allocation.replace(
        '# Identical targets or zero heating request cannot benefit from this change.',
        '# Chỉ thêm phương án khi có nhu cầu sưởi và đích nhiệt của các phòng khác nhau.')

    old_server_index = next(i for i,c in enumerate(notebook['cells']) if c['id'] == 'server-heading')
    notebook['cells'][old_server_index:old_server_index] = [
        md('zonal-allocation-heading', '''<a id="luu-luong-suoi"></a>
## 9. Chọn lưu lượng sưởi theo phòng

Khi các phòng có nhiệt độ đích khác nhau, lưu lượng tối thiểu được tính thêm
theo đích riêng của từng phòng. Cách tính này tránh cấp dư gió cho phòng có
đích thấp hơn, đồng thời vẫn giữ các giới hạn áp suất, lưu lượng và nhiệt độ
gió thổi vào phòng.

Bộ điều khiển giữ cả phương án ban đầu và phương án theo từng phòng, tính
lại đáp ứng nhiệt cùng chi phí năng lượng của hai phương án rồi chọn mức
chi phí thấp hơn. Phần ghép dưới đây áp dụng lựa chọn đó cho lớp phân phối tải.'''),
        code('zonal-heating-allocation', allocation, controller=True),
    ]
    for cell in notebook['cells']:
        if cell['cell_type'] != 'markdown':
            continue
        source = ''.join(cell['source'])
        if cell['id'] == 'overview':
            source = source.replace(
                '9. [Kết nối bộ chấm](#bo-cham)',
                '9. [Chọn lưu lượng sưởi theo phòng](#luu-luong-suoi)\n'
                '10. [Kết nối bộ chấm](#bo-cham)')
        elif cell['id'] == 'schedule-heading':
            source += ('\nQuỹ đạo làm mát dồn nhiều hơn về cuối giai đoạn chuẩn bị để hạn chế\n'
                       'thời gian giữ phòng ở nhiệt độ thấp trước giờ sử dụng.\n')
        elif cell['id'] == 'server-heading':
            source = source.replace('## 9. Kết nối bộ chấm', '## 10. Kết nối bộ chấm')
        cell['source'] = source.splitlines(keepends=True)

    final_source = controller_source(notebook)
    # Presentation may differ. Every executable statement must match the measured source.
    assert semantic_ast(final_source) == semantic_ast(selected)
    assert len({c['id'] for c in notebook['cells']}) == len(notebook['cells'])
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            cell['outputs'] = []
            cell['execution_count'] = None
            compile(''.join(cell['source']), cell['id'], 'exec', dont_inherit=True)
    anchors = set(re.findall(r'<a id="([^"]+)"', '\n'.join(
        ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'markdown')))
    assert set(re.findall(r'\]\(#([^)]+)\)', ''.join(notebook['cells'][0]['source']))) <= anchors
    assert notebook['cells'][-1]['source'] == previous['cells'][-1]['source']
    assert notebook['cells'][2]['source'] == previous['cells'][2]['source']
    notebook['metadata']['submission24_build'] = dict(
        revision='final-20261211', measured_controller_sha256=SELECTED_SHA256,
        actual_development_months=10)
    TARGET.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n')
    (OUT/'final_controller.py').write_text(final_source)
    manifest = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        notebook=str(TARGET.relative_to(ROOT)), notebook_sha256=sha(TARGET),
        selected_controller=str(SELECTED.relative_to(ROOT)), selected_controller_sha256=SELECTED_SHA256,
        packaged_controller_sha256=sha(OUT/'final_controller.py'),
        executable_controller_ast_equal=True,
        executable_controller_ast_sha256=hashlib.sha256(semantic_ast(final_source).encode()).hexdigest(),
        previous_notebook_sha256=sha(backup), panel_sha256=sha(PANEL),
        cells=len(notebook['cells']),
        setup_and_kaggle_gateway_unchanged=True,
        projections=dict(direct=panel['direct_projection'], history_adjusted=panel['historical_adjusted_projection']),
        public_score_verified=False, kaggle_submission_performed=False,
        selection='User explicitly requested the best measured version now, accepted a rough forecast around0.0095 and stopped further optimization. Package exactly V108, excluding all rejected later experiments.',
        build_script_sha256=sha(Path(__file__)))
    (OUT/'build-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
