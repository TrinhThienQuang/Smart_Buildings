"""Format notebook24 for reading; leave executable statements unchanged."""
import ast
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import re
import tokenize

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'notebooks/thermal_control/24_submit_adaptive_opening.ipynb'
EVIDENCE = ROOT / 'experiments/evidence/notebook24-editorial-20261211'


def sha(data):
    return hashlib.sha256(data).hexdigest()


class WithoutDocumentation(ast.NodeTransformer):
    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        return self.generic_visit(node)


def executable_ast(notebook):
    statements = []
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            statements.extend(ast.parse(''.join(cell['source'])).body)
    tree = ast.Module(body=statements, type_ignores=[])
    return ast.dump(WithoutDocumentation().visit(tree), include_attributes=False)


def controller_source(notebook):
    cells = [cell for cell in notebook['cells']
             if cell['cell_type'] == 'code' and 'controller' in cell.get('metadata', {}).get('tags', [])]
    if cells:
        return '\n\n'.join(''.join(cell['source']) for cell in cells)
    return ''.join(notebook['cells'][2]['source'])


def edit_documentation(source):
    comments = {
        '# Chuẩn bị nhiệt độ và khoảng mục tiêu.': '# Dải nhiệt độ và giai đoạn chuẩn bị.',
        '# Tổng hợp sai lệch và điều khiển PID.': '# Hệ số PID và giới hạn tích phân.',
        '# Áp suất gió khi sưởi và làm mát.': '# Áp suất quạt cho hai chế độ sưởi, làm mát.',
        '# Gió ngoài và van VAV.': '# Gió ngoài, độ mở van gió và van sưởi.',
        '# Điều chỉnh nước nóng.': '# Thông số cấp nước nóng.',
        '# Giữ độ lệch setpoint riêng của từng phòng.': '# Setpoint của từng phòng có thể lệch so với dải chung.',
        '# Van gió và sưởi bù.': '# Phân phối gió và sưởi bù tại VAV.',
        '# Làm mượt lệnh để giảm dao động.': '# Lọc lệnh và giới hạn mức thay đổi giữa hai bước.',
        '# Giữ áp suất thấp khi sưởi để hạn chế gió lạnh vào phòng.': '# Khi sưởi, hạn chế áp suất để tránh đưa thêm gió lạnh vào phòng.',
        '# Tính lại nhiệt độ gió hồi sau khi chọn lưu lượng.': '# Nhiệt độ gió hồi phụ thuộc phân bố lưu lượng vừa chọn.',
        '# Tận dụng gió ngoài để làm mát, giữ tỷ lệ tuần hoàn tối đa 70%.': '# Dùng gió ngoài khi đủ lạnh; tỷ lệ tuần hoàn không vượt 70%.',
        '# Giới hạn lưu lượng khi coil đã hết công suất sưởi.': '# Tăng gió quá mức công suất coil sẽ làm giảm nhiệt cấp vào phòng.',
        '# Chỉ sưởi bù khi nhiệt độ thấp hơn giới hạn.': '# Chỉ cấp nhiệt qua coil khi cần bù phần thiếu so với cận dưới.',
        '# Giữ thứ tự tính tổng theo từng hàng.': '# Tính gió hồi theo từng phương án lưu lượng.',
        '# Nới khoảng nhiệt ngoài giờ, giữ độ lệch của từng phòng.': '# Ngoài giờ, mở rộng dải nhiệt từ setpoint riêng của phòng.',
        '# Lớp cha đã cộng biên 0,25 K.': '# Bù lại biên 0,25 K đã được cộng ở lớp cha.',
        '# Chỉ tích nhiệt khi đang cần sưởi.': '# Chỉ nâng mức tích nhiệt nếu đang có nhu cầu sưởi.',
        '# Q = Kv * sqrt(dP): tăng độ mở van để giảm áp suất bơm.': '# Theo Q = Kv * sqrt(dP), có thể mở van thêm và giảm áp suất bơm.',
        '# Lưu đúng lệnh đã gửi cho hệ thống.': '# Mô hình nhiệt phải cập nhật bằng lệnh thực tế đã gửi.',
        '# Giữ quỹ đạo làm mát theo từng phòng trong lúc chuẩn bị.': '# Trong giai đoạn chuẩn bị, mỗi phòng có một quỹ đạo nhiệt độ riêng.',
        '# Biên an toàn ngoài giờ: 0,1 K.': '# Phần phân phối tải phía dưới sẽ trừ biên ngoài giờ 0,1 K.',
        '# Giữ độ lệch setpoint của từng phòng khi chuyển sang chế độ vắng.': '# Chuyển sang dải nhiệt khi vắng, có tính đến offset setpoint từng phòng.',
        '# Lấy độ lệch từ setpoint ngoài giờ nếu chưa có dữ liệu giờ làm việc.': '# Nếu chưa có dải giờ làm việc, ước lượng offset từ dải ngoài giờ.',
        '# Kết thúc tại mức nhiệt mà bộ phân phối yêu cầu.': '# Điểm cuối của quỹ đạo là nhiệt độ đích trước khi phân phối tải.',
        '# Dùng COP = 3 để ước lượng điện làm mát.': '# Chi phí làm mát trong bước chọn lệnh dùng COP xấp xỉ bằng 3.',
        '# Thử 200 Pa và hai mức lưu lượng trung gian.': '# So sánh áp suất tối thiểu 200 Pa với hai mức trung gian.',
        '# Dùng float32 khi so sánh nhánh cây, giống sklearn.': '# So sánh ngưỡng cây bằng float32, cùng kiểu dữ liệu khi huấn luyện.',
        '# Đạt nhiệt độ đích khi mở cửa, giữ biên ngoài giờ 0,1 K.': '# Quỹ đạo kết thúc tại giờ hoạt động, có bù biên ngoài giờ 0,1 K.',
        '# Bù lại biên 0,1 K khi đang ở chế độ vắng.': '# Bù biên 0,1 K mà bước phân phối tải áp dụng cho chế độ vắng.',
        "# The room sensor reports the previous interval's start.": '# Ghép dự báo với phản hồi nhiệt độ sau hai lần gọi điều khiển.',
        "# The first two calls retain notebook 23's opening correction.": '# Hai bước đầu giờ dùng phần bù của lớp điều khiển bên dưới.',
        '# Shrink noisy estimates and keep a substantial zero prior.': '# Giảm mức bù khi các mẫu phân tán hoặc lịch sử còn ngắn.',
        '# No per-building parameters or offline labels are required.': '',
        "# 0.25K is the original controller's occupied safety margin. Limit the": '# Dự trữ lạnh bổ sung 0,25 K ở hai bước chuẩn bị cuối khi chưa đủ mẫu đầu giờ.',
        '# reserve to the final two preparation calls and the first openings.': '',
        '# Two extra calls allow for the delayed occupancy/temperature signals.': '# Chừa thêm hai bước để tính đến độ trễ của tín hiệu.',
    }
    lines = source.splitlines(keepends=True)
    for token in reversed(list(tokenize.generate_tokens(io.StringIO(source).readline))):
        if token.type == tokenize.COMMENT and token.string in comments:
            row, start = token.start
            end = token.end[1]
            lines[row-1] = lines[row-1][:start]+comments[token.string]+lines[row-1][end:]
    source = ''.join(lines)
    tree = ast.parse(source)
    docs = {
        'Điều khiển HVAC theo nhiệt độ và dữ liệu vận hành.': 'Điều khiển AHU và VAV từ nhiệt độ phòng và trạng thái sử dụng.',
        'Các tham số của bộ điều khiển.': 'Tham số điều khiển nhiệt độ, quạt và nước nóng.',
        'Điều khiển AHU và VAV theo trạng thái các phòng.': 'Lớp điều khiển nền cho các nhóm AHU và VAV.',
        'Giới hạn tìm kiếm: tên tham số, cận dưới, cận trên.': 'Cận dưới và cận trên của từng tham số.',
        'Đặc trưng từ 289 quan sát và 288 lệnh gần nhất.': 'Đặc trưng hồi nhiệt từ 24 giờ quan sát và lệnh điều khiển.',
        'Đánh số vùng liên thông bốn hướng theo thứ tự quét.': 'Đánh số vùng liên thông theo lân cận bốn hướng.',
        'Giữ giới hạn làm mát khi số người tạm thời bằng 0.': 'Giữ dải làm mát đầu buổi khi cảm biến chưa ghi nhận người.',
        'Kết hợp bù tải và bảo vệ nhiệt độ đầu giờ.': 'Ghép phần bù tải với giới hạn sưởi và làm mát đầu giờ.',
        'Bù tải, bảo vệ lúc chưa có lịch sử và học thời điểm có người.': 'Kết hợp bù tải, dự trữ lạnh và thời điểm bắt đầu có người.',
        'Bootstrap opening protection before phase-matched load samples exist.': 'Dự trữ lạnh cho những lần mở cửa chưa đủ dữ liệu.',
    }
    edits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            old = node.value.value
            new = docs.get(old)
            if old.startswith('Bù tải theo giai đoạn, học từ cảm biến'):
                new = ('Bù tải theo giai đoạn chuẩn bị và đầu giờ.\n\n'
                       'Phản hồi nhiệt độ đến sau hai bước được đối chiếu với dự báo\n'
                       'từ lệnh thực tế đã gửi. Phần bù được tách khỏi dự báo gốc.')
            if old.startswith('Stop startup protection after repeated absence'):
                new = ('Học thời điểm bắt đầu có người từ các buổi trước.\n\n'
                       'Nếu đã quá khoảng chờ mà cảm biến vẫn báo trống,\n'
                       'kết thúc phần bảo vệ đầu giờ.')
            if new is not None:
                indent = ' '*node.col_offset
                replacement = indent+'"""'+new.replace('\n', '\n'+indent)+'"""\n'
                edits.append((node.lineno-1, node.end_lineno, replacement))
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ('FROZEN_CONFIG', 'FROZEN_OPTIONS'):
                values = ast.literal_eval(node.value)
                replacement = name+' = {\n'+''.join(f'    {key!r}: {value!r},\n' for key,value in values.items())+'}\n'
                edits.append((node.lineno-1, node.end_lineno, replacement))
    lines = source.splitlines(keepends=True)
    for start, end, replacement in sorted(edits, reverse=True):
        lines[start:end] = [replacement]
    return ''.join(lines)


def md(identifier, text):
    return dict(cell_type='markdown', id=identifier, metadata={}, source=text.strip().splitlines(keepends=True))


def code(identifier, source, controller=False, folded=False):
    metadata = {'tags': ['controller']} if controller else {}
    if folded:
        metadata.update(collapsed=True, jupyter={'source_hidden': True})
    return dict(cell_type='code', id=identifier, metadata=metadata, execution_count=None,
                outputs=[], source=source.strip('\n').splitlines(keepends=True))


def present(original):
    result = deepcopy(original)
    source = edit_documentation(controller_source(original))
    nodes = ast.parse(source).body
    lines = source.splitlines(keepends=True)

    def start_of(name):
        index = next(i for i,node in enumerate(nodes) if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name == name)
        start = index
        while start and (isinstance(nodes[start-1],(ast.Import,ast.ImportFrom))
                         or isinstance(nodes[start-1],ast.Expr) and isinstance(nodes[start-1].value,ast.Constant)
                         and isinstance(nodes[start-1].value.value,str)):
            start -= 1
        return nodes[start].lineno-1

    assignments = {node.targets[0].id:node for node in nodes if isinstance(node,ast.Assign)
                   and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)}
    thermal, vacancy = start_of('ThermalLoadPolicy'), start_of('VacancyAwareThermalPolicy')
    recovery, startup = start_of('recovery_features'), start_of('StartupCoolingGuardPolicy')
    parameters = assignments['FROZEN_CONFIG'].lineno-1
    model = assignments['RECOVERY_MODEL'].lineno-1
    after_model = assignments['RECOVERY_MODEL'].end_lineno
    reserve = start_of('OpeningReservePolicy')

    def block(a,b):
        return ''.join(lines[a:b])

    # Every annotated definition belongs to the first controller cell, which
    # retains the original future import. Later cells contain no annotations.
    assert not any(getattr(node,'lineno',0)>thermal and (
        isinstance(node,ast.AnnAssign) or isinstance(node,ast.arg) and node.annotation is not None
        or isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.returns is not None)
        for node in ast.walk(ast.parse(source)))
    intro = '''# Điều khiển HVAC thích nghi cho tòa nhà

Bộ điều khiển nhận nhiệt độ phòng, trạng thái thiết bị và số người từ môi trường
Smart Buildings. Từ các quan sát này, mô hình nhiệt được cập nhật để chọn lệnh
cho AHU, van gió và hệ thống nước nóng.

Trước giờ hoạt động, nhiệt độ được đưa dần về dải làm việc. Phản hồi từ các
buổi trước được dùng để bù sai lệch tải và điều chỉnh khoảng chờ có người đầu
buổi. Các tham số cần cho suy luận được lưu sẵn trong notebook.

**Nội dung**

1. [Thiết lập môi trường](#moi-truong)
2. [Cấu hình và lớp điều khiển cơ sở](#dieu-khien-co-so)
3. [Mô hình nhiệt và phân phối tải](#mo-hinh-nhiet)
4. [Lịch vận hành và điều chỉnh năng lượng](#lich-van-hanh)
5. [Dự báo phục hồi nhiệt độ](#phuc-hoi-nhiet)
6. [Bảo vệ đầu giờ và tham số](#bao-ve-dau-gio)
7. [Bù sai lệch từ phản hồi cảm biến](#bu-sai-lech)
8. [Dự trữ lạnh và thời điểm có người](#thoi-diem-co-nguoi)
9. [Kết nối bộ chấm](#bo-cham)
'''
    result['cells'] = [md('overview',intro),
        md('environment-heading','''<a id="moi-truong"></a>
## 1. Thiết lập môi trường

Giới hạn số luồng của thư viện tính toán để thời gian xử lý giữa các bước ổn định.'''),
        code('environment',''.join(original['cells'][1]['source'])),
        md('base-heading','''<a id="dieu-khien-co-so"></a>
## 2. Cấu hình và lớp điều khiển cơ sở

Phần này đọc cấu trúc tòa nhà, ghép các phòng với AHU và quy đổi lệnh về miền
giá trị mà môi trường yêu cầu. Các lớp phía sau kế thừa phần xử lý chung này.'''),
        code('base-controller',block(0,thermal),True),
        md('thermal-heading','''<a id="mo-hinh-nhiet"></a>
## 3. Mô hình nhiệt và phân phối tải

Mô hình dùng biến thiên nhiệt độ và biến thiên nhiệt cấp để ước lượng đáp ứng
của từng phòng. Dữ liệu cảm biến được ghép với lệnh cũ theo đúng độ trễ.

Với mỗi AHU, bộ phân phối so sánh các phương án nhiệt độ gió cấp, tính lưu lượng
và mức sưởi bù, rồi chọn theo sai lệch nhiệt độ cùng chi phí năng lượng xấp xỉ.'''),
        code('thermal-allocation',block(thermal,vacancy),True),
        md('schedule-heading','''<a id="lich-van-hanh"></a>
## 4. Lịch vận hành và điều chỉnh năng lượng

Dải nhiệt được nới khi tòa nhà vắng người. Giai đoạn chuẩn bị sử dụng quỹ đạo
nhiệt độ theo phòng; biên an toàn, áp suất quạt và áp suất bơm được điều chỉnh
theo nhu cầu thực tế.'''),
        code('schedule-energy',block(vacancy,recovery),True),
        md('recovery-heading','''<a id="phuc-hoi-nhiet"></a>
## 5. Dự báo phục hồi nhiệt độ

Lịch sử nhiệt độ, lệnh điều khiển và đặc trưng mặt bằng được dùng để chọn những
phòng cần hồi nhiệt sớm sau thời gian vắng dài. Mô hình cây trả về mức thiếu
nhiệt ước lượng của từng phòng.'''),
        code('recovery-controller',block(recovery,startup),True),
        md('startup-heading','''<a id="bao-ve-dau-gio"></a>
## 6. Bảo vệ đầu giờ và tham số

Số người ở đầu buổi có thể chưa xuất hiện ngay trên cảm biến. Trong khoảng
chờ, bộ điều khiển duy trì giới hạn làm mát thay vì chuyển ngay sang chế độ vắng.'''),
        code('startup-cooling',block(startup,parameters),True),
        md('parameters-heading','''### Cấu hình sử dụng

Các hệ số dưới đây được dùng trực tiếp khi tạo controller. Khối tham số cây
được thu gọn vì chủ yếu chứa dữ liệu số; có thể mở ô để xem đầy đủ.'''),
        code('controller-parameters',block(parameters,model),True),
        code('recovery-model-data',block(model,after_model),True,True),
        md('calibration-heading','''<a id="bu-sai-lech"></a>
## 7. Bù sai lệch từ phản hồi cảm biến

Sai số dự báo được đối chiếu khi nhiệt độ tương ứng đã đến sau hai lần gọi.
Các mẫu được lưu theo giai đoạn chuẩn bị và đầu giờ. Mức bù lấy từ trung vị
lịch sử, có giảm trọng số khi các mẫu phân tán hoặc số mẫu còn ít.'''),
        code('phase-calibration',block(after_model,reserve),True),
        md('attendance-heading','''<a id="thoi-diem-co-nguoi"></a>
## 8. Dự trữ lạnh và thời điểm có người

Khi chưa đủ mẫu đầu giờ, hệ thống có thể bổ sung dự trữ lạnh ở hai bước chuẩn
bị cuối. Sau khi đã quan sát đủ các buổi có người, khoảng bảo vệ được xác định
từ thời điểm xuất hiện người đầu tiên của những buổi gần nhất.

Các thành phần được ghép qua kế thừa. Hàm `make_policy` cuối phần này tạo
controller được dùng khi chạy notebook.'''),
        code('adaptive-opening',block(reserve,len(lines)),True),
        md('server-heading','''<a id="bo-cham"></a>
## 9. Kết nối bộ chấm

Trên Kaggle, gắn dữ liệu **Smart Buildings Competition**, chọn **CPU** và tắt
Internet. Chạy các ô từ trên xuống, sau đó lưu phiên bản bằng
**Save Version → Save & Run All** để nộp.

Lớp `TransferPolicy` nhận metadata, tạo controller và chuyển lệnh về bộ chấm.'''),
        code('competition-server',''.join(original['cells'][-1]['source']))]
    result['metadata']['submission24_presentation'] = 'teacher-review-20261211'
    assert executable_ast(original) == executable_ast(result)
    assert len({cell['id'] for cell in result['cells']}) == len(result['cells'])
    for cell in result['cells']:
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),cell['id'],'exec',dont_inherit=True)
    anchors = set(re.findall(r'<a id="([^"]+)"', '\n'.join(''.join(c['source']) for c in result['cells'] if c['cell_type']=='markdown')))
    assert set(re.findall(r'\]\(#([^)]+)\)',intro)) <= anchors
    return result


def main():
    EVIDENCE.mkdir(exist_ok=True)
    backup = EVIDENCE/'original.ipynb'
    if not backup.exists():
        backup.write_bytes(TARGET.read_bytes())
    original = json.loads(backup.read_text())
    current = json.loads(TARGET.read_text())
    assert executable_ast(current) == executable_ast(original), 'Current logic differs from the archived version'
    styled = present(original)
    TARGET.write_text(json.dumps(styled,ensure_ascii=False,indent=1)+'\n')
    receipt = dict(original_notebook_sha256=sha(backup.read_bytes()),
                   styled_notebook_sha256=sha(TARGET.read_bytes()),
                   executable_ast_sha256=sha(executable_ast(styled).encode()),
                   executable_ast_equal=True,cell_count=len(styled['cells']),
                   controller_cells=sum(c['cell_type']=='code' and 'controller' in c['metadata'].get('tags',[]) for c in styled['cells']),
                   changes=['Vietnamese introduction, section descriptions and clickable contents',
                            'Controller split into sequential cells; model data folded',
                            'Comments and documentation rewritten; two configuration dictionaries wrapped'],
                   unchanged=['Executable statement order','All function/class/variable names',
                              'Every non-documentation string and numeric constant',
                              'Frozen config, options and recovery model values','Runtime setup and Kaggle gateway'],
                   runtime_effect='Documentation and presentation only; no __doc__ introspection exists in controller.')
    (EVIDENCE/'revision.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    main()
