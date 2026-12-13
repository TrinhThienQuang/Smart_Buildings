"""Build the notebook directly from the cells used for the local simulations."""
from pathlib import Path
from copy import deepcopy
import hashlib, json, re, sys
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
parent=ROOT/'notebooks/thermal_control/24_submit_adaptive_opening.ipynb'
dest=ROOT/'notebooks/thermal_control/25_submit_thermal_control.ipynb'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(parent)=='4ee9235a59b3c7ad24755da1723d967ab1527b0c7ccd72ea3d9fead698ea7874'
source=json.loads(parent.read_text())
work=D/sys.argv[1]
parts=json.loads((work/'cells.json').read_text())
assert '\n\n'.join(parts.values())+'\n'==(work/'controller.py').read_text()
nb=deepcopy(source)
nb['metadata']={k:nb['metadata'][k] for k in ('kernelspec','language_info')}
nb['cells']=[]
def md(key,s):
    nb['cells'].append(dict(cell_type='markdown',metadata={},id=key,source=s.strip().splitlines(keepends=True)))
def code(key):
    meta={'tags':['controller']}
    if key=='recovery-model-data':meta.update(collapsed=True,jupyter={'source_hidden':True})
    nb['cells'].append(dict(cell_type='code',execution_count=None,outputs=[],id=key,metadata=meta,source=parts[key].splitlines(keepends=True)))
titles=[
 ('du-lieu','Dữ liệu đầu vào và thiết bị'),
 ('du-bao','Dự báo nhiệt độ phòng'),
 ('phan-phoi','Phân phối gió và sưởi bù'),
 ('nuoc-nong','Nhiệt độ nước và áp suất bơm'),
 ('lich','Lịch sử dụng tòa nhà'),
 ('bien','Biên nhiệt độ và tốc độ sưởi'),
 ('mat-bang','Phục hồi nhiệt sau kỳ nghỉ'),
 ('dau-gio','Tín hiệu đầu giờ'),
 ('bu-tai','Bù sai số theo từng giai đoạn'),
 ('cau-hinh','Tham số và khởi tạo'),
 ('kaggle','Kết nối bộ chấm Kaggle')]
def section(i,s):
    key,title=titles[i-1]
    md(key,f'<a id="{key}"></a>\n## {i}. {title}\n\n'+s.strip())
intro='''# Điều khiển nhiệt độ và năng lượng trong tòa nhà

Cứ 5 phút, bộ điều khiển chọn lượng gió và nhiệt cấp cho từng phòng. Một cụm xử lý
không khí (AHU) phục vụ nhiều phòng nên các phòng dùng chung nhiệt độ gió cấp
và áp suất quạt. Tại từng phòng, hộp VAV điều chỉnh độ mở van gió và lượng nước
nóng dùng để sưởi bù.

Mục tiêu là giữ các phòng có người trong dải nhiệt độ yêu cầu, đồng thời giảm
chi phí năng lượng và phát thải. Bộ điều khiển cập nhật mô hình nhiệt ngay trong
quá trình vận hành. Các ô dưới đây chạy theo thứ tự từ trên xuống.

**Nội dung**

'''
md('overview',intro+'\n'.join(f'{i}. [{t}](#{key})' for i,(key,t) in enumerate(titles,1)))
section(1,'''Từ thông tin tòa nhà, mỗi AHU được ghép với danh sách phòng và các chỉ số cảm biến tương ứng.
Nhiệt độ phòng được đổi về kelvin trước khi tính tải. Các phép tính ma trận nhỏ chạy trên một luồng.''')
nb['cells'].append(deepcopy(source['cells'][2]))
code('building')
text='''Nhiệt độ đo được có độ trễ. Lịch sử lưu hai lệnh gần nhất để ghép mỗi phép đo với
lệnh đã tác động lên phòng. Mô hình bình phương tối thiểu đệ quy cập nhật riêng
cho từng phòng, từ đó ước lượng nhiệt độ hiện tại (`now`) và nhiệt độ nếu không
cấp thêm nhiệt ở bước kế tiếp (`free`).

Cờ `comfort_mode_soon` cho biết trạng thái sau một giờ. Khi cờ này tắt trong
12 bước liên tiếp mà tòa nhà vẫn đang ở chế độ tiện nghi, bước thứ 12 kết thúc
đúng lúc chuyển sang ngoài giờ. Quạt và bơm nghỉ ở bước đó. Nếu đồng hồ bị
ngắt quãng, bộ đếm bắt đầu lại.'''
if 'fan_gap' in parts['dynamics']:
    text+='''

Khi làm mát, gió ngoài có thể mát hơn gió hồi nhưng vẫn ấm hơn nhiệt độ gió cần cấp.
Bộ điều khiển tăng lượng gió ngoài nếu điện máy nén tiết kiệm được đủ bù cho quạt thải.
Ở đây, nhiệt độ gió hồi là trung bình nhiệt độ các phòng theo lưu lượng.'''
section(2,text)
code('dynamics')
section(3,'''Với mỗi AHU, bộ điều khiển so sánh sáu mức nhiệt độ gió cấp với phương án tắt máy.
Mỗi mức được tính lại hai lần vì lưu lượng từng phòng làm thay đổi nhiệt độ gió hồi.

Nếu các phòng có ngưỡng sưởi khác nhau, bộ điều khiển tính thêm một phương án dựa
trên ngưỡng riêng của từng phòng. Hai phương án được so sánh sau khi áp dụng
giới hạn của quạt và van. Hàm chi phí ở đây là xấp xỉ dùng để chọn lệnh.''')
code('allocation')
section(4,'''Khi nhu cầu sưởi thấp, giữ nước quá nóng làm tăng nhiệt thất thoát qua vỏ bình.
Hạ nhiệt độ quá nhiều lại buộc bơm tăng lưu lượng. Hàm `_water_target` dùng
áp suất, độ mở van và nhiệt độ đo được để cân bằng hai khoản này.

- Giữ mức yêu cầu cao nhất trong 30 phút gần nhất để tránh giảm nhiệt quá sớm.
- Dành nước nóng cho buổi sáng lạnh, nhất là khi các phòng vừa trải qua một đêm không sưởi.
- Cuối kỳ mô phỏng 30 ngày, giảm lượng nước nóng cần dự trữ. Nếu áp suất bơm
  còn cao, bình vẫn giữ đủ nhiệt để đáp ứng yêu cầu sưởi ở bước chuyển tiếp.''')
code('water')
section(5,'''Giờ mở cửa được suy ra từ tín hiệu lịch. Trước giờ làm việc, phòng nóng được
làm mát dần, phần lớn mức giảm nhiệt nằm ở cuối giai đoạn chuẩn bị.
Khi tòa nhà báo trống nhiều lần liên tiếp, dải nhiệt được nới để giảm tải.''')
code('schedule')
section(6,'''Khi nhiệt độ đã ổn định, biên dự phòng của mỗi phòng phụ thuộc vào sai số dự báo
gần đây. Phần sưởi đầu ngày có quỹ đạo riêng để tránh giữ phòng nóng suốt đêm.''')
code('calibration')
section(7,'''Sau một kỳ nghỉ dài, các phòng sát mặt ngoài có thể mất nhiệt nhiều hơn các phòng
bên trong. Đặc trưng mặt bằng và dữ liệu vận hành 24 giờ gần nhất được đưa vào
mô hình cây để ước lượng mức thiếu nhiệt. Nhóm phòng có nguy cơ phục hồi chậm
được sưởi sớm hơn.''')
code('recovery')
section(8,'''Đầu buổi, số người quan sát được có thể vẫn bằng 0. Bộ điều khiển giữ các giới hạn
nhiệt trong khoảng chờ ngắn và lưu sai số tải của hai bước đầu để dùng cho lần sau.''')
code('opening')
section(9,'''Mỗi dự báo được đối chiếu với phản hồi sau hai lần lấy mẫu. Sai số được nhóm theo
thời điểm chuẩn bị, đầu buổi và thời gian tòa nhà vắng người. Khi các mẫu cùng nhóm
chênh nhau nhiều, mức bù được giảm. Khoảng chờ đầu buổi cũng được cập nhật theo
những lần cảm biến bắt đầu ghi nhận người.''')
code('load')
section(10,'''Các tham số vận hành và mô hình cây đã nằm trong notebook. Ô chứa các nút cây
được thu gọn để thuận tiện khi đọc. Mỗi lần gọi `make_policy` tạo một bộ điều khiển
với lịch sử riêng cho tòa nhà đang xét.''')
for key in ('parameters','recovery-model-data','policy'):code(key)
section(11,'''Gắn dữ liệu **Smart Buildings Competition**, dùng CPU và tắt Internet.
Lớp `TransferPolicy` khởi tạo bộ điều khiển từ thông tin tòa nhà và chuyển
lệnh điều khiển đến máy chủ chấm điểm.''')
nb['cells'].append(deepcopy(source['cells'][-1]))
assert len(nb['cells'])==len(set(c['id'] for c in nb['cells']))
assert ''.join(c['id'] for c in nb['cells'] if 'controller' in c['metadata'].get('tags',[]))==''.join(parts)
assert all(('#'+k+')') in ''.join(nb['cells'][0]['source']) for k,_ in titles)
ns={}
for c in nb['cells']:
    if c['cell_type']=='code':
        prog=compile(''.join(c['source']),c['id'],'exec',dont_inherit=True)
        if c['id']!='competition-server':exec(prog,ns)
assert ns['make_policy']
if '--release' in sys.argv:
    report=json.loads((work/'selection.json').read_text())
    assert report['controller_sha256']==sha(work/'controller.py') and report['n']==10 and report['gain']>0
    assert not dest.exists() or json.loads(dest.read_text())==nb
else:
    dest=work/'draft.ipynb'
dest.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
print(dest,sha(dest),len(nb['cells']))
