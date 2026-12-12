"""Keep extra heating capacity if the environment requests the boundary observation."""
import json, ast
from pathlib import Path
D=Path(__file__).resolve().parent
cells=json.loads((D/'air/cells.json').read_text())
def swap(key,old,new):
    assert cells[key].count(old)==1
    cells[key]=cells[key].replace(old,new)
swap('water','''        if self.water_steps == 8640:
            # Coil dùng nước hiện có. Sau lần lấy nhiệt cuối, bình không cần nạp lại.
            return 310.0
''','')
swap('water','''        self.water_limits.append(290.0 + max(economic, reserve))''','''        # Cuối kỳ 30 ngày, vẫn giữ dự phòng nếu tải sưởi đang cao.
        # Nếu môi trường yêu cầu thêm một lệnh tại biên, dùng phần nhiệt còn lại.
        if self.water_steps == 30 * 288:
            return min(target, max(310.0, 290.0 + reserve))
        if self.water_steps == 30 * 288 + 1:
            return 310.0
        self.water_limits.append(290.0 + max(economic, reserve))''')
swap('water','int(round(self.opening_phase * 12))','round(self.opening_phase * 12)')
swap('building','from __future__ import annotations\nfrom collections', 'from __future__ import annotations\n\nimport re\nfrom collections')
swap('building','from typing import Any\nimport re','from typing import Any')
for k in ('load','opening'):
    cells[k]=cells[k].replace('\n\n    pass','')
for k in cells:ast.parse(cells[k])
out=D/'final'
out.mkdir(exist_ok=True)
s='\n\n'.join(cells.values())+'\n'
p=out/'controller.py'
if p.exists():assert p.read_text()==s
else:p.write_text(s)
(out/'cells.json').write_text(json.dumps(cells,ensure_ascii=False))
