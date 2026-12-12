"""Assemble the standalone controller and keep code cells in execution order."""
import ast,hashlib,json,subprocess,sys,os
from pathlib import Path
OUT=Path(__file__).resolve().parent
BASE=OUT/'balanced/controller.py'
assert hashlib.sha256(BASE.read_bytes()).hexdigest()=='3646410f25d3fcc4d53f3de2bd570ef18bc39fce1570ac64d58a573c81d49a54'
raw=BASE.read_text().splitlines()
def lines(start,end):
    return '\n'.join(raw[start-1:end])+'\n'

def fmt(src):
    result=subprocess.run([os.getenv('RUFF','/home/sora/miniconda3/envs/posture_ai/bin/ruff'),'format','--isolated','--no-cache','--line-length','100','-'],input=src,capture_output=True,text=True)
    if result.returncode:raise ValueError(result.stderr)
    assert ast.dump(ast.parse(src))==ast.dump(ast.parse(result.stdout))
    return result.stdout.rstrip()

def parts(air=True):
    cells={}
    cells['building']=fmt('''from __future__ import annotations
from collections import deque
from types import SimpleNamespace
from typing import Any
import re

import numpy as np

'''+lines(115,123)+'''        config=None,
'''+lines(125,127)+'''        self.cfg = SimpleNamespace(**(config or FROZEN_CONFIG))
'''+lines(136,165)+lines(167,211)+'''
    def reset(self):
        """Các lớp con xóa lịch sử cảm biến và lệnh khi bắt đầu một kỳ mới."""
'''+lines(222,264))
    # Controller uses no inherited PID action and no alternative scalar allocator.
    core=lines(454,457).replace(", variant='load_v2'","")+lines(459,562)
    air_rule='''
            # Cùng nhiệt độ gió cấp, tăng gió ngoài nếu điện máy nén giảm
            # nhiều hơn điện quạt thải tăng thêm. Chừa biên cho sai số dự báo.
            outdoor = float(obs[ctrl['oat_idx']])
            if recirc > 0. and setpoint + .05 <= outdoor:
                weights = damper / damper.sum()
                return_now = float(weights @ now[inds])
                return_end = float(weights @ pred)
                fan_gap = pressure * 3.5 / (1207.2 * .9)
                if return_now > setpoint + .1 and return_end > outdoor + fan_gap + .15:
                    recirc = 0.
''' if air else ''
    cells['dynamics']=fmt(core+lines(612,636)+air_rule+lines(637,650))
    # The old two allocators differ only in their heating targets.
    grid=lines(656,656)+'''
    def _grid(self, inds, now, free, lower, upper, tw, oat, zonal):
        """So sánh sáu mức nhiệt độ gió cấp với phương án tắt AHU."""
'''+lines(660,665)+'''
        if zonal:
            heat_gap = np.maximum(.5, min(tw,308.15)-lower)
        else:
            heat_gap = max(.5, min(tw,308.15)-float(np.max(lower)))
'''+lines(667,701)+lines(1233,1251)+'''
    def _allocate(self, ctrl, inds, now, free, lower, upper, tw, oat):
        args = (inds, now, free, lower, upper, tw, oat)
        original = self._grid(*args, zonal=False)
        if not np.any(free < lower) or np.all(lower == lower[0]):
            return original
        candidate = self._grid(*args, zonal=True)
'''+lines(2108,2115).replace('\n','\n    ')
    grid=grid.replace('zonal=True)\n    if candidate','zonal=True)\n        if candidate')
    cells['allocation']=fmt(grid)
    cells['water']=fmt(lines(708,740).replace(", heat_charge_k=0.","").replace("        self.heat_charge_k = float(heat_charge_k)\n","").replace(", variant='load_v2'","")+lines(750,768)+lines(774,842))
    cells['schedule']=fmt(lines(848,896)+lines(903,939)+lines(947,1000)+lines(1006,1052))
    cells['calibration']=fmt(lines(1060,1144)+lines(1151,1214)+lines(1316,1319).replace(', PressureFrontierPolicy','')+lines(1321,1322)+lines(1328,1371))
    cells['recovery']=fmt(lines(1378,1441)+lines(1485,1495)+lines(1501,1629).replace('cmd = TimedVacantFloorPolicy.get_action(self,obs)','cmd = super().get_action(obs)'))
    cells['opening']=fmt(lines(1637,1681)+lines(1746,1792)+lines(1798,1825))
    cells['load']=fmt(lines(1842,1935)+lines(1950,1976)+lines(1993,2032)+lines(2041,2043))
    cells['parameters']=fmt(lines(1683,1685)+lines(1687,1687)+lines(1712,1732)+lines(1734,1734))
    cells['recovery-model-data']=lines(1736,1736).strip()
    cells['policy']=fmt(lines(2047,2049))
    return cells

if __name__=='__main__':
    work=OUT/sys.argv[1]
    work.mkdir(exist_ok=True)
    cells=parts(sys.argv[1]!='clean')
    s='\n\n'.join(cells.values())+'\n'
    for k,v in cells.items():compile(v,k,'exec')
    ns={}
    exec(s,ns)
    meta=json.loads((OUT/'balanced/denver_6.inputs.json').read_text())['meta']
    p=ns['make_policy'](meta)
    path=work/'controller.py'
    if path.exists(): assert path.read_text()==s
    else:path.write_text(s)
    (work/'cells.json').write_text(json.dumps(cells,ensure_ascii=False))
    print(path,len(s.splitlines()))
