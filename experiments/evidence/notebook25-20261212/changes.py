"""Source transformations shared by the standalone runner and the notebook."""
from pathlib import Path
import hashlib
OUT = Path(__file__).resolve().parent
BASE = OUT.parent/'notebook24-handoff-20261211/final_controller.py'
assert hashlib.sha256(BASE.read_bytes()).hexdigest() == 'e6a374d896e27a8701a807a40999e12084476aaffb7e257006d4db52141370ff'

closing = '''
    def _closing_interval(self, obs):
        """Cờ soon nhìn trước một giờ, tương ứng 12 lần lấy mẫu."""
        tick = int(np.rint(np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx])
                           * 288 / (2 * np.pi))) % 288
        if self.last_tick is None or (tick - self.last_tick) % 288 != 1:
            self.closing_steps = 0
        self.last_tick = tick
        in_last_hour = obs[self.comfort_now_idx] > .5 and obs[self.comfort_soon_idx] <= .5
        self.closing_steps = self.closing_steps + 1 if in_last_hour else 0
        return self.closing_steps == 12

'''
water = '''
    def _water_target(self, obs, action, target):
        """Cân bằng tổn thất qua vỏ bình với điện bơm khi mở các van sưởi."""
        self.water_steps += 1
        if self.water_steps == 8640:
            # Coil dùng nước hiện có. Sau lần lấy nhiệt cuối, bình không cần nạp lại.
            return 310.
        if self.tw_idx is None or self.water_pressure_idx is None:
            return target
        a = action['continuous_action']
        pressure = 0.
        if action['discrete_action'][self.water_discrete_idx]:
            pressure = max(0., 10. * (float(a[self.water_pressure_idx]) + 1.))
        valves = (a[self.valve_indices].astype(float) + 1.) * .5
        pump_w = 3. * pressure ** 1.5 * valves.sum() / .98
        # Với cùng công suất sưởi, lưu lượng nước tỉ lệ nghịch với chênh nhiệt.
        gap = max(0., float(obs[self.tw_idx]) - 290.)
        economic = (6. * pump_w * gap**3 / self.tank_conductance) ** .25
        reserve = gap * np.sqrt(pressure / 10.)
        self.water_limits.append(290. + max(economic, reserve))

        # Dành đủ nước nóng để phục hồi nhiệt độ phòng sau một đêm lạnh.
        coldest = min(self.outside_history)
        near_open = self.opening_phase is None
        if not near_open:
            phase = int(round(self.opening_phase * 12))
            offset = (self.last_tick - phase + 144) % 288 - 144
            near_open = -36 <= offset < 24
        if coldest < 269. or (coldest < 282. and near_open):
            return target
        return min(target, max(310., max(self.water_limits)))

'''
def change(s):
    s=s.replace('        self.diagnostic = {}\n','''        self.diagnostic = {}
        self.last_tick = None
        self.closing_steps = 0
''')
    s=s.replace('    def _physical(self, action, obs_at_action, start_temperature):',closing+'    def _physical(self, action, obs_at_action, start_temperature):')
    s=s.replace('        need_water = False\n        for ctrl, inds in zip(self.ahu_controllers, self.groups):\n            if not len(inds): continue', '''        need_water = False
        closing = self._closing_interval(obs)
        for ctrl, inds in zip(self.ahu_controllers, self.groups):
            if closing or not len(inds): continue''')
    s=s.replace('        self.cold_water_demand=False\n        self.warm_outside_steps=0\n','''        self.cold_water_demand=False
        self.warm_outside_steps=0
        self.water_steps = 0
        self.water_limits = deque(maxlen=6)
        self.tank_conductance = 4*np.pi / (np.log(.56/.50)/.067 + 1/5.6/.56)
'''+water)
    s=s.replace('            target=self.water_temperature if self.cold_water_demand else 310.','''            target = self.water_temperature if self.cold_water_demand else 310.
            target = self._water_target(obs, action, target)''')
    return s

if __name__ == '__main__':
    s=change(BASE.read_text())
    for key in ['self.closing_steps = self.closing_steps','closing = self._closing_interval(obs)','self.water_limits = deque','target = self._water_target(obs, action, target)']:
        assert s.count(key)==1,key
    compile(s,'controller','exec')
    (OUT/'balanced/controller.py').write_text(s)
