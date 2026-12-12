"""Learn repeatable first-two-interval positive load errors from matured sensors."""
from collections import deque
import numpy as np
from startup_cooling_guard_policy import StartupCoolingGuardPolicy


class CausalOpeningLoadPolicy(StartupCoolingGuardPolicy):
    def __init__(self,*args,opening_load_compensation=True,**options):
        self.opening_load_compensation=bool(opening_load_compensation)
        super().__init__(*args,**options)

    def reset(self):
        super().reset()
        self.opening_load_samples={1:deque(maxlen=3),2:deque(maxlen=3)}
        self.opening_load_pending=deque(maxlen=2)
        self.opening_load_tick=0
        self.opening_load_zone_calls=0
        self.opening_load_matured=[]
        self.opening_load_raw_free=None
        self.opening_load_recommended=None
        self.opening_load_ready=False

    def _update(self,temperature):
        if len(self.opening_load_pending)==2:
            packet=self.opening_load_pending[0]
            assert self.opening_load_tick-packet['tick']==2
            if packet['phase'] in (1,2):
                raw_error=temperature-packet['raw_prediction']
                residual=raw_error*packet['factor']
                if packet['ready']:
                    self.opening_load_matured.append(dict(phase=packet['phase'],raw_error=raw_error.copy(),corrected_error=raw_error-packet['recommended']/packet['factor']))
                self.opening_load_samples[packet['phase']].append(np.clip(residual,-2.,2.))
        now,free=super()._update(temperature)
        self.opening_load_raw_free=free.copy()
        phase=self.startup_session_steps
        self.opening_load_ready=phase in (1,2) and len(self.opening_load_samples[phase])>=2
        self.opening_load_recommended=np.zeros_like(free)
        if self.opening_load_ready:
            self.opening_load_recommended=np.clip(np.median(np.asarray(self.opening_load_samples[phase]),axis=0),0.,2.)
        if self.opening_load_compensation and self.opening_load_ready:
            free=free+self.opening_load_recommended
            self.opening_load_zone_calls+=int((self.opening_load_recommended>0).sum())
        return now,free

    def get_action(self,obs):
        command=super().get_action(obs)
        now=self.diagnostic['now'];g,supply,coil=self._physical(command,np.asarray(obs,dtype=float),now)
        b=self.theta[:,1]/1000.;factor=1+b*g
        raw_prediction=(self.opening_load_raw_free+b*(coil+g*supply))/factor
        self.opening_load_pending.append(dict(tick=self.opening_load_tick,phase=self.startup_session_steps,
            raw_prediction=raw_prediction.copy(),factor=factor.copy(),ready=self.opening_load_ready,recommended=self.opening_load_recommended.copy()))
        self.opening_load_tick+=1
        return command
