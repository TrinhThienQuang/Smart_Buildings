"""Add signed preparation-phase calibration to frozen causal opening compensation."""
from collections import deque
import numpy as np
from opening_load_policy import CausalOpeningLoadPolicy


class PreparationLoadPolicy(CausalOpeningLoadPolicy):
    def __init__(self,*args,preparation_load_compensation=True,**options):
        self.preparation_load_compensation=bool(preparation_load_compensation)
        super().__init__(*args,**options)

    def reset(self):
        super().reset()
        self.preparation_load_samples={}
        self.preparation_load_matured=[]
        self.preparation_load_zone_calls=0
        self.preparation_issue_key=None
        self.preparation_recommended=None
        self.preparation_ready=False

    def _update(self,temperature):
        if len(self.opening_load_pending)==2:
            packet=self.opening_load_pending[0]
            key=packet.get('preparation_key')
            if key is not None:
                assert self.opening_load_tick-packet['tick']==2
                error=temperature-packet['raw_prediction']
                if packet['preparation_ready']:
                    self.preparation_load_matured.append(dict(key=key,raw_error=error.copy(),corrected_error=error-packet['preparation_recommended']/packet['factor']))
                self.preparation_load_samples.setdefault(key,deque(maxlen=3)).append(np.clip(error*packet['factor'],-2.,2.))
        return super()._update(temperature)

    def _allocate(self,ctrl,inds,now,free,lower,upper,tw,oat):
        if self.preparing:
            steps=int(np.rint(self.remaining_hours*12.))
            if 1<=steps<=36:
                # These categories use the parent's existing 36h absence cut.
                gap=0 if self.last_presence is None else 2 if self.risk_step-self.last_presence>=432 else 1
                key=(steps,gap)
                assert self.preparation_issue_key is None or self.preparation_issue_key==key
                self.preparation_issue_key=key
                history=self.preparation_load_samples.get(key,())
                self.preparation_ready=len(history)>=2
                if self.preparation_ready:
                    correction=np.clip(np.median(np.asarray(history),axis=0),-2.,2.)[inds]
                    self.preparation_recommended[inds]=correction
                    if self.preparation_load_compensation:
                        free=free+correction
                        self.preparation_load_zone_calls+=int((correction!=0).sum())
        return super()._allocate(ctrl,inds,now,free,lower,upper,tw,oat)

    def get_action(self,obs):
        self.preparation_issue_key=None
        self.preparation_recommended=np.zeros(len(self.zones))
        self.preparation_ready=False
        command=super().get_action(obs)
        self.opening_load_pending[-1].update(preparation_key=self.preparation_issue_key,
            preparation_recommended=self.preparation_recommended.copy(),preparation_ready=self.preparation_ready)
        return command
