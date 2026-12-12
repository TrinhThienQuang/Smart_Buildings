"""Prospective action ranking with the frozen shared residual learner."""
import numpy as np
from startup_cooling_guard_policy import StartupCoolingGuardPolicy
from engine import FeatureEngine
from portable import predict


class LearnedDamperPolicy:
    def __init__(self, metadata, action_spec, config, *, learned_model,
                 enable_learning=True, **parent_options):
        self.metadata = metadata
        self.config = config
        self.learned_model = learned_model
        self.enable_learning = bool(enable_learning)
        self.parent = StartupCoolingGuardPolicy(metadata,action_spec,config,**parent_options)
        self.reset()

    def reset(self):
        self.parent.reset()
        self.engine = FeatureEngine(self.metadata,self.config)
        self.changed_calls = 0
        self.evaluated_calls = 0

    def objective(self, command, prediction, bands, observation):
        p = self.parent
        now = p.diagnostic['now']
        g,supply,coil = p._physical(command,observation,now)
        electricity = 0.
        a,d = command['continuous_action'],command['discrete_action']
        for ctrl,group in zip(p.ahu_controllers,p.groups):
            if not d[ctrl['run_discrete_idx']]:
                continue
            flow = g[group]/1206.
            total = flow.sum()
            recirc = min(.7,(float(a[ctrl['recirc_idx']])+1)/2)
            pressure = max(200.,1000*(float(a[ctrl['pressure_idx']])+1))
            mixed = recirc*np.dot(flow,now[group])/max(total,1e-8)+(1-recirc)*observation[ctrl['oat_idx']]
            electricity += total*pressure*(2-recirc)/.9
            electricity += max(mixed-float(supply[group][0]),0.)*g[group].sum()/3.
        deviation = np.maximum(bands[:,0]-prediction,0)+np.maximum(prediction-bands[:,1],0)
        return float((deviation+np.maximum(deviation-5,0)**2/5).sum()+electricity/6000+coil.sum()/10000)

    def get_action(self, observation):
        p = self.parent
        self.engine.prepare(observation)
        baseline = p.get_action(observation)
        np.testing.assert_array_equal(self.engine.context['now'],p.diagnostic['now'])
        np.testing.assert_array_equal(self.engine.context['free'],p.diagnostic['free'])
        chosen = baseline
        _,raw = self.engine.candidate(baseline)
        chosen_raw = raw
        eligible = (self.enable_learning and observation[p.comfort_now_idx]>.5
                    and p.margin_steady_steps>=36 and not p.observed_vacant
                    and not p.preparing)
        if eligible:
            bands = np.asarray([p._zone_sensor_band(observation,zone,*p.comfort_temp_window)
                                for zone in p.zones])
            bands[:,0] += .25
            bands[:,1] -= .25
            best = float('inf')
            indices = [zone['damper_idx'] for zone in p.zones]
            opening = (baseline['continuous_action'][indices].astype(float)+1)/2
            for scale in (1.,.8,1.2):
                candidate = {key:value.copy() for key,value in baseline.items()}
                if scale != 1.:
                    candidate['continuous_action'][indices] = 2*np.clip(opening*scale,.1,1)-1
                features,raw_next = self.engine.candidate(candidate)
                temperature = raw_next+np.clip(predict(self.learned_model,features),-2,2)
                cost = self.objective(candidate,temperature,bands,observation)
                if cost < best:
                    best,chosen,chosen_raw = cost,candidate,raw_next
            self.evaluated_calls += 1
            self.changed_calls += int(not np.array_equal(chosen['continuous_action'],baseline['continuous_action']))
        # Every observer and recovery history must contain the actual command.
        p.history[-1] = ({key:value.copy() for key,value in chosen.items()},np.asarray(observation,dtype=float).copy())
        p.saved_actions[-1] = chosen['continuous_action'].copy()
        p.saved_discrete[-1] = chosen['discrete_action'].copy()
        if p.margin_predictions:
            _,valid = p.margin_predictions[-1]
            p.margin_predictions[-1] = (chosen_raw.copy(),valid)
        self.engine.commit(chosen,chosen_raw)
        return chosen
