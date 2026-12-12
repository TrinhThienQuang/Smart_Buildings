"""Prospective continuous inverse-allocation proposal from predicted bias."""
import copy
import numpy as np
from policy import LearnedDamperPolicy
from startup_cooling_guard_policy import StartupCoolingGuardPolicy
from portable import predict


class TargetCorrectedGuard(StartupCoolingGuardPolicy):
    def reset(self):
        super().reset()
        self.band_correction = None

    def _zone_sensor_band(self, observation, zone, lo, hi):
        lower,upper = super()._zone_sensor_band(observation,zone,lo,hi)
        if self.band_correction is not None:
            correction = self.band_correction[self.margin_zone_index[zone['vav_id']]]
            lower -= correction
            upper -= correction
        return lower,upper


class LearnedTargetPolicy(LearnedDamperPolicy):
    def __init__(self, metadata, action_spec, config, *, learned_model,
                 enable_learning=True, **parent_options):
        super().__init__(metadata,action_spec,config,learned_model=learned_model,
                         enable_learning=enable_learning,**parent_options)
        self.parent = TargetCorrectedGuard(metadata,action_spec,config,**parent_options)
        self.proposed_calls = 0

    def reset(self):
        super().reset()
        self.proposed_calls = 0

    def get_action(self, observation):
        if not self.enable_learning:
            return super().get_action(observation)
        self.engine.prepare(observation)
        # Both proposed actions originate from the identical pre-call state.
        original_state = copy.deepcopy(self.parent,{id(self.parent.metadata):self.parent.metadata})
        p = self.parent
        assert p.band_correction is None
        baseline = p.get_action(observation)
        np.testing.assert_array_equal(self.engine.context['now'],p.diagnostic['now'])
        np.testing.assert_array_equal(self.engine.context['free'],p.diagnostic['free'])
        features,raw = self.engine.candidate(baseline)
        chosen,chosen_raw = baseline,raw
        eligible = (observation[p.comfort_now_idx]>.5 and p.margin_steady_steps>=36
                    and not p.observed_vacant and not p.preparing)
        if eligible:
            correction = np.clip(predict(self.learned_model,features),-2,2)
            bands = np.asarray([p._zone_sensor_band(observation,zone,*p.comfort_temp_window)
                                for zone in p.zones])
            bands[:,0] += .25
            bands[:,1] -= .25
            baseline_cost = self.objective(baseline,raw+correction,bands,observation)
            original_state.band_correction = correction
            proposal = original_state.get_action(observation)
            original_state.band_correction = None
            np.testing.assert_array_equal(original_state.theta,p.theta)
            alternative_features,alternative_raw = self.engine.candidate(proposal)
            prediction = alternative_raw+np.clip(predict(self.learned_model,alternative_features),-2,2)
            proposed_cost = self.objective(proposal,prediction,bands,observation)
            self.evaluated_calls += 1
            self.proposed_calls += int(not np.array_equal(proposal['continuous_action'],baseline['continuous_action']))
            if proposed_cost < baseline_cost:
                chosen,chosen_raw = proposal,alternative_raw
                self.parent = original_state
                self.changed_calls += int(not np.array_equal(chosen['continuous_action'],baseline['continuous_action']))
        p = self.parent
        for key,value in chosen.items():
            np.testing.assert_array_equal(p.history[-1][0][key],value)
        np.testing.assert_array_equal(p.saved_actions[-1],chosen['continuous_action'])
        # Keep calibration tied to the raw predictor used in its training.
        if p.margin_predictions:
            _,valid = p.margin_predictions[-1]
            p.margin_predictions[-1] = (chosen_raw.copy(),valid)
        self.engine.commit(chosen,chosen_raw)
        return chosen
