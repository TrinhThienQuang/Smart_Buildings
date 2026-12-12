"""Evaluate learned target compensation during opening and preparation only."""
import copy
import numpy as np
from candidate_v83 import LearnedTargetPolicy, TargetCorrectedGuard
from portable import predict


class TransitionGuard(TargetCorrectedGuard):
    def reset(self):
        super().reset()
        self.effective_flags = (False,False)
        self.allocation_bands = {}

    def _effective_schedule_band(self, observation):
        result=super()._effective_schedule_band(observation)
        self.effective_flags = result[2:]
        return result

    def _zone_sensor_band(self, observation, zone, lo, hi):
        lower,upper=super()._zone_sensor_band(observation,zone,lo,hi)
        margin=.25 if any(self.effective_flags) else .1
        self.allocation_bands[zone['vav_id']]=(lower+margin,upper-margin)
        return lower,upper


class TransitionTargetPolicy(LearnedTargetPolicy):
    def __init__(self,metadata,action_spec,config,*,learned_model,enable_learning=True,**options):
        super().__init__(metadata,action_spec,config,learned_model=learned_model,
                         enable_learning=enable_learning,**options)
        self.parent=TransitionGuard(metadata,action_spec,config,**options)

    def get_action(self,observation):
        if not self.enable_learning:
            return super().get_action(observation)
        self.engine.prepare(observation)
        original=copy.deepcopy(self.parent,{id(self.parent.metadata):self.parent.metadata})
        parent=self.parent
        baseline=parent.get_action(observation)
        np.testing.assert_array_equal(self.engine.context['now'],parent.diagnostic['now'])
        np.testing.assert_array_equal(self.engine.context['free'],parent.diagnostic['free'])
        features,raw=self.engine.candidate(baseline)
        chosen,chosen_raw=baseline,raw
        opening=(observation[parent.comfort_now_idx]>.5 and parent.margin_steady_steps<=36)
        eligible=(self.engine.steps>=288 and not parent.observed_vacant and (opening or parent.preparing))
        if eligible:
            correction=np.clip(predict(self.learned_model,features),-2,2)
            bands=np.array([parent.allocation_bands[z['vav_id']] for z in parent.zones])
            baseline_cost=self.objective(baseline,raw+correction,bands,observation)
            original.band_correction=correction
            alternative=original.get_action(observation)
            original.band_correction=None
            np.testing.assert_array_equal(original.theta,parent.theta)
            alt_features,alt_raw=self.engine.candidate(alternative)
            prediction=alt_raw+np.clip(predict(self.learned_model,alt_features),-2,2)
            cost=self.objective(alternative,prediction,bands,observation)
            self.evaluated_calls+=1
            self.proposed_calls+=int(not np.array_equal(alternative['continuous_action'],baseline['continuous_action']))
            if cost<baseline_cost:
                chosen,chosen_raw=alternative,alt_raw
                self.parent=original
                self.changed_calls+=int(not np.array_equal(chosen['continuous_action'],baseline['continuous_action']))
        parent=self.parent
        for key,value in chosen.items():
            np.testing.assert_array_equal(parent.history[-1][0][key],value)
        np.testing.assert_array_equal(parent.saved_actions[-1],chosen['continuous_action'])
        if parent.margin_predictions:
            _,valid=parent.margin_predictions[-1]
            parent.margin_predictions[-1]=(chosen_raw.copy(),valid)
        self.engine.commit(chosen,chosen_raw)
        return chosen
