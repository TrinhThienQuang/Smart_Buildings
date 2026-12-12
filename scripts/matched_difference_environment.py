"""Private matched-state test environment, not competition policy code.

Baseline future tape, occupancy labels and geometry are environment-only.
Participant projections expose the frozen AlignedBand observation subset at
the current call. Endogenous candidate fields never read future candidate
labels. The caller must preserve the physical simulator's global RNG stream.
"""
import numpy as np
from validate_endogenous_difference_branch import DeviceChannels,DifferenceField,command
from validate_difference_branch_reward import metered_reward


class MatchedDifferenceEnvironment:
    def __init__(self,env,policy,baseline,occupancy,mappings,kept_indices):
        self.devices=DeviceChannels(env,policy);self.field=DifferenceField(env.building.simulator,policy)
        self.p=policy;self.baseline=baseline;self.occupancy=occupancy;self.mappings=mappings
        self.kept=np.asarray(kept_indices,dtype=int)
        obs=baseline['observations'];self.temps=obs[:,policy.t_indices].astype(float)*policy._zone_std+policy._zone_mean

    def reset(self,origin):
        self.t=origin;self.field.reset()
        self.water=float(self.baseline['observations'][origin,self.p.tw_idx])
        return self.project(origin,np.zeros(len(self.p.zones)))

    def project(self,t,sensor_delta):
        raw=self.baseline['observations'][t]
        obs=np.zeros_like(raw);obs[self.kept]=raw[self.kept]
        # Preserve the recorded float32 sensor exactly when delta is zero;
        # decode/re-encode through absolute K would add avoidable rounding.
        obs[self.p.t_indices]=raw[self.p.t_indices].astype(float)+sensor_delta/self.p._zone_std
        obs[self.p.tw_idx]=self.water
        assert np.isfinite(obs).all()
        return obs

    def step(self,action):
        t=self.t;p=self.p;start_delta=self.field.room_delta()
        old=self.devices.evaluate(t,command(self.baseline,t),self.temps[t+1],float(self.baseline['observations'][t,p.tw_idx]))
        new=self.devices.evaluate(t,action,self.temps[t+1]+start_delta,self.water)
        end=self.temps[t+2]+self.field.advance(self.temps[t+2],old,new,self.mappings[t])
        reward=metered_reward(self.devices,t,end,self.occupancy[t])
        self.water=new[3];self.t+=1
        obs=self.project(t+1,start_delta)
        return obs,reward,end.copy(),self.water


def valve_excitation(policy,observation,action,scales):
    """Intervene after issuing a command; preserve actual identification history."""
    action={k:v.copy() for k,v in action.items()}
    valves=(action['continuous_action'][policy.valve_indices].astype(float)+1.)/2.
    action['continuous_action'][policy.valve_indices]=2.*valves*scales-1.
    # The unmodified policy already appended its own command. Its next model
    # update must instead identify the command actually applied to the plant.
    policy.history[-1]=({k:v.copy() for k,v in action.items()},np.asarray(observation,dtype=float).copy())
    return action
