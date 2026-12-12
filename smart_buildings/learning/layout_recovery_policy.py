"""Target cold recovery by public room shape, recent telemetry and group demand."""
import numpy as np
from smart_buildings.learning.selective_recovery_policy import SelectiveRecoveryPolicy, recovery_features, recovery_prediction
from smart_buildings.learning.timed_vacant_floor_policy import TimedVacantFloorPolicy


def room_labels(mask):
    """Label four-connected row spans in raster discovery order."""
    labels = np.zeros(mask.shape,dtype=np.int32)
    parents = [0]

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for row,interior in enumerate(mask):
        ends = np.flatnonzero(np.diff(np.r_[False,interior,False])).reshape(-1,2)
        for a,b in ends:
            touching = np.unique(labels[row-1,a:b]) if row else ()
            neighbors = [root(v) for v in touching if v]
            if neighbors:
                number = min(neighbors)
                for v in neighbors:
                    parents[v] = number
            else:
                number = len(parents)
                parents.append(number)
            labels[row,a:b] = number
    roots = np.array([root(i) for i in range(len(parents))])
    _,renumber = np.unique(roots,return_inverse=True)
    return renumber[labels]


def room_layout(meta,names):
    if meta.get('floor_plan') is None or meta.get('zone_map') is None:
        return None
    plan,zones = np.asarray(meta['floor_plan']),np.asarray(meta['zone_map'])
    if plan.ndim!=2 or zones.shape!=plan.shape or not all(n.startswith('VAV_') and n[4:].isdigit() for n in names):
        return None
    if not np.isin(plan,[0,1,2]).all() or not np.isin(zones,[0,1,2]).all():
        return None
    labels = room_labels(np.pad(zones,1,constant_values=2)==0)
    ids = np.array([int(n[4:]) for n in names])
    count = labels.max()
    if not np.array_equal(np.sort(ids),np.arange(1,count+1)) or not count:
        return None
    area = np.bincount(labels.ravel())[1:]
    near = np.pad(plan,1,constant_values=2)==2
    for _ in range(2):
        expanded = near.copy()
        expanded[1:] |= near[:-1]
        expanded[:-1] |= near[1:]
        expanded[:,1:] |= near[:,:-1]
        expanded[:,:-1] |= near[:,1:]
        near = expanded
    exposed = np.bincount(labels[near],minlength=count+1)[1:]/area
    perimeter = np.zeros(count+1)
    for start,end in [(labels[:-1],labels[1:]),(labels[:,:-1],labels[:,1:])]:
        edge = start!=end
        perimeter += np.bincount(start[edge],minlength=count+1)+np.bincount(end[edge],minlength=count+1)
    y,x = np.nonzero(labels)
    idx = labels[y,x]
    lengths = []
    for pos in (y,x):
        lo = np.full(count+1,len(labels.ravel()))
        hi = np.zeros(count+1,int)
        np.minimum.at(lo,idx,pos)
        np.maximum.at(hi,idx,pos)
        lengths.append((hi-lo+1)[1:])
    aspect = np.maximum(*lengths)/np.minimum(*lengths)
    shape = np.column_stack((np.log(area),perimeter[1:]/area,exposed,np.log(aspect)))
    return shape[ids-1],area[ids-1]/np.median(area)


def layout_inputs(telemetry,layout):
    shape,rel_area = layout
    return np.column_stack((telemetry,shape,telemetry[:,6]*shape[:,2],telemetry[:,7]/rel_area))


class LayoutRecoveryPolicy(SelectiveRecoveryPolicy):
    def __init__(self,building_meta_data,action_spec,config=None,**options):
        super().__init__(building_meta_data,action_spec,config,**options)
        self.layout = room_layout(building_meta_data,[z['vav_id'] for z in self.zones])
        if self.layout is None:
            self.timed_floor = False

    def reset(self):
        super().reset()
        self.last_presence = None

    def get_action(self,obs):
        self.saved_obs.append(np.asarray(obs).copy())
        t = self.risk_step
        mode = obs[self.comfort_now_idx]>.5
        tick = int(np.rint(np.arctan2(obs[self.hod_sin_idx],obs[self.hod_cos_idx])*288/(2*np.pi)))%288
        if self.occupancy_index is not None and obs[self.occupancy_index]*self.occupancy_std+self.occupancy_mean>1e-8:
            self.last_presence = t
        if mode and self.prior_mode is False:
            self.recovery_phase = tick
        if mode and self.prior_mode is True and all(i is not None for i in self.recovery_lower_idx):
            self.recovery_window = np.asarray(obs)[self.recovery_lower_idx].astype(float)
        if not mode and self.prior_mode is True:
            self.last_closing = t
        if mode or not self.enable_recovery or (self.current_issue is not None and t-self.current_issue>=24):
            self.risk_origins.clear()
            self.current_issue = None
        if (self.layout is not None and self.enable_recovery and not mode and len(self.saved_actions)==288
                and self.last_closing is not None and self.last_presence is not None and t-self.last_presence>=432
                and self.recovery_phase is not None and (self.recovery_phase-tick)%288==24
                and self.recovery_window is not None and obs[self.ahu_controllers[0]['oat_idx']]<np.median(self.recovery_window)-4):
            offset = (self.recovery_phase/12-self.morning_start_hour+12)%24-12
            dow = int(np.rint((np.arctan2(obs[self.dow_sin_idx],obs[self.dow_cos_idx])%(2*np.pi))*7/(2*np.pi)))%7
            if (dow+int(np.floor((tick/12-offset+2)/24)))%7<5:
                raw = recovery_features(self,np.stack(self.saved_obs),np.stack(self.saved_actions),np.stack(self.saved_discrete),
                                        self.recovery_window,t-self.last_closing)
                pred = recovery_prediction(self.recovery_model,layout_inputs(raw,self.layout))
                selected = pred>=.5
                for group in self.groups:
                    if np.median(pred[group])<.5:
                        selected[group] = False
                self.current_issue = t
                self.risk_issues.append((t,int(selected.sum()),float(pred.max())))
                for j in np.flatnonzero(selected):
                    initial = float(obs[self.t_indices[j]])*self._zone_std+self._zone_mean
                    final = float(self.recovery_window[j])+self.comfort_margin
                    if initial<final:
                        self.risk_origins[self.zones[j]['vav_id']] = (initial,final)
        self.prior_mode = bool(mode)
        cmd = TimedVacantFloorPolicy.get_action(self,obs)
        self.saved_actions.append(cmd['continuous_action'].copy())
        self.saved_discrete.append(cmd['discrete_action'].copy())
        self.risk_step += 1
        return cmd
