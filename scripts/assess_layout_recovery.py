"""Test whether public floor shape improves room recovery forecasts across buildings."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import cv2
import numpy as np
from scipy.ndimage import label, find_objects, distance_transform_cdt
from sklearn.ensemble import GradientBoostingRegressor
from assess_opening_recovery_risk import ROOT, read, write, sha, collect, VacancyAwareThermalPolicy
from assess_recovery_selection import select, metric

D = ROOT/'experiments/evidence/v59-layout-recovery-20261211'
V57 = ROOT/'experiments/evidence/v57-opening-risk-20261211'


def layout(meta, zone_names):
    # A one-cell exterior collar preserves connectivity and handles walls at the map edge.
    plan = np.pad(np.asarray(meta['floor_plan']),1,constant_values=2)
    zones = np.pad(np.asarray(meta['zone_map']),1,constant_values=2)
    assert plan.shape == zones.shape and np.isin(zones,[0,1,2]).all()
    mask = zones==0
    labels, count = label(mask)
    _,official,_,_ = cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=4)
    np.testing.assert_array_equal(labels,official)
    ids = [int(name.removeprefix('VAV_')) for name in zone_names]
    assert sorted(ids)==list(range(1,count+1))
    assigned = [int(room.removeprefix('room_')) for rooms in meta['ahu_zone_assignments'].values() for room in rooms]
    assert sorted(assigned)==sorted(ids)
    area = np.bincount(labels.ravel())[1:].astype(float)
    dist = distance_transform_cdt(plan!=2,metric='taxicab')
    exposed = np.bincount(labels[dist<=2],minlength=count+1)[1:]/area
    perimeter = np.zeros(count+1)
    for axis in (0,1):
        start = np.take(labels,range(labels.shape[axis]-1),axis=axis)
        end = np.take(labels,range(1,labels.shape[axis]),axis=axis)
        edges = start!=end
        perimeter += np.bincount(start[edges],minlength=count+1)+np.bincount(end[edges],minlength=count+1)
    boxes = find_objects(labels)
    lengths = np.array([[sl.stop-sl.start for sl in box] for box in boxes])
    shape = np.column_stack((np.log(area),perimeter[1:]/area,exposed,np.log(lengths.max(1)/lengths.min(1))))
    return shape[np.array(ids)-1],area[np.array(ids)-1]/np.median(area)


def main():
    original = read(V57/'report.json')
    assert sha(V57/'test_predictions.npz')==original['predictions_sha256']
    x_all,y_all,event_id,building = [],[],[],[]
    shape_counts = {}
    for row in original['sources']:
        folder = ROOT/row['profile']
        events,receipt = collect(folder)
        assert row==receipt
        m = read(folder/'metadata.json')
        p = VacancyAwareThermalPolicy(m['meta'],None,m['config'],**m['options'])
        shape,relative_area = layout(m['meta'],[z['vav_id'] for z in p.zones])
        b = int(m['building'].rsplit('_',1)[-1])
        shape_counts[b] = len(shape)
        for _,x,y in events:
            assert x.shape==(len(shape),16)
            joined = np.column_stack((x,shape,x[:,6]*shape[:,2],x[:,7]/relative_area))
            event_id.extend([len(x_all)]*len(y))
            building.extend([b]*len(y))
            x_all.append(joined)
            y_all.append(y)
    x,y,b,g = np.vstack(x_all),np.concatenate(y_all),np.array(building),np.array(event_id)
    train = np.isin(b,[1,2,4,5])
    assert set(b[~train])=={7,8}
    predictions = []
    for width in (16,x.shape[1]):
        model = GradientBoostingRegressor(n_estimators=80,max_depth=2,learning_rate=.05,min_samples_leaf=20,random_state=42)
        model.fit(x[train,:width],y[train],sample_weight=1./np.bincount(g)[g[train]])
        predictions.append(np.maximum(0.,model.predict(x[~train,:width])))
    yy,gg,bb = y[~train],g[~train],b[~train]
    with np.load(V57/'test_predictions.npz') as z:
        for key,actual in [('target',yy),('event',gg),('building',bb),('enhanced',predictions[0])]:
            np.testing.assert_array_equal(z[key],actual)
    result = {}
    for build in (0,7,8):
        keep = bb==build if build else np.ones(len(bb),bool)
        for name,pred in zip(('telemetry','layout'),predictions):
            selected = np.zeros(len(gg),bool)
            for group in np.unique(gg):
                mask = gg==group
                selected[mask] = select(pred[mask])
            result.setdefault(build,{})[name] = dict(rmse=float(np.mean((pred[keep]-yy[keep])**2)**.5),
                    **metric(yy[keep],selected[keep]))
        base,new = result[build]['telemetry'],result[build]['layout']
        result[build].update(relative_gain=1-new['rmse']/base['rmse'],recall_gain=new['recall']-base['recall'])
    pooled = result[0]
    passed = pooled['relative_gain']>=.10 and pooled['recall_gain']>=.05 and pooled['layout']['precision']>=.9 and all(result[j]['relative_gain']>0 for j in (7,8))
    raw = D/'test_predictions.npz'
    np.savez_compressed(raw,layout=predictions[1],telemetry=predictions[0],target=yy,event=gg,building=bb)
    write(D/'report.json',dict(metrics=result,matched_map_rooms=shape_counts,passes=passed,raw_sha256=sha(raw),
                               source_sha256=sha(__import__('pathlib').Path(__file__)),protocol_sha256=sha(D/'protocol.json')))
    print(result,passed)


if __name__=='__main__':
    main()
