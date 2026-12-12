"""Grade a public-map thermal gain estimate against independent equipment impulse responses."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys
import random
import numpy as np
from scipy.sparse.linalg import splu
from assess_predictive_trials import ROOT,read,write,episode,sha
sys.path.insert(0,str(ROOT))
from smart_buildings.evaluate import load_hybrid_environment
from smart_buildings.learning.vacancy_aware_thermal_policy import VacancyAwareThermalPolicy
from smart_buildings.learning.layout_recovery_policy import room_layout

D=ROOT/'experiments/evidence/v61-layout-gain-20261211'


def grade(mode):
    building,weather=next(pair for pair in read(D/'protocol.json')['pairs'] if pair[0]==mode)
    name='building_train_'+building
    ref=ROOT/'results/vacancy-thermal-20261208'/f'full-{name}-{weather}'
    sm,m,obs,_=episode(ref,read(ref/'summary.json')['options'],8640)
    p=VacancyAwareThermalPolicy(m['meta'],None,m['config'],**m['options'])
    names=[z['vav_id'] for z in p.zones]
    _,area=room_layout(m['meta'],names)
    snapshots=[287,863,2015]
    with np.load(ref/'trajectory.npz') as z:
        a,d=z['actions'],z['discrete']
    estimates=[]
    for t in range(snapshots[-1]+1):
        state=obs[t].astype(float)
        temp=state[p.t_indices]*p._zone_std+p._zone_mean
        p._update(temp)
        p.history.append((dict(continuous_action=a[t],discrete_action=d[t]),state))
        if t in snapshots:
            regular=p.theta[:,1].copy()
            aligned=np.clip(np.median(regular*area)/area,.03,3.)
            estimates.append(np.stack((regular,aligned)))
    estimates=np.stack(estimates)
    if building=='1':
        audit=ROOT/'results/v23-audit-20261209/full-fairbanks_1'
        assert sha(audit/'diagnostics.npz')==read(audit/'summary.json')['diagnostics_sha256']
        with np.load(audit/'diagnostics.npz') as z:
            np.testing.assert_array_equal(estimates[:,0,:],z['controller_theta'][snapshots,:,1])
    # Private grading starts only after predictions are computed.
    random.seed(42)
    np.random.seed(42)
    env=load_hybrid_environment(ROOT/'smart_buildings/training_scenarios'/name/weather/'config.gin')
    env.metrics_path=None
    env.reset(seed=42)
    sim=env.building.simulator
    solver=sim._solver
    order=[sim._coupled_vavs.index(n) for n in names]
    sensed=solver._sensed[order]
    sources=[sensed.T.tocsc(),solver._applied[:,order].tocsc()]
    mat=solver.matrix(sim._weather_controller.get_air_convection_coefficient(sim.current_timestamp))
    lu=splu(mat,permc_spec='MMD_AT_PLUS_A')
    truths=[]
    for source in sources:
        truth=[]
        np.testing.assert_allclose(np.asarray(source.sum(0)).ravel(),1.,atol=1.e-10,rtol=0)
        for i in range(0,len(names),4):
            sl=slice(i,i+4)
            rhs=source[:,sl].toarray()
            solved=lu.solve(rhs)
            assert np.max(abs(mat@solved-rhs))<1.e-8
            truth.extend(np.diag(np.asarray(sensed[sl]@solved))*1000)
        truths.append(truth)
    truth=np.array(truths)
    assert np.isfinite(truth).all() and truth.min()>0
    if building=='1':
        oracle=read(ROOT/'experiments/evidence/v36-two-channel-spatial-20261211/source_gain_diagnosis.json')
        assert names==oracle['room_order']
        for expected,k in zip(truth,['coil_impulse_k_per_kw','air_impulse_k_per_kw']):
            np.testing.assert_allclose(expected,oracle[k],rtol=1.e-9,atol=1.e-12)
    raw=D/(building+'.npz')
    np.savez_compressed(raw,estimates=estimates,truth=truth,relative_area=area)
    write(D/(building+'.json'),dict(building=building,weather=weather,rooms=len(area),hash=sha(raw),trajectory_sha256=sm['trajectory_sha256']))
    print(building,len(area),flush=True)


def summarize():
    rows=[]
    for b,w in read(D/'protocol.json')['pairs']:
        r=read(D/(b+'.json'))
        assert sha(D/(b+'.npz'))==r['hash']
        with np.load(D/(b+'.npz')) as z:
            log_error=np.log(z['estimates'][:,:,None,:]/z['truth'][None,None,:,:])
        rows.append(np.square(log_error).mean(axis=-1))
    mse=np.stack(rows)
    def compare(squared,axes):
        rmse=np.sqrt(squared.mean(axis=axes))
        return (1-rmse[...,1]/rmse[...,0]).tolist()
    # Arrange method last before averaging buildings, snapshots and source types.
    errors=mse.transpose(0,1,3,2)
    total=compare(errors,(0,1,2))
    per_building=compare(errors,(1,2))
    per_source=compare(errors,(0,1))
    days=compare(errors,(0,2))
    passed=total>=.20 and sum(v>0 for v in per_building)>=4 and min(per_source)>0
    write(D/'report.json',dict(pooled_reduction=total,per_building=per_building,per_source=per_source,
                               per_day=days,passes=passed,rmse=np.sqrt(errors.mean((0,1,2))).tolist()))
    print(total,per_building,per_source,days,passed)


if __name__=='__main__':
    if sys.argv[1]=='report':
        summarize()
    else:
        grade(sys.argv[1])
