"""Behavior tests for split/teacher provenance/zone-only replacement and retention gate."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from smart_buildings.learning import adaptive_distillation as d
from smart_buildings.learning.zone_mlp import ZoneMLPFeatureEncoder, MLPNumpyModel,train_mlp_torch
from test_zone_mlp import make_building_meta,make_obs_sequence

ROOT=Path(__file__).resolve().parents[1]

class DistillationTests(unittest.TestCase):
    def artifact(self):
        # The pinned champion is recovered locally for integration; source-only
        # fixture uses defaults and temporarily pins its real config digest.
        import hashlib
        from smart_buildings.learning import adaptive_plant_policy as m
        raw=(json.dumps(m.AdaptivePlantConfig().to_dict(),indent=2)+'\n').encode()
        src=(ROOT/'smart_buildings/learning/adaptive_plant_policy.py').read_text()
        return {'module':m,'config':m.AdaptivePlantConfig(),'source':src,'config_bytes':raw,
                'source_sha256':hashlib.sha256(src.encode()).hexdigest(),'config_sha256':hashlib.sha256(raw).hexdigest()}

    def test_wrong_teacher_rejected(self):
        with self.assertRaisesRegex(ValueError,'Wrong frozen'):d.check_teacher(self.artifact())

    def test_smoke_cannot_train(self):
        # Full validation also requires a verified teacher; reject smoke even
        # after teacher verification (the latter is covered independently).
        from unittest.mock import patch
        with TemporaryDirectory() as td,patch.object(d,'load_teacher'):
            p=Path(td);(p/'distillation_collection.json').write_text(json.dumps({'schema':d.SCHEMA,'status':'smoke_only'}))
            with self.assertRaisesRegex(ValueError,'requires complete'):list(d.iter_episodes(p))

    def test_student_only_changes_zone_actions_and_updates_history(self):
        from unittest.mock import patch
        art=self.artifact();meta=make_building_meta({'ahu_1':['room_1','room_2']})
        class Constant:
            def predict(self,x):return np.full((len(x),2),.125,np.float32)
        with patch.object(d,'check_teacher'):
            classes=d.policy_classes(art,Constant())
        teacher=classes[d.TEACHER](meta,None);student=classes['mlp_zone'](meta,None)
        obs=make_obs_sequence(meta,12)
        enc=ZoneMLPFeatureEncoder(meta);indices=enc.action_indices.ravel()
        plant=np.setdiff1d(np.arange(meta['n_continuous_action']),indices)
        for row in obs:
            a,b=teacher.get_action(row),student.get_action(row)
            np.testing.assert_array_equal(a['continuous_action'][plant],b['continuous_action'][plant])
            np.testing.assert_array_equal(a['discrete_action'],b['discrete_action'])
            np.testing.assert_array_equal(b['continuous_action'][indices],.125)
        self.assertEqual(student.action_calls,12)
        student.reset();fresh=classes['mlp_zone'](meta,None)
        a,b=student.get_action(obs[0]),fresh.get_action(obs[0])
        for key,val in a.items():np.testing.assert_array_equal(val,b[key])

    def test_temporal_sample_does_not_read_validation_future(self):
        meta=make_building_meta({'ahu_1':['room_1','room_2']})
        obs=make_obs_sequence(meta,1000)
        action=np.zeros((1000,meta['n_continuous_action']),np.float32)
        ep={'metadata':{'building_metadata':meta},'observations':obs.copy(),'continuous_actions':action}
        a,_=d.sample_episode(ep,seed=42)
        ep['observations'][800:]+=10
        b,_=d.sample_episode(ep,seed=42)
        np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1])

    def test_gate_smoke_missing_and_worst_case(self):
        pairs=d.HOLDOUT_PAIRS
        rows=[{'building':b,'weather':w,'policy':k,'steps':8640,'calls':8640,'score':.02 if k==d.TEACHER else .0205}
              for b,w in pairs for k in (d.TEACHER,'mlp_zone')]
        self.assertTrue(d.summarize(rows,pairs,8640)['retention_gate'])
        rows[-1]['score']=.03
        self.assertFalse(d.summarize(rows,pairs,8640)['retention_gate'])
        with self.assertRaisesRegex(ValueError,'Missing'):d.summarize(rows[:-1],pairs,8640)
        for r in rows:r.update(steps=288,calls=288,score=.01)
        self.assertFalse(d.summarize(rows,pairs,288)['retention_gate'])

    def test_silu_extremes_are_finite_without_overflow(self):
        from smart_buildings.learning.zone_mlp import _silu
        with np.errstate(over='raise', invalid='raise'):
            pred=_silu(np.array([-1e6,-100.,0.,100.,1e6],np.float32))
        self.assertTrue(np.isfinite(pred).all())
        np.testing.assert_allclose(pred[[0,2,4]],[0,0,1e6])

    def test_real_torch_export_and_reload(self):
        rng=np.random.default_rng(4);x=rng.normal(size=(80,26)).astype(np.float32);y=np.tanh(x[:,:2])
        m,report=train_mlp_torch(x[:60],y[:60],x[60:],y[60:],hidden_dim=8,num_blocks=1,epochs=2,batch_size=16,device='cpu',min_feature_scale=.1)
        self.assertLess(report['torch_numpy_max_abs_error'],2e-5)
        self.assertTrue((m.x_scale>=.1).all())
        with TemporaryDirectory() as td:
            p=Path(td)/'model.npz';m.save(p);np.testing.assert_array_equal(m.predict(x),MLPNumpyModel.load(p).predict(x))

    def test_standalone_notebook_cells_compile(self):
        for n in (14,15,16):
            path=next((ROOT/'notebooks'/'mlp').glob(f'{n}_*.ipynb'))
            nb=json.loads(path.read_text())
            for i,c in enumerate(nb['cells']):
                if c['cell_type']=='code':compile(''.join(c['source']),f'{path.name}:{i}','exec')
            self.assertNotIn('Submit to Competition',''.join(''.join(c['source']) for c in nb['cells']))

if __name__=='__main__':unittest.main()
