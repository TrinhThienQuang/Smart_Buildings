"""Compare standalone submission actions to validated wrapper; reject wrong bundles."""
import ast
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from build_distilled_submission import build_policy_source,build_notebook,MODEL_SHA,CONFIG_SHA,POLICY_SHA,FEATURE_SHA
from smart_buildings.learning import adaptive_distillation as d
from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig
from test_zone_mlp import make_building_meta,make_obs_sequence,make_random_mlp


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
        self.mod=types.ModuleType('standalone_distilled_test');sys.modules[self.mod.__name__]=self.mod
        exec(compile(build_policy_source(),'standalone.py','exec'),self.mod.__dict__)
        teacher=self.root/'teacher';teacher.mkdir()
        (teacher/'adaptive_plant_policy.py').write_text((ROOT/'smart_buildings/learning/adaptive_plant_policy.py').read_text())
        (teacher/'best_config.json').write_text(json.dumps(AdaptivePlantConfig().to_dict()))
        make_random_mlp().save(self.root/'zone_mlp.npz')
        # Fixture artifacts have real hashes but are not the actual Kaggle V5
        # weights. Override pins only in this isolated test module.
        self.mod.EXPECTED_MODEL_SHA256=self.mod.digest(self.root/'zone_mlp.npz')
        self.mod.EXPECTED_CONFIG_SHA256=self.mod.digest(teacher/'best_config.json')
        self.report={'schema':d.SCHEMA,'status':'trained_not_closed_loop_validated',
                     'model_sha256':self.mod.EXPECTED_MODEL_SHA256,
                     'teacher_config_sha256':self.mod.EXPECTED_CONFIG_SHA256,
                     'teacher_source_sha256':POLICY_SHA,'feature_source_sha256':FEATURE_SHA}
        self.write_report()
    def write_report(self):
        (self.root/'distillation_training.json').write_text(json.dumps(self.report))
    def tearDown(self):self.temp.cleanup()

    def test_production_pins_and_pure_numpy_code(self):
        ns={};module=types.ModuleType('production_pin_check');sys.modules[module.__name__]=module
        exec(compile(build_policy_source(),'production.py','exec'),module.__dict__)
        self.assertEqual(module.EXPECTED_MODEL_SHA256,MODEL_SHA)
        self.assertEqual(module.EXPECTED_CONFIG_SHA256,CONFIG_SHA)
        self.assertEqual(module.EXPECTED_POLICY_SHA256,POLICY_SHA)
        tree=ast.parse(build_policy_source())
        imports=[n.module if isinstance(n,ast.ImportFrom) else n.names[0].name for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom))]
        self.assertFalse(any(p and p.split('.')[0] in {'torch','pandas','smart_buildings'} for p in imports))

    def test_standalone_actions_equal_validation_on_same_observations(self):
        bundle=self.mod.load_bundle(self.root)
        art={'module':bundle['module'],'config':bundle['config']}
        with patch.object(d,'check_teacher'):
            cls=d.policy_classes(art,bundle['model'])['mlp_zone']
        meta=make_building_meta({'ahu_1':['room_1','room_2'],'ahu_2':['room_3']})
        a=cls(meta,None);b=self.mod.make_controller(bundle,meta,None)
        for obs in make_obs_sequence(meta,30):
            aa,bb=a.get_action(obs),b.get_action(obs)
            for k in aa:np.testing.assert_array_equal(aa[k],bb[k])
        a.reset();b.reset()
        aa,bb=a.get_action(make_obs_sequence(meta,1)[0]),b.get_action(make_obs_sequence(meta,1)[0])
        for k in aa:np.testing.assert_array_equal(aa[k],bb[k])

    def test_wrong_model_metadata_and_tampered_weights_rejected(self):
        self.report['model_sha256']='0'*64;self.write_report()
        with self.assertRaisesRegex(ValueError,'Not the validated'):self.mod.load_bundle(self.root)
        self.report['model_sha256']=self.mod.EXPECTED_MODEL_SHA256;self.write_report()
        with (self.root/'zone_mlp.npz').open('ab') as f:f.write(b'tampered')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):self.mod.load_bundle(self.root)

    def test_tampered_teacher_and_ambiguous_inputs_rejected(self):
        file=self.root/'teacher/adaptive_plant_policy.py';file.write_text(file.read_text()+'\n# changed')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):self.mod.load_bundle(self.root)
        folder=self.root/'other';folder.mkdir();(folder/'distillation_training.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'exactly one'):self.mod.load_bundle(self.root)

    def test_gateway_adapter_uses_same_controller(self):
        server=''.join(build_notebook()['cells'][2]['source'])
        server=server.replace("load_bundle('/kaggle/input')",f'load_bundle({str(self.root)!r})')
        server=server.replace('/kaggle/working/mlp_submission_identity.json',str(self.root/'identity.json'))
        meta=make_building_meta({'ahu_1':['room_1','room_2']})
        module=types.ModuleType('kaggle_evaluation');seen=[]
        class Policy:
            def __init__(self,metadata,action_spec):pass
        class Server:
            def __init__(self,cls):self.cls=cls
            def run(self,competition_data_folder):
                controller=self.cls(meta,None)
                reference=self_outer.mod.make_controller(self_outer.mod.load_bundle(self_outer.root),meta,None)
                for obs in make_obs_sequence(meta,5):
                    a,b=controller.get_action(obs),reference.get_action(obs)
                    for k in a:np.testing.assert_array_equal(a[k],b[k])
                seen.append(True)
        self_outer=self
        module.smart_buildings_inference_server=types.SimpleNamespace(Policy=Policy,SmartBuildingsInferenceServer=Server)
        with patch.dict(sys.modules,{'kaggle_evaluation':module}):exec(compile(server,'gateway.py','exec'),self.mod.__dict__)
        self.assertEqual(seen,[True]);self.assertTrue((self.root/'identity.json').is_file())

if __name__=='__main__':unittest.main()
