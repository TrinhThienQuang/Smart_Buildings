"""Tests for full-horizon selection, verified evidence import and cache isolation."""
from concurrent.futures import Future
import copy
import inspect
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig
from smart_buildings.learning import efficiency_experiment as exp
from smart_buildings.learning import full_reward_search as search

ROOT=Path(__file__).resolve().parents[1]


def fixture(folder):
    root=folder/"competition"
    for b,w in exp.TRAIN_PANEL:
        scenario=root/"smart_buildings/training_scenarios"/b/w
        scenario.mkdir(parents=True)
        (scenario/"config.gin").write_text("fixture simulator config")
    base=AdaptivePlantConfig.from_json(ROOT/"configs/frozen_adaptive_champion.json")
    evidence=folder/"evidence"
    runtime=evidence/"efficiency_runtime"
    learning=runtime/"smart_buildings/learning";learning.mkdir(parents=True)
    shutil.copy2(ROOT/"configs/frozen_adaptive_champion.json",runtime/"champion.json")
    for name in ("adaptive_plant_policy.py","efficient_adaptive_policy.py","efficiency_experiment.py"):
        shutil.copy2(ROOT/"smart_buildings/learning"/name,learning/name)
    manifest={**search.environment_identity(root,exp.TRAIN_PANEL),"panel":list(map(list,exp.TRAIN_PANEL)),
              "steps":8640,"seed":42,"configs":exp.candidates(base)}
    screen=evidence/"efficiency-full/screen";screen.mkdir(parents=True)
    exp.atomic_json(screen/"manifest.json",manifest)
    rows=[]
    for b,w in exp.TRAIN_PANEL:
        for name in manifest["configs"]:
            score={"champion":.02,"pressure_reset":.0196,"lead1":.024,"lead2_margin03":.023}[name]
            row={"building":b,"weather":w,"policy":name,"steps":8640,"seed":42,"score":score,
                 "comfort_loss":score*.5,"energy_loss":score*.3,"carbon_loss":score*.2}
            rows.append(row)
            exp.atomic_json(screen/f"{b}__{w}__{name}.json",{"manifest_sha256":exp.digest(screen/"manifest.json"),
                            "result":row,"result_sha256":search.json_sha(row)})
    exp.atomic_json(screen/"results.json",rows)
    exp.atomic_json(screen/"report.json",exp.summarize(rows,exp.TRAIN_PANEL,tuple(manifest["configs"]),8640))
    return root,evidence,base


class FakePool:
    jobs=[]
    def __init__(self,**kwargs):pass
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def submit(self,function,job):
        self.jobs.append(job)
        _,b,w,name,_,steps,seed=job
        score={"champion":.02,"pressure_reset":.0196,"trial_01":.016,"trial_02":.023}[name]
        f=Future();f.set_result({"building":b,"weather":w,"policy":name,"steps":steps,"seed":seed,"score":score})
        return f


class FullRewardSearchTests(unittest.TestCase):
    def test_candidates_are_deterministic_bounded_and_exclude_lead(self):
        a=search.candidate_configs(AdaptivePlantConfig(),8)
        self.assertEqual(a,search.candidate_configs(AdaptivePlantConfig(),8))
        self.assertEqual(len(a),10)
        for name,cfg in a.items():
            if name=="champion":continue
            self.assertEqual(cfg["efficiency"]["lead_steps"],0)
            self.assertTrue(cfg["efficiency"]["pressure_reset"])
            if name.startswith("trial"):
                for field,lo,hi in search.SEARCH_SPECS:
                    self.assertTrue(lo<=cfg["plant"][field]<=hi)
        for field,lo,hi in search.SEARCH_SPECS:
            bins={int(8*(cfg["plant"][field]-lo)/(hi-lo)) for name,cfg in a.items() if name.startswith("trial")}
            self.assertEqual(bins,set(range(8)))

    def test_evidence_receipt_corruption_is_rejected(self):
        with TemporaryDirectory() as tmp:
            _,evidence,base=fixture(Path(tmp))
            self.assertEqual(len(search.load_evidence(evidence,base)["rows"]),20)
            receipt=evidence/"efficiency-full/screen/building_train_1__fairbanks_1__pressure_reset.json"
            data=json.loads(receipt.read_text());data["result"]["score"]=.001
            receipt.write_text(json.dumps(data))
            with self.assertRaises(ValueError):search.load_evidence(evidence,base)

    def test_cache_separates_parameters_seed_horizon_and_environment(self):
        with TemporaryDirectory() as tmp:
            cache=search.EpisodeCache(tmp,{"runner_sha256":"source-a"})
            cfg={"plant":{"ki":.02},"efficiency":None}
            row={"building":"b","weather":"w","policy":"champion","steps":8640,"seed":42,"score":.02}
            cache.write(row,cfg,{"kind":"fixture"})
            self.assertIsNotNone(cache.read("b","w",cfg,8640,42))
            for steps,seed in ((288,42),(8640,43)):
                self.assertIsNone(cache.read("b","w",cfg,steps,seed))
            self.assertIsNone(cache.read("b","w",{"plant":{"ki":.03},"efficiency":None},8640,42))
            other=search.EpisodeCache(tmp,{"runner_sha256":"source-b"})
            self.assertIsNone(other.read("b","w",cfg,8640,42))
            receipt=next(Path(tmp).glob("*.json"));value=json.loads(receipt.read_text());value["result"]["score"]=.001
            receipt.write_text(json.dumps(value))
            with self.assertRaises(ValueError):cache.read("b","w",cfg,8640,42)

    def test_full_selection_reuses_baselines_never_touches_validation_and_resumes(self):
        with TemporaryDirectory() as tmp,patch.object(search,"ProcessPoolExecutor",FakePool):
            FakePool.jobs=[]
            root,evidence,base=fixture(Path(tmp))
            out=Path(tmp)/"search"
            report=search.run_search(root,out,base,evidence_root=evidence,trials=2)
            self.assertTrue(report["evidence_reused"])
            self.assertEqual(report["selected"],"trial_01")
            self.assertEqual(len(FakePool.jobs),10)
            self.assertTrue(all(job[1] in ("building_train_1","building_train_2","building_train_4","building_train_5")
                                and job[5]==8640 for job in FakePool.jobs))
            count=len(FakePool.jobs)
            again=search.run_search(root,out,base,evidence_root=evidence,trials=2)
            self.assertEqual(again["selected"],"trial_01")
            self.assertEqual(len(FakePool.jobs),count)
            with self.assertRaisesRegex(ValueError,"changed"):
                search.run_search(root,out,base,evidence_root=evidence,trials=3)

    def test_smoke_cannot_select_and_full_evidence_is_not_used_for_288(self):
        with TemporaryDirectory() as tmp,patch.object(search,"ProcessPoolExecutor",FakePool):
            FakePool.jobs=[]
            root,evidence,base=fixture(Path(tmp))
            report=search.run_search(root,Path(tmp)/"smoke",base,evidence_root=evidence,mode="smoke")
            self.assertIsNone(report["selected"])
            self.assertFalse(report["evidence_reused"])
            self.assertTrue(all(job[5]==288 for job in FakePool.jobs))

    def test_seed_or_environment_change_recomputes_baselines(self):
        for changed in ("seed","environment"):
            with self.subTest(changed=changed),TemporaryDirectory() as tmp,patch.object(search,"ProcessPoolExecutor",FakePool):
                FakePool.jobs=[]
                root,evidence,base=fixture(Path(tmp))
                environment=search.environment_identity(root,exp.TRAIN_PANEL)
                if changed=="environment":environment["python"]="different-runtime"
                with patch.object(search,"environment_identity",return_value=environment):
                    report=search.run_search(root,Path(tmp)/"search",base,evidence_root=evidence,trials=2,
                                             seed=43 if changed=="seed" else 42)
                self.assertFalse(report["evidence_reused"])
                self.assertEqual(len([job for job in FakePool.jobs if job[3] in ("champion","pressure_reset")]),10)

    def test_generated_notebook_compiles_and_has_full_horizon_validation(self):
        sys.path.insert(0,str(ROOT/"scripts"))
        import build_full_reward_notebook as builder
        nb=builder.build()
        for cell in nb["cells"]:
            if cell["cell_type"]=="code":compile("".join(cell["source"]),cell["id"],"exec")
        validation="".join(next(c for c in nb["cells"] if c["id"]=="frozen-validation")["source"])
        self.assertIn('"steps":8640',validation)
        self.assertIn('validate_bundle(bundle)',validation)


if __name__=="__main__":unittest.main()
