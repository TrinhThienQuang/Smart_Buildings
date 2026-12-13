"""Submission gate must verify complete paired results and the selected config."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_efficiency_notebooks as builder


class EfficiencyNotebookTests(unittest.TestCase):
    def setUp(self):
        source = builder.standalone_source()
        self.module = types.ModuleType("tested_efficiency_submission")
        sys.modules[self.module.__name__] = self.module
        self.source_sha = hashlib.sha256(source.encode()).hexdigest()
        exec(compile(source + "\n" + builder.bundle_loader(self.source_sha), "submission.py", "exec"), self.module.__dict__)

    def tearDown(self):
        sys.modules.pop(self.module.__name__, None)

    def bundle(self):
        candidate = {"plant": self.module.AdaptivePlantConfig().to_dict(), "efficiency": {"lead_steps": 1.}}
        pairs = self.module.EXPECTED_PAIRS
        return {"schema": "efficient-adaptive-submission-v1", "selected": "lead1", "candidate": candidate,
                "source_sha256": self.source_sha, "champion_sha256": builder.CHAMPION_SHA,
                "validation_manifest": {"steps": 8640, "panel": list(map(list, pairs)),
                                        "configs": {"lead1": candidate, "champion": {"plant":self.module.EXPECTED_CHAMPION_CONFIG,"efficiency":None}},
                                        "runtime_sources": self.module.EXPECTED_RUNTIME_HASHES,
                                        "runner_sha256": self.module.EXPECTED_RUNNER_SHA},
                "validation_rows": [{"building": b, "weather": w, "policy": key, "steps": 8640,
                                     "score": .02 if key == "champion" else .018}
                                    for b, w in pairs for key in ("champion", "lead1")]}

    def test_valid_bundle_and_reject_smoke_or_missing_or_regression(self):
        bundle = self.bundle()
        self.assertEqual(self.module.validate_bundle(bundle), bundle["candidate"])
        for mutation in ("steps", "missing", "regression", "config", "hash"):
            changed = copy.deepcopy(bundle)
            if mutation == "steps": changed["validation_rows"][0]["steps"] = 288
            if mutation == "missing": changed["validation_rows"].pop()
            if mutation == "regression": changed["validation_rows"][1]["score"] = .025
            if mutation == "config": changed["candidate"] = {**changed["candidate"], "efficiency": {"lead_steps": 2.}}
            if mutation == "hash": changed["source_sha256"] = "wrong"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.module.validate_bundle(changed)

    def test_both_generated_notebooks_compile(self):
        for notebook in builder.build():
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), cell["id"], "exec")
        for name in ("18_optimize_efficiency.ipynb", "19_submit_efficiency.ipynb"):
            notebook = json.loads((ROOT / "notebooks" / "thermal_control" / name).read_text())
            self.assertTrue(all(cell.get("outputs", []) == [] for cell in notebook["cells"]))


if __name__ == "__main__":
    unittest.main()
