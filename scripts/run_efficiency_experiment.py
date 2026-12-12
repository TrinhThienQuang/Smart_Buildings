#!/usr/bin/env python3
"""Run local full-horizon controller research; Kaggle notebook uses the same runner."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from smart_buildings.learning.adaptive_plant_policy import AdaptivePlantConfig
    from smart_buildings.learning.efficiency_experiment import TRAIN_PANEL, candidates, run
    from smart_buildings.learning.mlp_ablation import HOLDOUT_PAIRS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--champion", type=Path, default=ROOT / "configs/frozen_adaptive_champion.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "screen", "validate"), default="screen")
    parser.add_argument("--candidate", choices=("pressure_reset", "lead1", "lead2_margin03"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    configs = candidates(AdaptivePlantConfig.from_json(args.champion))
    if args.mode == "validate" and args.candidate is None:
        parser.error("Select --candidate from the full-horizon train screen first")
    if args.candidate is not None:
        configs = {key: configs[key] for key in ("champion", args.candidate)}
    panel = HOLDOUT_PAIRS if args.mode == "validate" else TRAIN_PANEL
    if args.mode == "smoke":
        panel = panel[:1]
    report = run(args.root, args.output, panel, configs, steps=288 if args.mode == "smoke" else 8640, workers=args.workers)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
