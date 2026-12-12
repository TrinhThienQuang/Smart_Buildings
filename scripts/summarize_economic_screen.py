#!/usr/bin/env python3
"""Print observed short-horizon results without calling them full scores."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
for path in sorted((root/'results/economic-thermal-20261208').glob('screen-*/summary.json')):
    r=json.loads(path.read_text())
    print(f"{path.parent.name:42} {r['score']:.9f} comfort={r['comfort_loss']:.9f} energy={r['energy_loss']:.9f} carbon={r['carbon_loss']:.9f}")
