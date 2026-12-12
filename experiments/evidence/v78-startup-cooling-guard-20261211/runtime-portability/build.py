"""Assemble standalone controller code for technical testing only, not a notebook."""
from pathlib import Path
import sys,ast,hashlib,json
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path(__file__).resolve().parent;V78=D.parent
sys.path[:0]=[str(R/'scripts'),str(R)]
from build_economic_submission import economic_source
sources=[]
source=economic_source('VacancyAwareThermalPolicy')
for name in ['adaptive_plant_policy','thermal_load_policy','thermal_fast_policy','economic_thermal_policy','night_band_thermal_policy','ramped_thermal_policy','stored_cooling_policy','vacancy_aware_thermal_policy']:
 sources.append(R/f'smart_buildings/learning/{name}.py')
extra=[R/f'smart_buildings/learning/{name}.py' for name in ['aligned_band_policy','calibrated_margin_policy','heating_timing_policy','pressure_frontier_policy','joint_energy_policy','timed_vacant_floor_policy','selective_recovery_policy','layout_recovery_policy']]+[V78/'startup_cooling_guard_policy.py']
for path in extra:
 text=path.read_text();lines=text.splitlines(keepends=True)
 text=''.join(line for line in lines if not line.startswith(('from __future__ import','from smart_buildings.','from startup_cooling_guard_policy ')))
 source+='\n'+text;sources.append(path)
source+='\nFROZEN_CONFIG = '+repr(json.loads((R/'configs/frozen_adaptive_champion.json').read_text()))+'\n'
source+='FROZEN_OPTIONS = '+repr(json.loads((R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json').read_text())['options'])+'\n'
source+='RECOVERY_MODEL = '+repr(json.loads((R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json').read_text()))+'\n'
source+='\ndef make_policy(metadata, action_spec=None):\n    return StartupCoolingGuardPolicy(metadata,action_spec,FROZEN_CONFIG,recovery_model=RECOVERY_MODEL,**FROZEN_OPTIONS)\n'
imports=[]
for node in ast.walk(ast.parse(source)):
 if isinstance(node,ast.Import):imports.extend(n.name for n in node.names)
 elif isinstance(node,ast.ImportFrom):imports.append(node.module)
assert set(imports)<={'__future__','numpy','collections','dataclasses','typing','math','json','pathlib','re'},imports
compile(source,'standalone_core.py','exec')
(D/'standalone_core.py').write_text(source)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
bindings={str(p):sha(p) for p in sources+[Path(__file__),R/'scripts/build_economic_submission.py',R/'scripts/build_thermal_submission.py',D/'standalone_core.py',R/'configs/frozen_adaptive_champion.json',R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json',R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json']}
(D/'source-manifest.json').write_text(json.dumps(bindings,indent=2)+'\n')
print('Standalone technical core',len(source),sorted(set(imports)))
