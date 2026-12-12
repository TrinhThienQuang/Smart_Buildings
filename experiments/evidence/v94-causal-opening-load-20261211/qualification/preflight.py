"""Read-only qualification checks against all known V78 panel verdicts."""
from pathlib import Path
import importlib.util,sys,ast
Q=Path(__file__).resolve().parent;R=Q.parents[3];V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
spec=importlib.util.spec_from_file_location('qualification_under_test',Q/'worker.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.check_sources();rows=[]
for path in [Q/'worker.py',Q/'driver.py']:ast.parse(path.read_text())
for stage in ['train','stress','dev']:
 path=V78/('train/full-panel.json' if stage=='train' else f'transfer/{stage}-panel.json');old=module.read(path)
 if stage=='train':
  inputs=[dict(score=r['score'],baseline=r['references']['v22'][0],aligned=r['references']['aligned'][0]) for r in old['rows']]
 else:inputs=old['rows']
 result=module.adjudicate(stage,inputs)
 assert result['passes']==old['passes']
 assert result['gain']==old['mean_gain' if stage=='train' else 'gain']
 assert result['wins']==old['wins']
 if stage!='train':assert result['worst_relative_regression']==old['worst_relative_regression'] and result['worst_loo']==old['worst_loo']
 else:assert result['worst_loo']==old['worst_loo_delta']
 rows.append(dict(stage=stage,source_panel_sha256=module.sha(path),gain=result['gain'],passes=result['passes'],original_verdict_exact=True))
first=module.case('train',0);module.validate(module.raw(first['parent_source']),first)
report=dict(passes=True,rows=rows,first_parent_raw_validation=True,manifest_sha256=module.sha(Q/'manifest.json'),script_sha256=module.sha(Path(__file__)),scope='Static source/asset bindings and exact original V78 gate/metric verdict reconstruction only. No candidate feedback or qualification is inferred.')
module.write(Q/'preflight.json',report);print(report)
