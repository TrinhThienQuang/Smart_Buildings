import json,subprocess
from pathlib import Path
rows=[]
for name in ['v27-filtered-mass-20261210','v27-filtered-mass-stress-20261210']:
 d=Path('experiments/evidence')/name
 output=d/'forecast_report_ulp_verified.json'
 subprocess.run(['.venv/bin/python','scripts/evaluate_filtered_mass.py','--protocol',str(d/'protocol.json'),'--output',str(output)],check=True)
 old=json.loads((d/'forecast_report.json').read_text());new=json.loads(output.read_text())
 assert old['rows']==new['rows'] and old['assessment']==new['assessment'] and old['passes_model_gate']==new['passes_model_gate']
 rows.append({'directory':str(d),'model_metrics_and_gate_exactly_unchanged':True,'new_verified_report':str(output)})
Path('experiments/evidence/v27-verifier-precision-20261210/recheck_receipt.json').write_text(json.dumps({'rows':rows},indent=2))
