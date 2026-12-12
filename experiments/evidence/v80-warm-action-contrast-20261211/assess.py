"""Rebuild fixed contrast gates from saved per-room prediction errors."""
import hashlib
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name,digest in json.loads((D/'manifest.json').read_text()).items():
    assert sha(name) == digest,name
results = {}
all_errors = {key:[] for key in ('raw','full','ablation')}
for weather in ('phoenix_3','singapore_7'):
    receipt = json.loads((D/f'{weather}.json').read_text())
    assert receipt['verified_baseline_branches'] and len(receipt['rows']) == 4
    errors = {key:[] for key in all_errors}
    truths = []
    for row in receipt['rows']:
        file = D/f'{weather}-{row["origin"]}-{row["scale"]}.npz'
        with np.load(file) as z:
            truths.append(z['contrast'])
            for key in errors:
                value = z[key]
                assert np.isfinite(value).all()
                assert float(np.sqrt(np.mean(value**2))) == row['metrics'][key]
                errors[key].append(value)
                all_errors[key].append(value)
    metrics = {key:float(np.sqrt(np.mean(np.concatenate(value)**2))) for key,value in errors.items()}
    results[weather] = dict(metrics=metrics,gain=1-metrics['full']/metrics['raw'],
                            response_rms=float(np.sqrt(np.mean(np.concatenate(truths)**2))))
pooled = {key:float(np.sqrt(np.mean(np.concatenate(value)**2))) for key,value in all_errors.items()}
gain = 1-pooled['full']/pooled['raw']
checks = dict(pooled_gain_at_least10pct=gain>=.10,
              each_geometry_improves=all(row['gain']>0 for row in results.values()),
              each_response_over001k=all(row['response_rms']>=.01 for row in results.values()))
report = dict(geometries=results,pooled_rmse=pooled,pooled_gain=gain,checks=checks,
              passes=all(checks.values()),contrasts=8,scope='Two origins per warm geometry and two damper alternatives only. Reused normal profiles, frozen model, isolated matched action responses. No closed-loop score or broad ranking qualification.',
              verifier_sha256=sha(Path(__file__)),files={p.name:sha(p) for p in D.iterdir() if p.suffix in ('.npz','.json') and p.name!='report.json'})
(D/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({key:value for key,value in report.items() if key!='files'},indent=2))
