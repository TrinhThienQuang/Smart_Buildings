"""Screen RLS adaptation on issued commands, without a new physical rollout.

The two alternatives change only the forgetting coefficient. Training case
forecast errors can select a subsequent physical experiment, never a notebook.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib
import json
from pathlib import Path
import sys
import types
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/evidence/v96-online-adaptation-20261211'
SOURCE = ROOT / 'experiments/evidence/final24-local-audit-20261211/frozen_controller.py'
CASES = [
    ('building_train_1', 'fairbanks_1', 'submission28-adaptive-opening-20261211/screen-adaptive-building_train_1-fairbanks_1'),
    ('building_train_1', 'phoenix_5', 'submission27-opening-reserve-20261211/screen-reserve-building_train_1-phoenix_5'),
    ('building_train_2', 'singapore_1', 'submission27-opening-reserve-20261211/screen-reserve-building_train_2-singapore_1'),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(coefficient):
    source = SOURCE.read_text()
    # These are exactly the RLS gain denominator and covariance decay.
    assert source.count('.998') == 2
    source = source.replace('.998', repr(coefficient))
    name = 'adaptation_' + str(coefficient).replace('.', '_')
    result = types.ModuleType(name)
    sys.modules[name] = result
    exec(compile(source, name, 'exec'), result.__dict__)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = OUT / 'forecast-screen.json'
    if report.exists():
        raise FileExistsError(report)
    coefficients = [.998, .99, .9995]
    protocol = dict(
        hypothesis='A shorter or longer adaptation memory can improve the local thermal model under changing thermal mass/load.',
        coefficients=coefficients, selection_cases=[list(x[:2]) for x in CASES],
        primary='One-step forecast RMSE during observed comfort or preparation, after the first 288 calls.',
        selection_rule='At least 5% pooled RMSE reduction, improve at least two of three cases, no case RMSE regression over 10%.',
        next_step='Only the best passing coefficient gets an official paired physical reward screen. Forecasts are not score gains.',
        frozen_source_sha256=sha(SOURCE), script_sha256=sha(Path(__file__)),
        input_scope='Past participant observations and actual issued commands. Later sensor readings are grading labels only.',
        submission_modified=False, kaggle_score=False)
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    variants = {v: module(v) for v in coefficients}
    rows = []
    for building, weather, profile in CASES:
        base = ROOT / 'experiments/evidence' / profile
        receipt = json.loads(base.with_suffix('.json').read_text())
        assert receipt['raw_sha256'] == sha(base.with_suffix('.npz'))
        meta = json.loads((ROOT / f'results/vacancy-thermal-20261208/full-{building}-{weather}/metadata.json').read_text())['meta']
        with np.load(base.with_suffix('.npz'), allow_pickle=False) as raw:
            obs, actions, discrete = raw['observations'], raw['actions'], raw['discrete']
        n = len(actions)
        for coefficient, mod in variants.items():
            policy = mod.ThermalLoadPolicy(meta, None, mod.FROZEN_CONFIG)
            sums = {'all': [0., 0], 'active': [0., 0], 'opening': [0., 0]}
            phase = 0
            for tick in range(n):
                current = obs[tick].astype(float)
                temperature = current[policy.t_indices] * policy._zone_std + policy._zone_mean
                now, free = policy._update(temperature)
                command = dict(continuous_action=actions[tick], discrete_action=discrete[tick])
                g, supply, coil = policy._physical(command, current, now)
                b = policy.theta[:, 1]/1000.
                prediction = (free + b*(coil+g*supply))/(1.+b*g)
                comfort = current[policy.comfort_now_idx] > .5
                soon = current[policy.comfort_soon_idx] > .5
                phase = phase+1 if comfort else 0
                if tick >= 288 and tick+2 < len(obs):
                    actual = obs[tick+2, policy.t_indices].astype(float)*policy._zone_std + policy._zone_mean
                    error = actual-prediction
                    for group, take in [('all', True), ('active', comfort or soon), ('opening', 1 <= phase <= 36)]:
                        if take:
                            sums[group][0] += float(error@error)
                            sums[group][1] += len(error)
                policy.history.append((command, current))
            row = dict(pair=[building, weather], coefficient=coefficient,
                       metrics={k:dict(sse=v[0], count=v[1], rmse=float(np.sqrt(v[0]/v[1]))) for k,v in sums.items()},
                       source_sha256=receipt['raw_sha256'])
            rows.append(row)
            print(json.dumps(dict(pair=row['pair'], coefficient=coefficient,
                                  rmse=row['metrics']['active']['rmse'])), flush=True)
    comparisons = []
    baseline = [r for r in rows if r['coefficient'] == .998]
    total_sse = sum(r['metrics']['active']['sse'] for r in baseline)
    for coefficient in coefficients[1:]:
        selected = [r for r in rows if r['coefficient'] == coefficient]
        relative = [1-r['metrics']['active']['rmse']/b['metrics']['active']['rmse'] for r,b in zip(selected, baseline)]
        gain = 1-np.sqrt(sum(r['metrics']['active']['sse'] for r in selected)/total_sse)
        comparisons.append(dict(coefficient=coefficient, pooled_rmse_gain=float(gain),
                                case_gains=relative, passes=bool(gain >= .05 and sum(g>0 for g in relative)>=2 and min(relative)>=-.1)))
    result = dict(rows=rows, comparisons=comparisons, protocol_sha256=sha(OUT/'protocol.json'),
                  scope='Forecast screening on three reused training cases; not controller reward or Kaggle evidence.')
    report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(comparisons), flush=True)


if __name__ == '__main__':
    main()
