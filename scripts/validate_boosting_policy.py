"""Compare an exported Boosting zone policy with pid_water on reserved buildings.

This file is embedded/exported by notebook 07 (`07_train_boosting.ipynb`). Use
the verified source snapshot as `--source-root` and the notebook's output folder
as `--model-dir`.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', required=True, type=Path)
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=8640)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--pairs', default='[["building_train_7","fairbanks_7"],["building_train_8","phoenix_4"]]')
    args = parser.parse_args()
    source, model_dir, output = args.source_root.resolve(), args.model_dir.resolve(), args.output.resolve()
    pairs = json.loads(args.pairs)
    if not 1 <= args.steps <= 8640 or not pairs or len({tuple(p) for p in pairs}) != len(pairs):
        raise ValueError('Invalid validation horizon or duplicate/empty scenarios')
    configs = []
    for building, weather in pairs:
        if building not in {'building_train_7', 'building_train_8'}:
            raise ValueError('Simulator validation must use reserved buildings 7/8')
        if not isinstance(weather, str) or not weather or weather in {'.', '..'} or any(c in weather for c in ('/', '\\', ':')):
            raise ValueError('Validation weather must be one scenario name')
        building_root = source / 'smart_buildings/training_scenarios' / building
        config = (building_root / weather).resolve()
        if not config.is_relative_to(building_root) or not (config / 'config.gin').is_file():
            raise ValueError('Missing/unsafe validation scenario')
        configs.append(config)
    training = json.loads((model_dir / 'training_report.json').read_text(encoding='utf-8'))
    actual_source_sha = digest(source / 'source_manifest.json')
    expected_source_sha = training.get('source_manifest_sha256')
    if expected_source_sha is not None and actual_source_sha != expected_source_sha:
        raise ValueError('Validation source differs from collected dataset')
    source_manifest = json.loads((source / 'source_manifest.json').read_text(encoding='utf-8'))
    for relative, expected in source_manifest['files'].items():
        file = (source / relative).resolve()
        if not file.is_relative_to(source) or digest(file) != expected:
            raise ValueError(f'Invalid source file: {relative}')
    for name in ('zone_boosting.npz', 'learned_zone_boosting_policy.py'):
        if digest(model_dir / name) != training['artifact_hashes'][name]:
            raise ValueError(f'Changed model artifact: {name}')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose a new validation output directory')
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(model_dir))
    sys.path.insert(0, str(source))
    import numpy as np
    from smart_buildings import evaluate
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from learned_zone_boosting_policy import LearnedZoneBoostingPolicy

    instances = []

    class Candidate(LearnedZoneBoostingPolicy):
        def __init__(self, metadata, action_spec):
            super().__init__(metadata, action_spec, model_path=model_dir / 'zone_boosting.npz')
            instances.append(self)

    rows = []
    for (building, weather), config in zip(pairs, configs):
        for key, policy in [('pid_water', PIDWaterResetPolicy), ('boosting_zone', Candidate)]:
            random.seed(args.seed)
            np.random.seed(args.seed)
            summary = evaluate.evaluate_policy_for_config(
                output / building / weather, config, key, policy, args.steps)
            if summary['total_steps'] != args.steps:
                raise ValueError('Incomplete simulator episode')
            returned = float(summary['total_reward'])
            if not np.isfinite(returned):
                raise ValueError('Nonfinite simulator reward')
            candidate = instances[-1] if key == 'boosting_zone' else None
            rows.append({'building': building, 'weather': weather, 'policy': key,
                         'steps': args.steps, 'total_reward': returned,
                         'absolute_mean_reward': abs(returned / args.steps),
                         'prediction_steps': candidate.prediction_steps if candidate else 0,
                         'fallback_steps': candidate.fallback_steps if candidate else 0})
    scores = {policy: float(np.mean([r['absolute_mean_reward'] for r in rows if r['policy'] == policy]))
              for policy in ('pid_water', 'boosting_zone')}
    report = {'schema_version': 1, 'status': 'full_holdout_subset' if args.steps == 8640 else 'smoke_only',
              'metric': 'mean_absolute_per_scenario_mean_reward', 'lower_is_better': True,
              'leaderboard_submission': False, 'steps_per_episode': args.steps,
              'seed': args.seed, 'scenarios': pairs, 'scores': scores, 'rows': rows,
              'source_manifest_sha256': actual_source_sha,
              'dataset_format': training.get('dataset_format', 'collection_manifest'),
              'model_sha256': digest(model_dir / 'zone_boosting.npz')}
    report['candidate_better_on_this_subset'] = (
        scores['boosting_zone'] < scores['pid_water'] if args.steps == 8640 else None)
    (output / 'validation_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    with (output / 'validation_results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
