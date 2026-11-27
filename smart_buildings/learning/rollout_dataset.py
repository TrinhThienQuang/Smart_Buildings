"""Strict reading of notebook02 datasets and leakage-aware temporal indices."""
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import numpy as np

TRAIN_BUILDINGS = {'building_train_1', 'building_train_2', 'building_train_4', 'building_train_5'}
ZONE_TARGETS = ('supply_air_damper_percentage_command', 'reheat_valve_percentage_command')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def safe_child(root, relative):
    part = PurePosixPath(relative)
    if part.is_absolute() or '..' in part.parts or '\\' in relative or ':' in relative:
        raise ValueError('Unsafe dataset relative path')
    result = (Path(root) / Path(*part.parts)).resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError('Dataset path escapes root')
    return result


def find_collection(input_root, explicit=None):
    if explicit is not None:
        root = Path(explicit)
        if not (root / 'collection_manifest.json').is_file():
            raise ValueError('DATASET_INPUT must contain collection_manifest.json')
        return root
    candidates = [p.parent for p in Path(input_root).rglob('collection_manifest.json')
                  if read_json(p).get('purpose') == 'train-starter']
    if len(candidates) != 1:
        raise ValueError(f'Expected one train-starter dataset; found {len(candidates)}. Set DATASET_INPUT explicitly; attach notebook02 full output.')
    return candidates[0]


def temporal_indices(steps, train_fraction=.8, purge_steps=288, stride=1):
    if not 0 < train_fraction < 1 or purge_steps < 0 or stride < 1 or int(stride) != stride or int(purge_steps) != purge_steps:
        raise ValueError('Invalid temporal split parameters')
    cut = int(steps * train_fraction)
    fit = np.arange(0, max(0, cut-int(purge_steps)), int(stride))
    valid = np.arange(cut, steps, int(stride))
    if not len(fit) or not len(valid):
        raise ValueError('Episode too short for this temporal split/purge gap')
    return fit, valid


def load_collection(root, expected_steps=8640, expected_commit=None):
    root = Path(root)
    manifest = read_json(root / 'collection_manifest.json')
    if manifest.get('schema_version') != 1 or manifest.get('purpose') != 'train-starter':
        raise ValueError('Training requires train-starter output, not smoke-only')
    source = read_json(root / 'source_manifest.json')
    identity = {'source_commit': source.get('source_commit'),
                'source_manifest_sha256': sha256(root / 'source_manifest.json')}
    if source.get('bundle_type') != 'smart-buildings-source' or source.get('schema_version') != 1 or read_json(root / 'collection_source.json') != identity or any(manifest.get(k) != v for k, v in identity.items()):
        raise ValueError('Collection source identity mismatch')
    if expected_commit is not None and identity['source_commit'] != expected_commit:
        raise ValueError('Unexpected source commit')
    if read_json(root / 'collection_environment.json') != manifest.get('environment'):
        raise ValueError('Collection evaluator environment mismatch')
    entries = manifest.get('train', [])
    if not entries or len(entries) != manifest.get('full_train_episodes'):
        raise ValueError('Invalid train episode count')
    episodes, seen = [], set()
    for entry in entries:
        building, weather = entry['building'], entry['weather']
        if building not in TRAIN_BUILDINGS:
            raise ValueError(f'Not an allowed train building: {building}')
        pair = (building, weather)
        if pair in seen:
            raise ValueError('Duplicate train episode')
        seen.add(pair)
        relative = f'train/{building}/{weather}/pid_water'
        if entry['relative_directory'] != relative:
            raise ValueError('Unexpected episode relative directory')
        folder = safe_child(root, relative)
        meta = read_json(folder / 'rollout_metadata.json')
        if (meta.get('building'), meta.get('weather'), meta.get('policy_key')) != (*pair, 'pid_water') or meta.get('schema_version') != 1:
            raise ValueError('Episode metadata scenario/policy mismatch')
        steps = entry['steps']
        if steps != expected_steps or meta.get('num_steps') != steps or meta.get('requested_steps') != steps:
            raise ValueError('Episode steps/horizon mismatch or incomplete output')
        config = f'smart_buildings/training_scenarios/{building}/{weather}/config.gin'
        for key, file in [('evaluate_sha256', 'smart_buildings/evaluate.py'), ('config_gin_sha256', config)]:
            if file not in source['files'] or meta.get('source', {}).get(key) != source['files'][file]:
                raise ValueError('Episode source file hash mismatch')
        bm = meta['building_metadata']
        shapes = {'observations': (steps, len(bm['observation_field_names'])),
                  'continuous_actions': (steps, bm['n_continuous_action']),
                  'discrete_actions': (steps, bm['n_discrete_action']),
                  'rewards': (steps,), 'step': (steps,), 'terminated': (steps,), 'truncated': (steps,)}
        with np.load(folder / 'rollout.npz', allow_pickle=False) as stored:
            for name, shape in shapes.items():
                if stored[name].shape != shape or stored[name].dtype.kind not in 'fiub' or not np.isfinite(stored[name]).all():
                    raise ValueError(f'Invalid rollout array: {name}')
            if not np.array_equal(stored['step'], np.arange(steps)) or np.any(np.abs(stored['continuous_actions']) > 1) or not np.isin(stored['discrete_actions'], [0, 1]).all():
                raise ValueError('Invalid rollout steps/actions')
            if np.any(stored['terminated'][:-1]) or np.any(stored['truncated'][:-1]):
                raise ValueError('Episode contains an internal terminal boundary')
            rewards = stored['rewards'].copy()
            obs, actions = stored['observations'].copy(), stored['continuous_actions'].copy()
        summary = read_json(folder / 'summary.json')
        if summary['total_steps'] != steps or not np.isclose(summary['total_reward'], rewards.sum(), rtol=1e-12, atol=1e-12):
            raise ValueError('Episode reward summary mismatch')
        with (folder / 'timeseries.csv').open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != steps or not np.array_equal(rewards, [float(row['reward']) for row in rows]):
            raise ValueError('Episode reward alignment mismatch')
        fields = meta['action_fields']['continuous_actions']
        if len(fields) != bm['n_continuous_action']:
            raise ValueError('Invalid action field count')
        used = set()
        for device, mapping in bm['zone_action_indices'].items():
            for target in ZONE_TARGETS:
                index = mapping[target]
                if not isinstance(index, int) or not 0 <= index < len(fields) or index in used or fields[index] != {'device': device, 'setpoint': target}:
                    raise ValueError('Zone action label mapping mismatch')
                used.add(index)
        occupancy = [float(row['occupancy']) for row in rows]
        episodes.append({'entry': entry, 'metadata': meta, 'observations': obs,
                         'continuous_actions': actions, 'occupancy_max': max(occupancy),
                         'file_hashes': {name: sha256(folder / name) for name in (
                             'rollout.npz', 'rollout_metadata.json', 'summary.json', 'timeseries.csv')}})
    return manifest, episodes
