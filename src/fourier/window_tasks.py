"""Uniform held-out 25-command windows, including stationary object goals."""
from pathlib import Path
import json

PROTOCOL = 'robotics_dataset_goal25_v1'
SAMPLING = 'Uniform valid start rows without replacement; identical selection rule to evaluation.task_list; no motion, workspace, group, model or baseline filtering'


def window_tasks(manifest, count=50, seed=42):
    from .evaluation import task_list
    if manifest['split'] not in ('validation', 'test'):
        raise ValueError('Whole-episode holdout required')
    document = task_list(type('Dataset', (), {'lengths': manifest['lengths']})(),
                         manifest['identity'], dict(goal_offset=25, num_eval=count), seed)
    for task in document['tasks']:
        task['goal_index'] = task['start'] + 25
    document.update(protocol_variant=PROTOCOL, split=manifest['split'], budget_commands=25,
        minimum_start_commands=0, candidate_stride_commands=1, position_tolerance_m=.04,
        selected_unique_episodes=len({t['episode'] for t in document['tasks']}),
        sampling=SAMPLING, motion_filter=False,
        uncertainty_unit='Whole source episodes; sampled windows can share an episode',
        scope='Unfiltered dataset-window25 object goal reaching; not full task success or the official OGBench task suite')
    validate_window_tasks(document, manifest)
    return document


def validate_window_tasks(document, manifest):
    required = dict(protocol_variant=PROTOCOL, dataset_identity=manifest['identity'],
        split=manifest['split'], goal_offset=25, budget_commands=25,
        minimum_start_commands=0, candidate_stride_commands=1,
        position_tolerance_m=.04, motion_filter=False, sampling=SAMPLING)
    if manifest['split'] not in ('validation', 'test') or any(document.get(k) != v for k,v in required.items()):
        raise ValueError('Unfiltered window protocol or held-out dataset differs')
    seen = set()
    for i, t in enumerate(document['tasks']):
        e, s, g = (t[k] for k in ('episode', 'start', 'goal_index'))
        if (any(not isinstance(x, int) or isinstance(x, bool) for x in (e,s,g))
            or not 0 <= e < len(manifest['lengths']) or s < 0
            or g != s+25 or g >= manifest['lengths'][e] or (e,s) in seen
            or t.get('reset_seed') != document['seed']+i):
            raise ValueError('Invalid, duplicated or relabelled uniform window')
        seen.add((e,s))
    if not seen or document.get('selected_unique_episodes') != len({e for e,s in seen}):
        raise ValueError('Invalid episode coverage')


def prepare_window_tasks(manifest_path, output, count=50, seed=42):
    from .data import read_manifest
    from .runtime import atomic_json, code_identity, file_hash
    output = Path(output); manifest_path = Path(manifest_path)
    if output.exists() or output.with_suffix('.provenance.json').exists():
        raise FileExistsError('Task files are immutable')
    manifest = read_manifest(manifest_path)
    document = window_tasks(manifest, count, seed)
    atomic_json(output, document)
    atomic_json(output.with_suffix('.provenance.json'), dict(
        manifest_sha256=file_hash(manifest_path), dataset_identity=manifest['identity'],
        prepared_hdf5_sha256=manifest['sha256'], source_sha256=code_identity(),
        task_file_sha256=file_hash(output), model_results_read=False,
        object_positions_or_model_scores_used_for_sampling=False))
    return document
