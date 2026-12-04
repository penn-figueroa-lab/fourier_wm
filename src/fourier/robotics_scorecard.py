"""Postprocess fixed RoboMimic motion evaluations without changing execution."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

SCHEMA = 'robotics_motion_scorecard_v1'
PROTOCOL = 'robotics_object_motion_goal25_v1'
WINDOW_PROTOCOL = 'robotics_dataset_goal25_v1'
MODES = ('expert', 'zero', 'cem')
DIAGNOSTICS = ('object_orientation_error_rad', 'eef_position_error_m',
               'eef_orientation_error_rad', 'gripper_position_error_m')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_episodes(rows, tasks=None):
    """Require paired complete50-task records; recompute scores from physics."""
    if len(rows) != 150 or any(r['mode'] not in MODES for r in rows):
        raise ValueError('Require50 completed tasks in each of expert/zero/cem')
    output = {}; identities = []
    for mode in MODES:
        selected = [r for r in rows if r['mode'] == mode]
        if len(selected) != 50:
            raise ValueError('Partial evaluations cannot become final scores')
        actual = [r['task'] for r in selected]
        identities.append([json.dumps(t, sort_keys=True) for t in actual])
        if tasks is not None and actual != tasks:
            raise ValueError('Records differ from the fixed task list')
        endpoint = []; hits = []; initial = []; diagnostics = {}
        for r in selected:
            task = r['task']
            if task['goal_index'] - task['start'] != 25:
                raise ValueError('Require25-command goal offsets')
            commands = r['executed_native_commands']; path = r['path']
            if len(commands) != 25 or len(path) != 26:
                raise ValueError('Require25 commands and all26 measured states')
            if any(len(u) != 7 or any(isinstance(v, bool) or not math.isfinite(v)
                    or abs(v) > 1 + 1e-6 for v in u) for u in commands):
                raise ValueError('Invalid native seven-channel command')
            if mode == 'zero' and any(abs(v) > 1e-12 for u in commands for v in u):
                raise ValueError('Zero baseline contains a nonzero command')
            errors = [p['object_position_error_m'] for p in path]
            if any(not math.isfinite(v) or v < 0 for v in errors):
                raise ValueError('Invalid measured object error; never drop failures')
            endpoint.append(errors[-1]); hits.append(any(v <= .04 for v in errors[1:]))
            initial.append(errors[0] <= .04)
            for key in DIAGNOSTICS:
                present = [key in p for p in path]
                if any(present):
                    if not all(present) or any(not math.isfinite(p[key]) or p[key] < 0 for p in path):
                        raise ValueError('Incomplete or invalid diagnostic: ' + key)
                    diagnostics.setdefault(key, []).append(path[-1][key])
        if any(len(v) != 50 for v in diagnostics.values()):
            raise ValueError('Diagnostic coverage differs across tasks')
        at = [v <= .04 for v in endpoint]
        output[mode] = dict(reached=sum(at), reached_by25=sum(hits), initial=sum(initial),
            newly=sum(b and not a for a, b in zip(initial, at)),
            newly_by25=sum(b and not a for a, b in zip(initial, hits)),
            mean_object_error_m=statistics.mean(endpoint),
            median_object_error_m=statistics.median(endpoint),
            diagnostics={k: dict(mean=statistics.mean(v), median=statistics.median(v))
                         for k, v in diagnostics.items()})
    if identities[0] != identities[1] or identities[0] != identities[2] or len(set(identities[0])) != 50:
        raise ValueError('Require the same50distinct tasks in every mode')
    for counts in output.values():
        denominator = 50 - counts['initial']
        counts.update(initially_unsatisfied_tasks=denominator,
            initially_unsatisfied_by25_rate=counts['newly_by25']/denominator if denominator else None,
            initially_unsatisfied_at25_rate=counts['newly']/denominator if denominator else None)
    return output


def scorecard(rows, tasks, bootstrap_samples=2000, seed=42):
    """Window-weighted metrics with paired whole-demonstration bootstrap CIs."""
    counts = summarize_episodes(rows, tasks)
    if bootstrap_samples < 100:
        raise ValueError('At least100 bootstrap samples required')
    groups = {m: [r for r in rows if r['mode'] == m] for m in MODES}
    clusters = {}
    for i, t in enumerate(tasks):
        clusters.setdefault(t['episode'], []).append(i)
    ids = sorted(clusters); rng = random.Random(seed)
    values = {}
    for mode, selected in groups.items():
        errors = [r['path'][-1]['object_position_error_m'] for r in selected]
        values[mode] = dict(reached_by25=[int(any(p['object_position_error_m'] <= .04
            for p in r['path'][1:])) for r in selected],
            reached_at25=[int(v <= .04) for v in errors], endpoint_error_m=errors)
    draws = {m: {key: [] for key in values[m]} for m in MODES}
    delta = []
    for _ in range(bootstrap_samples):
        indices = [i for _ in ids for i in clusters[rng.choice(ids)]]
        for mode in MODES:
            for key, v in values[mode].items():
                draws[mode][key].append(sum(v[i] for i in indices) / len(indices))
        delta.append(draws['zero']['endpoint_error_m'][-1] - draws['cem']['endpoint_error_m'][-1])
    def interval(v):
        v = sorted(v)
        def quantile(q):
            x = q * (len(v) - 1); lo = int(x); hi = min(lo + 1, len(v) - 1)
            return v[lo] + (x - lo) * (v[hi] - v[lo])
        return [quantile(.025), quantile(.975)]
    uncertainty = {m: {k: interval(v) for k, v in draws[m].items()} for m in MODES}
    # One episode gives no estimate of between-episode uncertainty.
    if len(ids) < 2:
        uncertainty = None
    improvement = counts['zero']['mean_object_error_m'] - counts['cem']['mean_object_error_m']
    return dict(schema=SCHEMA, scope='25-command object-motion goal reaching; not insertion/bin placement',
        primary_metric='reached_by25', tolerance_m=.04, tasks=50, budget_commands=25,
        modes=counts, unique_source_episodes=len(ids), paired_improvement_over_zero_m=improvement,
        paired_improvement_over_zero_ci95_m=interval(delta) if len(ids) >= 2 else None,
        paired_better_than_zero=sum(a < b for a, b in zip(values['cem']['endpoint_error_m'],
                                                       values['zero']['endpoint_error_m'])),
        ci95=uncertainty, uncertainty_unit='Whole source demonstration episodes, sampled with replacement; window-weighted estimates',
        bootstrap_samples=bootstrap_samples, bootstrap_seed=seed,
        uncertainty_scope='Task sampling conditional on these weights; not training-seed uncertainty',
        all_finite_failures_retained=True, orientation_and_robot_errors_are_diagnostics=True)


def write_scorecard(folder, tasks_path, review_path, output):
    """Write a sidecar only after exact current result/review identity checks."""
    folder, tasks_path, review_path, output = map(Path, (folder, tasks_path, review_path, output))
    result_path, episodes_path = folder / 'results.json', folder / 'episodes.json'
    if output.resolve() in {p.resolve() for p in (result_path, episodes_path, tasks_path, review_path)}:
        raise ValueError('A scorecard must not overwrite scientific evidence')
    result = json.loads(result_path.read_text()); proof = json.loads(review_path.read_text())
    before = {str(p): sha(p) for p in (result_path, episodes_path, tasks_path, review_path)}
    if not (result['status'] == 'completed' and result['protocol'] in (PROTOCOL, WINDOW_PROTOCOL)
            and result['tasks'] == proof['tasks'] == 50 and result['budget_commands'] == 25
            and result['position_tolerance_m'] == .04 and not result['task_success_used']
            and not result['privileged_state_used_by_policy']
            and proof['technical_acceptance_passed'] and proof['results_sha256'] == sha(result_path)
            and result['source_sha256'] == proof['source_sha256']
            and result['checkpoint_sha256'] == proof['checkpoint_sha256']
            and result['task_list_sha256'] == sha(tasks_path)):
        raise ValueError('Result/review/task identity differs from the completed current protocol')
    tasks = json.loads(tasks_path.read_text())
    if tasks['protocol_variant'] != result['protocol'] or tasks['goal_offset'] != 25 or tasks['budget_commands'] != 25:
        raise ValueError('Wrong task protocol')
    rows = json.loads(episodes_path.read_text()); report = scorecard(rows, tasks['tasks'])
    if result['protocol'] == WINDOW_PROTOCOL:
        report.update(schema='robotics_window_scorecard_v1', scope=tasks['scope'])
    for mode, c in report['modes'].items():
        if not math.isclose(c['mean_object_error_m'], result['summary'][mode]['object_position_error_m'], abs_tol=1e-10):
            raise ValueError('Measured endpoint error differs from the original summary')
    if not math.isclose(report['modes']['cem']['reached'] / 50, result['position_success_at25'], abs_tol=1e-10):
        raise ValueError('Measured endpoint success differs from the original result')
    report['provenance'] = {k: result[k] for k in ('protocol', 'source_sha256', 'checkpoint_sha256', 'task_list_sha256')}
    report['input_sha256'] = before
    report['task_selection'] = {k: tasks.get(k) for k in ('split', 'sampling', 'minimum_reference_object_displacement_m')}
    timing = {}
    for mode in MODES:
        selected = [r for r in rows if r['mode'] == mode]
        for key in ('command_selection_seconds', 'native_step_seconds'):
            if all(key in r for r in selected):
                v = [x for r in selected for x in r[key]]
                if len(v) != 1250 or any(not math.isfinite(x) or x < 0 for x in v):
                    raise ValueError('Invalid timing coverage')
                timing.setdefault(mode, {})[key] = dict(mean=statistics.mean(v), median=statistics.median(v), total=sum(v))
    report['timing'] = timing
    report['timing_scope'] = 'Command selection includes planning/encoding where performed; native step separate. Not solver-only timing.'
    report['analysis_sha256'] = sha(Path(__file__))
    if any(sha(Path(name)) != value for name, value in before.items()):
        raise ValueError('Evidence changed while computing scorecard')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp'); temporary.write_text(json.dumps(report, indent=2) + '\n'); temporary.replace(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder', 'tasks', 'review', 'output'):
        parser.add_argument('--' + key, required=True, type=Path)
    args = parser.parse_args(argv)
    report = write_scorecard(args.folder, args.tasks, args.review, args.output)
    print(json.dumps(dict(output=str(args.output), modes=report['modes'])))


if __name__ == '__main__':
    main()
