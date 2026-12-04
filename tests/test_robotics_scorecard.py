import hashlib
import json

import pytest

from fourier.robotics_scorecard import scorecard, summarize_episodes, write_scorecard


def records():
    tasks = [dict(episode=i // 5, start=25 + 5 * (i % 5), goal_index=50 + 5 * (i % 5))
             for i in range(50)]
    rows = []
    for mode in ('expert', 'zero', 'cem'):
        for i, task in enumerate(tasks):
            values = [.12] * 26
            if mode == 'expert' or (mode == 'cem' and i < 10):
                values[-1] = .02
            elif mode == 'cem' and i < 20:
                values[5] = .04  # Inclusive threshold, then moves away.
            rows.append(dict(mode=mode, task=dict(task),
                executed_native_commands=[[0. if mode == 'zero' else .25] * 7 for _ in range(25)],
                path=[dict(object_position_error_m=v) for v in values]))
    return tasks, rows


def test_anytime_endpoint_and_baselines_are_distinct_and_failures_retained():
    tasks, rows = records(); counts = summarize_episodes(rows, tasks)
    assert counts['cem']['reached_by25'] == 20
    assert counts['cem']['reached'] == 10
    assert counts['cem']['mean_object_error_m'] == pytest.approx(.10)
    assert counts['cem']['median_object_error_m'] == .12
    assert counts['expert']['reached_by25'] == 50
    assert counts['zero']['reached_by25'] == 0
    rows[100]['path'][-1]['object_position_error_m'] = 5.  # Finite fall retained.
    assert summarize_episodes(rows)['cem']['mean_object_error_m'] > .19


def test_initially_solved_is_separate_and_not_counted_as_new():
    _, rows = records()
    rows[100]['path'][0]['object_position_error_m'] = .01
    counts = summarize_episodes(rows)['cem']
    assert counts['initial'] == 1 and counts['newly'] == 9 and counts['newly_by25'] == 19
    assert counts['initially_unsatisfied_tasks'] == 49
    assert counts['initially_unsatisfied_by25_rate'] == 19/49


def test_all_initially_satisfied_has_no_fabricated_unsolved_subset_score():
    _,rows=records()
    for r in rows:r['path'][0]['object_position_error_m']=.01
    counts=summarize_episodes(rows)
    assert all(c['initial']==50 and c['initially_unsatisfied_by25_rate'] is None for c in counts.values())


def test_unfiltered_sidecar_keeps_new_release_distinct(tmp_path):
    tasks,proof=fixture(tmp_path)
    result=tmp_path/'results.json';v=json.loads(result.read_text());v['protocol']='robotics_dataset_goal25_v1'
    result.write_text(json.dumps(v));p=json.loads(proof.read_text());p['results_sha256']=__import__('hashlib').sha256(result.read_bytes()).hexdigest();proof.write_text(json.dumps(p))
    t=json.loads(tasks.read_text());t.update(protocol_variant=v['protocol'],scope='Uniform unfiltered windows');tasks.write_text(json.dumps(t));v['task_list_sha256']=__import__('hashlib').sha256(tasks.read_bytes()).hexdigest();result.write_text(json.dumps(v));p['results_sha256']=__import__('hashlib').sha256(result.read_bytes()).hexdigest();proof.write_text(json.dumps(p))
    report=write_scorecard(tmp_path,tasks,proof,tmp_path/'scorecard.json')
    assert report['schema']=='robotics_window_scorecard_v1' and report['scope']==t['scope']


@pytest.mark.parametrize('case', ['partial', 'mismatched_tasks', 'short_commands', 'nonzero_baseline',
                                 'nonfinite', 'wrong_offset', 'unknown_mode', 'missing_path'])
def test_invalid_or_unpaired_records_cannot_be_scored(case):
    tasks, rows = records()
    if case == 'partial': rows.pop()
    if case == 'mismatched_tasks': rows[-1]['task']['episode'] = 999
    if case == 'short_commands': rows[-1]['executed_native_commands'].pop()
    if case == 'nonzero_baseline': rows[50]['executed_native_commands'][0][0] = .2
    if case == 'nonfinite': rows[-1]['path'][7]['object_position_error_m'] = float('nan')
    if case == 'wrong_offset': rows[-1]['task']['goal_index'] += 1
    if case == 'unknown_mode': rows[-1]['mode'] = 'other'
    if case == 'missing_path': rows[-1]['path'].pop()
    with pytest.raises(ValueError): summarize_episodes(rows, tasks)


def test_bootstrap_resamples_episode_clusters_not_individual_windows():
    tasks, rows = records()
    # Five correlated windows per episode. Perfectly shared outcomes must give
    # the same interval as one observation per episode, with the same RNG.
    report = scorecard(rows, tasks, bootstrap_samples=500)
    assert report['unique_source_episodes'] == 10
    import random
    rng = random.Random(42); draws = []
    for _ in range(500):
        draws.append(sum(rng.randrange(10) < 4 for _ in range(10)) / 10)
    draws.sort()
    def q(v, fraction):
        x = (len(v) - 1) * fraction; lo = int(x)
        return v[lo] + (x - lo) * (v[min(lo + 1, len(v) - 1)] - v[lo])
    assert report['ci95']['cem']['reached_by25'] == [q(draws, .025), q(draws, .975)]
    assert scorecard(rows, tasks, bootstrap_samples=500) == report


def fixture(tmp_path):
    tasks, rows = records()
    def write(name, obj):
        path = tmp_path / name; path.write_text(json.dumps(obj)); return path
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    taskfile = write('tasks.json', dict(protocol_variant='robotics_object_motion_goal25_v1',
        goal_offset=25, budget_commands=25, tasks=tasks))
    counts = summarize_episodes(rows)
    result = write('results.json', dict(status='completed', protocol='robotics_object_motion_goal25_v1',
        tasks=50, budget_commands=25, position_tolerance_m=.04, task_success_used=False,
        privileged_state_used_by_policy=False, source_sha256='source', checkpoint_sha256='weights',
        task_list_sha256=sha(taskfile), position_success_at25=.2,
        summary={m: dict(object_position_error_m=c['mean_object_error_m']) for m, c in counts.items()}))
    write('episodes.json', rows)
    proof = write('review.json', dict(tasks=50, technical_acceptance_passed=True,
        results_sha256=sha(result), source_sha256='source', checkpoint_sha256='weights'))
    return taskfile, proof


def test_sidecar_keeps_evidence_unchanged_and_carries_identity(tmp_path):
    tasks, proof = fixture(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    report = write_scorecard(tmp_path, tasks, proof, tmp_path / 'scorecard.json')
    assert report['primary_metric'] == 'reached_by25'
    assert report['provenance']['checkpoint_sha256'] == 'weights'
    assert all((tmp_path / name).read_bytes() == data for name, data in before.items())
    with pytest.raises(ValueError): write_scorecard(tmp_path, tasks, proof, tmp_path / 'results.json')


def test_stale_technical_review_is_rejected(tmp_path):
    tasks, proof = fixture(tmp_path)
    result = tmp_path / 'results.json'; d = json.loads(result.read_text()); d['checkpoint_sha256'] = 'other'
    result.write_text(json.dumps(d))
    with pytest.raises(ValueError): write_scorecard(tmp_path, tasks, proof, tmp_path / 'scorecard.json')
