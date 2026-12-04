import copy
import numpy as np
import pytest
from fourier.evaluation import task_list
from fourier.window_tasks import window_tasks, validate_window_tasks, PROTOCOL


def test_exactly_matches_ogbench_dataset_window_sampler_without_motion_or_group_data():
    manifest = dict(identity='heldout', split='validation', lengths=[26, 70, 120])
    reference = task_list(type('Data', (), {'lengths': manifest['lengths']})(),
                          'heldout', dict(goal_offset=25, num_eval=50), 42)
    tasks = window_tasks(manifest)
    assert [{k:t[k] for k in ('episode','start','reset_seed')} for t in tasks['tasks']] == reference['tasks']
    assert tasks['motion_filter'] is False and tasks['minimum_start_commands'] == 0
    assert any(t['start'] < 25 or t['start'] % 5 for t in tasks['tasks'])
    assert tasks == window_tasks(manifest) and len(tasks['tasks']) == 50


def test_stationary_episode_and_frame_zero_are_eligible():
    # No object positions are an input: zero motion cannot cause exclusion.
    tasks = window_tasks(dict(identity='stationary',split='test',lengths=[26]), count=1)
    assert tasks['tasks'] == [dict(episode=0,start=0,reset_seed=42,goal_index=25)]


@pytest.mark.parametrize('change', ['split','motion_filter','start','duplicate','goal','identity'])
def test_unfiltered_release_is_not_a_relaxed_or_relabelled_motion_release(change):
    manifest = dict(identity='heldout',split='validation',lengths=[100])
    tasks = window_tasks(manifest)
    if change == 'split': tasks['split']='train'
    elif change == 'motion_filter': tasks['motion_filter']=True
    elif change == 'start': tasks['tasks'][0]['start']=-1
    elif change == 'duplicate': tasks['tasks'][1]=copy.deepcopy(tasks['tasks'][0])
    elif change == 'goal': tasks['tasks'][0]['goal_index']+=1
    else: tasks['dataset_identity']='different'
    with pytest.raises(ValueError): validate_window_tasks(tasks,manifest)


def test_insufficient_windows_are_not_padded_and_train_split_is_rejected():
    with pytest.raises(ValueError): window_tasks(dict(identity='x',split='validation',lengths=[26]),count=50)
    with pytest.raises(ValueError): window_tasks(dict(identity='x',split='train',lengths=[100]))
