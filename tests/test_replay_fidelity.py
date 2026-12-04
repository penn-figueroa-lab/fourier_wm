"""Independent simulator callbacks verify causal replay and fail-closed auditing."""
import math
import pytest
from fourier.replay_fidelity import audit_expert_replay


def run_probe(drift=0., nonfinite=False):
    tasks=[dict(episode=1,start=0,goal_index=25),dict(episode=2,start=10,goal_index=35)]
    state=0;restores=[];commands=[]
    def restore(task):
        nonlocal state
        state=0;restores.append(task['episode'])
    def command(task,index):
        commands.append((task['episode'],index));return 1.
    def step(value):
        nonlocal state
        state+=value
    def measure(task,index):
        assert state==index
        error=drift if task['episode']==2 and index==task['goal_index'] else 0.
        return dict(object_position_error_m=math.nan if nonfinite else error,eef_position_error_m=0.)
    report=audit_expert_replay(tasks,restore=restore,command=command,step=step,measure=measure)
    return report,restores,commands


def test_all_fixed_windows_and_prefixes_are_replayed_without_future_resets():
    report,restores,commands=run_probe()
    assert report['passed'] and report['tasks']==2 and report['failed_tasks']==0
    assert restores==[1,2]
    assert commands==[(1,i) for i in range(25)]+[(2,i) for i in range(35)]
    assert not report['policy_used'] and not report['future_state_resets_used']


def test_later_failing_window_is_retained_after_an_earlier_success():
    report,restores,commands=run_probe(drift=.006)
    assert not report['passed'] and report['failed_tasks']==1
    assert [row['passed'] for row in report['records']]==[True,False]
    assert len(restores)==2 and len(commands)==60


def test_nonfinite_replay_fails_closed():
    report,_,_=run_probe(nonfinite=True)
    assert not report['passed'] and report['failed_tasks']==2


@pytest.mark.parametrize('tolerance',[0.,-1.,math.nan,math.inf])
def test_invalid_gate_is_rejected(tolerance):
    with pytest.raises(ValueError):
        audit_expert_replay([],restore=None,command=None,step=None,measure=None,tolerance_m=tolerance)


def test_empty_task_list_is_not_a_pass():
    report=audit_expert_replay([],restore=None,command=None,step=None,measure=None)
    assert not report['passed']


@pytest.mark.parametrize('protocol',['robotics_goal25','robotics_goal25_settled_v1','robotics_controller25','native_reference_goal25_diagnostic_v1'])
def test_retired_robotics_protocol_stops_before_loading_any_dataset_or_weights(protocol):
    from types import SimpleNamespace
    from fourier.evaluation import evaluate
    cfg=SimpleNamespace(protocol=SimpleNamespace(name=protocol))
    with pytest.raises(ValueError,match='Retired robotics protocol'):
        evaluate(cfg)
