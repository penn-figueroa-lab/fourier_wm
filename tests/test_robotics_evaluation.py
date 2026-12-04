"""Exercise the complete command budget without loading a trained network or GPU."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
from omegaconf import OmegaConf


def fixture(tmp_path,monkeypatch):
    import gymnasium as gym
    import stable_worldmodel as swm
    from fourier import checkpoints,data,environments,evaluation,robotics_metrics
    from fourier.motion_tasks import object_motion_tasks,PROTOCOL
    manifest=dict(identity='fixed-source',split='validation',lengths=[101],path='unused')
    xyz=np.c_[-.3+np.arange(101)*.004,np.zeros(101),np.ones(101)*.85]
    tasklist=object_motion_tasks(manifest,[xyz],count=1)
    tasks=tmp_path/'tasks.json';tasks.write_text(json.dumps(tasklist))
    weights=tmp_path/'weights.pt';weights.write_bytes(b'fixture-weights')
    cfg=OmegaConf.create(dict(checkpoint=str(weights),tasks=str(tasks),run_name='complete25',seed=42,
        environment=dict(family='robotics',kwargs=dict(task='PickPlaceCan'),action=dict(dt=.05),observation_keys=['pixels']),
        dataset=dict(manifest='unused'),machine=dict(device='cpu',runs_root=str(tmp_path)),planner=dict(name='cem'),
        protocol=dict(name=PROTOCOL,goal_offset=25,budget=25,horizon_steps=25,replan_steps=5,num_eval=1,position_tolerance_m=.04)))
    pixels=np.zeros((12,12,3),np.uint8);pixels[:6]=255
    def source(index):
        return dict(state=np.r_[index*.05,xyz[index],1.,0.,0.,0.],pixels=pixels.copy(),
            proprio=np.r_[xyz[index],0.,0.,0.,1.,0.,0.],action=np.ones(7,np.float32)*.4)
    native_steps=[];policy_calls=[];prefix_commands=[];state=source(0)['state'];loaded=[]
    world=SimpleNamespace(action_space=gym.spaces.Box(-1,1,(7,),dtype=np.float32))
    world.unwrapped=world
    def report():return dict(state=state.copy(),command_calibration=dict(control_dt=.05,physics_dt=.002),
        joint_names=['Can_joint0'],joint_qpos_addresses=[(0,7)])
    def restore(*args):
        nonlocal state
        state=source(0)['state'];world.report=report()
    def step(command):
        nonlocal state
        command=np.asarray(command);assert command.shape==(7,) and np.isfinite(command).all()
        native_steps.append(command.copy());index=round(state[0]/.05)+1;state=source(index)['state'];world.report=report()
    world.step=step;world.render=lambda:pixels.copy();world.close=lambda:None
    world.policy_observations=lambda:dict(proprio=np.r_[state[1:4],0.,0.,0.,1.,0.,0.])
    model=SimpleNamespace();model.to=lambda d:model;model.eval=lambda:model;model.requires_grad_=lambda v:model
    policy=SimpleNamespace(timings={},timing_schema='fixture',plan_calls=5,initial_plan_hashes=[],plan_once=False,solver=SimpleNamespace(diagnostics=[]))
    policy.set_env=lambda e:None;policy.reset=lambda:None;policy.seed_episode=lambda s:None
    def action(info):
        assert 'state' not in info and 'goal_state' not in info
        policy_calls.append(int(info['step_idx'][0,0]));return np.zeros((1,7),np.float32)
    policy.get_action=action
    monkeypatch.setattr(data,'read_manifest',lambda p:manifest)
    monkeypatch.setattr(swm.data,'load_dataset',lambda *a,**k:object())
    monkeypatch.setattr(environments,'make_env',lambda *a:world)
    monkeypatch.setattr(environments,'restore',restore)
    monkeypatch.setattr(evaluation,'endpoint_row',lambda d,e,i:source(i))
    monkeypatch.setattr(evaluation,'checkpoint_metadata',lambda *a:dict(model_family='fourier'))
    monkeypatch.setattr(evaluation,'make_policy',lambda *a:policy)
    def load(*a):loaded.append(True);return model
    monkeypatch.setattr(checkpoints,'load_pretrained',load)
    monkeypatch.setattr(robotics_metrics,'append_executed_prefix',lambda p,i,u:prefix_commands.append(np.asarray(u).copy()))
    return cfg,tasklist['tasks'][0],native_steps,policy_calls,prefix_commands,loaded


def test_exactly25_commands_each_for_expert_zero_and_policy_with_fixed_goal(tmp_path,monkeypatch):
    from fourier.robotics_evaluation import evaluate
    cfg,task,steps,calls,prefix,loaded=fixture(tmp_path,monkeypatch)
    result=evaluate(cfg)
    rows=json.loads((tmp_path/'complete25/episodes.json').read_text())
    assert [r['mode'] for r in rows]==['expert','zero','cem']
    assert len(steps)==4*(task['start']+25)  # One replay audit and three control modes.
    assert calls==list(range(task['start'],task['start']+25)) and len(loaded)==1
    assert len(prefix)==3*task['start'] and all(np.allclose(p,.4) for p in prefix)
    assert all(len(r['executed_native_commands'])==25 for r in rows)
    assert all(np.isclose(r['native_endpoint_state'][0],task['goal_index']*.05) for r in rows)
    assert rows[0]['native_goal_state']==rows[1]['native_goal_state']==rows[2]['native_goal_state']
    assert result['budget_commands']==25 and result['controller']=='cem'


def test_unfiltered_windows_execute_without_motion_eligibility_filter(tmp_path,monkeypatch):
    from fourier.robotics_evaluation import evaluate
    from fourier.window_tasks import window_tasks,PROTOCOL
    from fourier import motion_tasks
    cfg,_,steps,calls,prefix,loaded=fixture(tmp_path,monkeypatch)
    document=window_tasks(dict(identity='fixed-source',split='validation',lengths=[101]),count=1)
    Path=__import__('pathlib').Path
    Path(cfg.tasks).write_text(json.dumps(document));cfg.protocol.name=PROTOCOL
    def forbidden(*args):raise AssertionError('Motion eligibility must not filter the unfiltered release')
    monkeypatch.setattr(motion_tasks,'validate_motion_source',forbidden)
    result=evaluate(cfg);task=document['tasks'][0]
    assert result['protocol']==PROTOCOL and result['minimum_start_commands']==0
    assert len(steps)==4*(task['start']+25) and len(calls)==25 and len(loaded)==1


@pytest.mark.parametrize('field',['budget','goal_offset','horizon_steps'])
def test50_command_settings_cannot_enter_current_protocol(tmp_path,monkeypatch,field):
    from fourier.robotics_evaluation import evaluate
    cfg,task,steps,calls,prefix,loaded=fixture(tmp_path,monkeypatch);cfg.protocol[field]=50
    with pytest.raises(ValueError,match='separate future protocol'):evaluate(cfg)
    assert not steps and not calls and not loaded
