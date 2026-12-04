import copy
import numpy as np
import pytest
from omegaconf import OmegaConf
from fourier.vp2_evaluation import validate, native_rollout, PROTOCOL, JOINTS
from fourier.robotics_platform import NativeCommandAudit
from fourier.vp2_native import environment_kwargs


def cfg():
    return OmegaConf.create(
        dict(
            protocol=dict(
                name=PROTOCOL,
                budget=25,
                horizon_steps=25,
                replan_steps=5,
                num_eval=1,
                feedback=False,
            ),
            environment=dict(
                kwargs=dict(task="PushCenterMulti"), observation_keys=["pixels"]
            ),
            planner=dict(name="cem"),
        )
    )


def tasks():
    return dict(
        protocol=PROTOCOL,
        budget_commands=25,
        tasks=[dict(episode_id="fixed")],
        action_dimension=4,
        control_dt_seconds=1.0,
        gripper_actuation=False,
    )


@pytest.mark.parametrize(
    "field,value",
    [("budget", 50), ("horizon_steps", 50), ("replan_steps", 25), ("feedback", True)],
)
def test_wrong_budget_or_unsupported_controller_is_rejected(field, value):
    c = cfg()
    validate(c, tasks())
    c.protocol[field] = value
    with pytest.raises(ValueError):
        validate(c, tasks())


def test_goal_collection_controls_cannot_substitute_for_evaluation_controls():
    t = tasks()
    t["action_dimension"] = 7
    with pytest.raises(ValueError):
        validate(cfg(), t)

def test_measured_robot_pose_requires_explicit_dino_observation_condition():
 from omegaconf import open_dict
 c=cfg()
 with open_dict(c):c.model_family='dinowm';c.environment.observation_keys=['pixels','proprio'];c.observation_profile='vp2_front_pose_dino_v1'
 validate(c,tasks())
 c.observation_profile='unvalidated'
 with pytest.raises(ValueError):validate(c,tasks())


@pytest.mark.parametrize('name', ['gauss_newton','ilqr'])
@pytest.mark.parametrize('replan', [5,25])
def test_explicit_lewm_controller_extension_preserves_native_contract(name,replan):
    from omegaconf import open_dict
    c=cfg()
    with open_dict(c):
        c.model_family='lewm';c.protocol.controller_extension='lewm_goal25_v1'
        c.protocol.replan_steps=replan;c.protocol.plan_once=replan==25
        c.planner=dict(name=name,backend='torch',starts=8,iterations=10,
            objective_smoothness=.1,objective_magnitude=0,allow_autodiff=True)
    validate(c,tasks())
    c.protocol.controller_extension='unvalidated'
    with pytest.raises(ValueError):validate(c,tasks())


@pytest.mark.parametrize('name,replan,feedback', [
    ('ilqr',25,False), ('ilqr',25,True), ('gauss_newton',25,False),
    ('gauss_newton',5,False), ('gauss_newton',25,True), ('gauss_newton',5,True)])
def test_structured_controllers_preserve_published_task_contract(name,replan,feedback):
    c=cfg()
    c.model_family='fourier'
    c.protocol.update(dict(controller_extension='structured_goal25_v1',
        replan_steps=replan,plan_once=replan==25,feedback=feedback,
        horizon_schedule='fixed' if replan==25 else 'deadline',bound_candidates=True))
    c.planner=dict(name=name,backend='jax',starts=8,iterations=10,
        objective_smoothness=.1,objective_magnitude=0)
    validate(c,tasks())
    for field,value in [('budget',50),('plan_once',replan!=25),
                        ('horizon_schedule','other'),('bound_candidates',False)]:
        bad=copy.deepcopy(c);bad.protocol[field]=value
        with pytest.raises(ValueError):validate(bad,tasks())
    c.model_family='dinowm'
    with pytest.raises(ValueError):validate(c,tasks())


class Native:
    def __init__(self):
        self.calls = []
        self.state = None
        self.image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)

    def call(self, command, **kw):
        if command == "image":
            return self.image.copy()
        if command == "restore":
            self.state = np.array(kw["state"]).copy()
            return dict(
                state=self.state.copy(),
                command_calibration=dict(control_dt=1.0, physics_dt=0.002),
                object_joint_order=JOINTS,
                object_qpos_addresses=[0, 3, 6, 9],
            )
        assert command == "step"
        self.calls.append(np.array(kw["action"]).copy())
        self.state[0] += 1
        self.state[
            3
        ] -= 0.08  # finite ball/object fall is a measured outcome, never filtered
        return dict(state=self.state.copy())


class Policy:
    def reset(self):
        self.info = []

    def seed_episode(self, seed):
        self.seed = seed

    def get_action(self, info):
        assert set(info) == {"pixels", "goal", "action", "terminated", "id", "step_idx"}
        self.info.append(copy.deepcopy(info))
        return np.array([[0.2, 0.1, 0, 0]], np.float32)


def rollout(mode, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    n = Native()
    p = Policy()
    state = np.ones(13)
    state[0] = 0
    goal = state.copy()
    goal[1] = 2
    audit = NativeCommandAudit(1.0)
    row = native_rollout(
        n,
        dict(episode_id="fixed", object_joint_order=JOINTS),
        {},
        "<xml/>",
        state,
        goal,
        n.image,
        n.image,
        p,
        0,
        mode,
        audit,
    )
    return n, p, row, audit


def test_zero_and_policy_execute25_commands_and_keep_falls(monkeypatch):
    for mode in ["zero", "cem"]:
        n, p, row, audit = rollout(mode, monkeypatch)
        assert (
            len(n.calls) == len(row["executed_native_commands"]) == 25
            and len(row["path"]) == 26
        )
        assert audit.commands == 25 and row["native_endpoint_state"][3] < 0
        assert row["path"][-1]["object_position_error_m"] > 1.0
        if mode == "zero":
            assert np.count_nonzero(n.calls) == 0
        else:
            np.testing.assert_array_equal(p.info[0]["action"], np.zeros((1, 1, 4)))
            np.testing.assert_array_equal(p.info[1]["action"][0, 0], n.calls[0])


def test_original_renderer_contract_stays_fixed():
    m = dict(
        env_kwargs=dict(control_freq=1.0, controller_configs=dict(type="OSC_POSITION"))
    )
    before = copy.deepcopy(m)
    c = environment_kwargs(m, {})
    assert (
        m == before and c["renderer_config"]["camera_obs"] and not c["use_camera_obs"]
    )
    assert (
        c["renderer_config"]["enable_pbr"]
        and c["renderer_config"]["enable_shadow"]
        and c["renderer_config"]["msaa"]
    )
