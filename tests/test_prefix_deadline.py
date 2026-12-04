"""Recorded history must not advance a subsequent goal window's deadline."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from stable_worldmodel import PlanConfig
from fourier.control import PrimitiveMPCPolicy
from fourier.robotics_metrics import append_executed_prefix


class Identity:
    def transform(self, value):
        return value

    def inverse_transform(self, value):
        return value


class Solver:
    compilation_seconds = 0.

    def __init__(self, calls):
        model = torch.nn.Module()
        model.anchor = torch.nn.Parameter(torch.zeros(1))
        model.predictor = SimpleNamespace()
        model.observation_keys = ('pixels',)
        self.cost = SimpleNamespace(model=model)
        self.calls = calls

    def configure(self, *, config, **kwargs):
        self.config = config

    def __call__(self, info, **kwargs):
        self.calls.append((self.config.horizon * self.config.action_block,
                           int(info['step_idx'].item()), info['pixels'].clone()))
        return dict(actions=torch.zeros(1, self.config.horizon, 35))


def make_policy():
    calls = []
    policy = PrimitiveMPCPolicy(Solver(calls),
        PlanConfig(horizon=5, receding_horizon=1, action_block=5, history_len=3),
        replan_steps=5, horizon_schedule='deadline', process={'action': Identity()})
    policy._prepare_info = lambda value: value
    policy.set_env(SimpleNamespace(num_envs=1, action_space=Box(-1., 1., (1, 7)),
                                   single_action_space=Box(-1., 1., (7,))))
    return policy, calls


def info(step):
    return dict(pixels=torch.full((1, 1, 1), float(step)), goal=torch.zeros(1, 1, 1))


@pytest.mark.parametrize('prefix', [0, 11, 65, 73, 86, 137, 146, 158])
def test_deadline_starts_at25_after_arbitrary_recorded_prefix(prefix):
    policy, calls = make_policy()
    for step in range(prefix):
        append_executed_prefix(policy, info(step), np.full(7, .1))
    assert policy.observation_steps[0] == prefix and policy.control_steps[0] == 0
    for step in range(25):
        policy.get_action(info(prefix + step))
    assert [call[0] for call in calls] == [25, 20, 15, 10, 5]
    assert [call[1] for call in calls] == [prefix + step for step in range(0, 25, 5)]
    assert calls[0][2][0, -1, 0] == prefix
    if prefix >= 10:
        torch.testing.assert_close(calls[0][2].flatten(), torch.tensor([prefix-10., prefix-5., float(prefix)]))
    assert policy.observation_steps[0] == prefix + 25 and policy.control_steps[0] == 25


def test_episode_reset_restores_both_clocks():
    policy, calls = make_policy()
    append_executed_prefix(policy, info(0), np.zeros(7))
    policy.get_action(info(1))
    policy._reset(0)
    assert policy.control_steps[0] == policy.observation_steps[0] == 0
    assert not policy.observations[0] and not policy.commands[0]
    policy.get_action(info(0))
    assert calls[-1][:2] == (25, 0)
