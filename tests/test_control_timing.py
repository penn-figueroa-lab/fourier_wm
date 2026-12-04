"""Timing must separate solver, tracker and compilation without changing actions."""
from types import SimpleNamespace
import numpy as np
import torch
from gymnasium.spaces import Box
from stable_worldmodel import PlanConfig
from fourier.control import PrimitiveMPCPolicy


def test_feedback_timing_excludes_gain_build_and_each_compilation(monkeypatch):
    clock=SimpleNamespace(now=0.)
    monkeypatch.setattr('fourier.control.time.perf_counter',lambda:clock.now)
    class Model(torch.nn.Module):
        observation_keys=('pixels',)
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.zeros(1))
            self.predictor=SimpleNamespace(dynamics=SimpleNamespace(terminal_with_action_jacobian=True))
        def encode(self,info):clock.now+=4.;return {'emb':info['pixels']}
    class Solver:
        compilation_seconds=0.
        def __init__(self):self.cost=SimpleNamespace(model=Model())
        def configure(self,**kwargs):pass
        def __call__(self,*args,**kwargs):
            clock.now+=3.;self.compilation_seconds+=1.
            return {'actions':torch.zeros(1,2,2)}
        def feedback_plan(self,*args):
            clock.now+=7.;self.compilation_seconds+=2.
            return torch.zeros(3,2),torch.zeros(2,2,2)
    class Identity:
        def transform(self,x):return x
        def inverse_transform(self,x):return x
    policy=PrimitiveMPCPolicy(Solver(),PlanConfig(horizon=2,receding_horizon=2,action_block=1,history_len=1),
                              replan_steps=2,feedback=True,process={'action':Identity()})
    policy._prepare_info=lambda info:info
    policy.set_env(SimpleNamespace(num_envs=1,action_space=Box(-1.,1.,shape=(1,2)),
                                   single_action_space=Box(-1.,1.,shape=(2,))))
    action=policy.get_action({'pixels':torch.zeros(1,1,2),'goal':torch.zeros(1,1,2)})
    np.testing.assert_array_equal(action,np.zeros((1,2)))
    assert policy.timings['plan_seconds']==[2.]
    assert policy.timings['gain_seconds']==[5.]
    assert policy.timings['encoding_seconds']==[4.]
    assert policy.timings['compilation_seconds']==[3.]
    assert policy.timings['action_seconds']==[14.]
    assert policy.timing_schema=='disjoint_solver_gain_v2'
