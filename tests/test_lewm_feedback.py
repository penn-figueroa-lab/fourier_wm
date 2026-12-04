from types import SimpleNamespace
import pytest,torch,numpy as np
from fourier.lewm_feedback import block_feedback_plan,LeWMBlockFeedbackPolicy
from fourier.lewm_control import LeWMHistoryDynamics
from tests.test_lewm_control import model_for

@pytest.mark.parametrize('history',[1,2,3])
def test_exact_nominal_rollout_and_innovation_changes_commands(history):
 torch.manual_seed(71);model=model_for(3);dyn=LeWMHistoryDynamics(model,history,2)
 emb=torch.randn(1,history,3,dtype=torch.double)*.1;past=torch.randn(1,history-1,2,dtype=torch.double)*.1
 z=dyn.context_state(emb,past)[0];u=torch.randn(5,2,dtype=torch.double)*.1
 states,k=block_feedback_plan(dyn,z,u)
 direct=model.rollout(dict(pixels=torch.empty(1,1,history,1,1,1),emb=emb[:,None],action_history=past[:,None]),u[None,None])['predicted_emb'][0,0]
 torch.testing.assert_close(states[1:,:3],direct[history:])
 assert torch.isfinite(k).all() and k.abs().max()>0
 innovation=torch.zeros_like(z);innovation[0]=.2
 assert (k[1]@innovation).abs().max()>1e-7
 assert torch.count_nonzero(k[0]@(z-states[0]))==0

def test_fixed_channels_eliminated_from_riccati_gain():
 model=model_for(1);dyn=LeWMHistoryDynamics(model,1,2);z=dyn.context_state(torch.zeros(1,1,3,dtype=torch.double),torch.empty(1,0,2,dtype=torch.double))[0]
 states,k=block_feedback_plan(dyn,z,torch.zeros(5,2,dtype=torch.double),free_inputs=[True,False])
 assert torch.count_nonzero(k[:,1])==0 and k[:,0].abs().max()>0

def test_pending_nominal_command_excluded_from_measured_history():
 from collections import deque
 model=model_for(3)
 model.encode=lambda info:{'emb':info['pixels']}
 p=object.__new__(LeWMBlockFeedbackPolicy);p.solver=SimpleNamespace(cost=SimpleNamespace(model=model));p.cfg=SimpleNamespace(action_block=2,history_len=3)
 p.env=SimpleNamespace(single_action_space=SimpleNamespace(shape=(1,)))
 p.commands=[deque([np.array([.1]),np.array([.2]),np.array([.3]),np.array([.4]),np.array([99.])])]
 p.observations=[deque([dict(pixels=torch.tensor([[[float(i),0.,0.]]],dtype=torch.double)) for i in range(5)])]
 p.history_stride=2;p.cache_ids=np.array([1]);p.observation_steps=np.array([5])
 pending=p.commands[0][-1].copy();dyn,z=p._measured_state(0,{})
 torch.testing.assert_close(z[-4:],torch.tensor([.1,.2,.3,.4],dtype=torch.double))
 np.testing.assert_array_equal(p.commands[0][-1],pending)

def test_primitive_feedback_cannot_be_requested_implicitly():
 with pytest.raises(ValueError,match='explicit'):LeWMBlockFeedbackPolicy(None,None)

@pytest.mark.parametrize('replan',[False,True])
def test_full_policy_uses_actual_boundary_observations_and_discloses_redundancy(replan):
 from gymnasium.spaces import Box
 from stable_worldmodel import PlanConfig
 model=model_for(1);model.encode=lambda info:{'emb':info['pixels']}
 class Solver:
  compilation_seconds=0.
  def __init__(self):self.cost=SimpleNamespace(model=model);self.lower=torch.tensor([-1.]);self.upper=torch.tensor([1.])
  def configure(self,**kwargs):self.cfg=kwargs['config']
  def __call__(self,*args,**kwargs):return {'actions':torch.zeros(1,self.cfg.horizon,2,dtype=torch.double)}
 class Identity:
  def transform(self,x):return x
  def inverse_transform(self,x):return x
 p=LeWMBlockFeedbackPolicy(Solver(),PlanConfig(horizon=3,receding_horizon=3,action_block=2,history_len=1),replan_steps=2 if replan else 6,plan_once=not replan,feedback=True,process={'action':Identity()})
 p._prepare_info=lambda x:x
 p.set_env(SimpleNamespace(num_envs=1,action_space=Box(-1.,1.,(1,1)),single_action_space=Box(-1.,1.,(1,))))
 commands=[]
 for step in range(6):
  obs=torch.full((1,1,3),0. if step<2 else .5,dtype=torch.double)
  with torch.inference_mode():
   commands.append(p.get_action(dict(pixels=obs,goal=torch.zeros(1,1,3,dtype=torch.double)))[0,0])
 assert p.block_feedback_updates==3 and len(p.timings['gain_seconds'])==(3 if replan else 1)
 assert p.feedback_cadence_commands==2 and np.isfinite(commands).all() and np.max(np.abs(commands))<=1
 if replan:np.testing.assert_array_equal(commands,np.zeros(6))
 else:assert abs(commands[2])>1e-6
