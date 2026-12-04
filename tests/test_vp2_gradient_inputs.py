"""Fixed inactive VP2 inputs remain equalities through GN/iLQR, not fake grippers."""
import numpy as np
import pytest
import torch
from types import SimpleNamespace
from fourier.gripper_control import require_differentiable_gripper
from fourier.gauss_newton import TorchGaussNewtonSolver

@pytest.mark.parametrize('kind,task,n,allowed',[('vp2','PushCenterMulti',4,True),('vp2','Unknown',4,False),('vp2','PushCenterMulti',7,False),('robomimic','PickPlaceCan',7,False),('libero','task',7,False)])
def test_only_validated_inactive_gripper_is_exempt(kind,task,n,allowed):
 env=dict(kwargs=dict(source_kind=kind,task=task),action=dict(kinds=['delta']*(n-1)+['command']))
 if allowed:require_differentiable_gripper(env)
 else:
  with pytest.raises(ValueError,match='continuous gripper'):require_differentiable_gripper(env)

@pytest.mark.parametrize('algorithm',['gn','ilqr'])
def test_fixed_input_remains_exact_while_other_inputs_are_optimized(algorithm):
 from fourier.regularized_gn import projected_step,objective
 from fourier.ilqr import ilqr_step
 torch.manual_seed(321)
 # Nonzero normalized fixed value checks that zero native input need not mean
 # zero model coordinate. Native make_policy supplies the exact transformed face.
 low=torch.tensor([-1.,.3]);high=torch.tensor([1.,.3]);initial=torch.randn(3,4,2).clamp(low,high);target=torch.ones(3,1)
 solver=TorchGaussNewtonSolver(None,low,high,starts=3,iterations=3,input_mode='box_qp')
 class Dyn:
  derivative_method='analytic'
  def __call__(self,z,u):return z+u[:,:1]+.5*u[:,1:]
  def local_jacobians(self,z,u):return z.new_ones(len(z),1,1),z.new_tensor([1.,.5]).reshape(1,1,2).expand(len(z),-1,-1)
 d=Dyn();state=torch.zeros(3,1)
 def terminal(u):return (u[:,:,0]+.5*u[:,:,1]).sum(-1,keepdim=True)
 def linearize(u):return terminal(u),u.new_tensor([1.,.5]*4).reshape(1,1,8).expand(len(u),-1,-1)
 before=objective(terminal(initial),target,initial,.1)
 if algorithm=='gn':out,cost=projected_step(terminal,linearize,initial,target,low,high,iterations=3,smoothness=.1,step_norm='none',input_mode='box_qp')
 else:out,cost,_=ilqr_step(d,state,initial,target,low,high,iterations=3,smoothness=.1,step_norm='none')
 torch.testing.assert_close(out[:,:,1],torch.full((3,4),.3),rtol=0,atol=0)
 assert torch.isfinite(cost).all() and (cost<=before+1e-6).all()
 assert (out[:,:,0]-initial[:,:,0]).abs().max()>.01
 with pytest.raises(ValueError):TorchGaussNewtonSolver(None,[1.],[0.])


def test_policy_builds_normalized_fixed_face_without_changing_active_bounds():
 from fourier.evaluation import make_policy
 from omegaconf import OmegaConf
 from stable_worldmodel.wm.lewm.lewm import LeWM
 predictor=torch.nn.Linear(3,3);predictor.num_frames=3
 model=LeWM(torch.nn.Linear(3,3),predictor,torch.nn.Linear(4,3)).eval()
 cfg=OmegaConf.create(dict(model_family='lewm',history_len=None,seed=42,environment=dict(family='robotics',kwargs=dict(source_kind='vp2',task='PushCenterMulti'),image_size=224,observation_keys=['pixels'],action=dict(kinds=['delta']*3+['command'],scale=[.05]*3+[1.],dt=1.,units=['m/s']*3+['gripper_command'],low=[-1]*4,high=[1]*4)),protocol=dict(name='vp2_published_goals_project25_v1',horizon_steps=25,budget=25,replan_steps=25,feedback=False,plan_once=True,bound_candidates=True),planner=dict(name='gauss_newton',starts=8,iterations=10,input_mode='box_qp'),machine=dict(device='cpu')))
 mean=np.array([.1,.2,.3,.4]);scale=np.array([.5,.5,.5,2.])
 policy=make_policy(model,dict(action_block=5,action_mean=mean,action_scale=scale,image_size=224),None,cfg)
 torch.testing.assert_close(policy.solver.lower,torch.tensor([(-1-mean[i])/scale[i] for i in range(3)]+[-.2],dtype=torch.float32))
 torch.testing.assert_close(policy.solver.upper,torch.tensor([(1-mean[i])/scale[i] for i in range(3)]+[-.2],dtype=torch.float32))
 assert policy.solver.lower[-1]==policy.solver.upper[-1]
