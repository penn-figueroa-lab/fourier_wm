"""Nested dynamics ablations preserve data/loss, initial representation and planners."""
import copy
import numpy as np
import pytest
import torch
import jax.numpy as jnp
from fourier.predictor import LinearDynamics,BilinearDynamics,FourierBilinearDynamics
from fourier.world_model import FourierPredictor
from fourier.legacy_projected_gn import stack_parameters,make_projected_gn
from fourier.training import endpoint_loss

@pytest.mark.parametrize('cls',[LinearDynamics,BilinearDynamics])
@pytest.mark.parametrize('m',[2,7])
def test_ablation_formula_and_recursive_derivatives(cls,m):
 torch.manual_seed(4);f=cls(6,m,.1).double();z=torch.randn(2,3,6,dtype=torch.double);u=torch.randn(2,3,5,m,dtype=torch.double,requires_grad=True)
 control=f.control_raw
 if cls is BilinearDynamics:control=control+torch.einsum('dmj,...j->...dm',f.bilinear_control,z)
 expected=z+z@f.autonomous_matrix.T+(control@u[...,0,:,None]).squeeze(-1)
 torch.testing.assert_close(f(z,u[...,0,:]),expected,atol=1e-12,rtol=1e-12)
 value,jac=f.terminal_with_action_jacobian(z,u);v=torch.randn_like(value)
 grad=torch.autograd.grad((value*v).sum(),u,retain_graph=True)[0]
 torch.testing.assert_close(torch.einsum('...d,...dk->...k',v,jac).reshape_as(u),grad,atol=1e-11,rtol=1e-11)
 probe=torch.randn(5,m,dtype=torch.double,requires_grad=True)
 ref=torch.autograd.functional.jacobian(lambda a:f.rollout(z[0,0],a)[-1],probe).flatten(1)
 torch.testing.assert_close(f.terminal_with_action_jacobian(z[0,0],probe)[1],ref,atol=1e-11,rtol=1e-11)
 jac.square().mean().backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in f.parameters())
 assert not any('fourier' in k or 'omega' in k for k in f.state_dict())

@pytest.mark.parametrize('kind',['linear','bilinear','fourier_bilinear'])
def test_ablation_preserves_rng_common_weights_sparse_loss_and_reload(kind):
 predictors=[];draws=[]
 for variant in ['fourier',kind]:
  torch.manual_seed(9);p=FourierPredictor(input_dim=6,action_dim=10,num_frequencies=7,dynamics_type=variant).double();predictors.append(p);draws.append(torch.randn(13))
 torch.testing.assert_close(draws[0],draws[1],atol=0,rtol=0)
 for name in ['autonomous_matrix','control_raw']:torch.testing.assert_close(getattr(predictors[0].dynamics,name),getattr(predictors[1].dynamics,name),atol=0,rtol=0)
 if kind=='fourier_bilinear':
  for name,value in predictors[0].state_dict().items():torch.testing.assert_close(value,predictors[1].state_dict()[name],atol=0,rtol=0)
 p=predictors[1];z=torch.randn(3,4,6,dtype=torch.double,requires_grad=True);u=torch.randn(3,3,5,2,dtype=torch.double)
 prediction=p(z[:,:-1],u.flatten(-2));loss=(prediction-z[:,1:]).square().mean()
 torch.testing.assert_close(loss,endpoint_loss(p.dynamics,z,u))
 loss.backward();assert (z.grad.norm(dim=(0,2))>0).all();assert all(w.grad is not None and w.grad.norm()>0 for w in p.parameters())
 clone=FourierPredictor(input_dim=6,action_dim=10,num_frequencies=7,dynamics_type=kind).double();clone.load_state_dict(p.state_dict(),strict=True)
 torch.testing.assert_close(clone(z[:,:-1],u.flatten(-2)),prediction)

@pytest.mark.parametrize('cls',[LinearDynamics,BilinearDynamics,FourierBilinearDynamics])
def test_ablation_jax_torch_cost_and_optimization(cls):
 torch.manual_seed(3);f=cls(6,2,init_scale=.15)
 if cls is FourierBilinearDynamics:
  with torch.no_grad():f.bilinear_control.normal_(std=.1)
 p=stack_parameters(f.numpy_parameters());z=torch.randn(2,6);goal=torch.randn(2,6);u=torch.randn(2,5,2).clamp(-3,3)
 solve,cost=make_projected_gn(horizon=5,iterations=3)
 arrays=[jnp.asarray(v.numpy()) for v in [z,goal,u]]
 expected=(f.rollout(z,u)[:,-1]-goal).square().mean(-1)+.1*torch.diff(u,dim=1).square().mean((1,2))
 np.testing.assert_allclose(cost(p,*arrays),expected.detach().numpy(),atol=2e-6,rtol=2e-6)
 out=solve(p,*arrays);assert np.isfinite(out).all() and abs(out).max()<=3
 assert (np.asarray(cost(p,arrays[0],arrays[1],out))<=np.asarray(cost(p,*arrays))+1e-6).all()

@pytest.mark.parametrize('kind',['linear','bilinear','fourier_bilinear'])
def test_ablation_joint_training_resume_exact(tmp_path,monkeypatch,kind):
 from .test_training import fixture_manifest,config
 from fourier.training import run
 from fourier.checkpoints import Recovery
 manifest=fixture_manifest(tmp_path)
 def cfg(name,resume=None):
  value=config(manifest,tmp_path,name,resume);value.model.predictor.dynamics_type=kind;return value
 run(cfg('continuous'))
 original=Recovery.on_train_batch_end
 def interrupt(self,trainer,*args):
  if trainer.global_step==2:self._signal()
  original(self,trainer,*args)
 monkeypatch.setattr(Recovery,'on_train_batch_end',interrupt)
 with pytest.raises(SystemExit) as error:run(cfg('resumed'))
 assert error.value.code==75
 monkeypatch.setattr(Recovery,'on_train_batch_end',original)
 run(cfg('resumed',tmp_path/'resumed/resume/last.ckpt'))
 a=torch.load(tmp_path/'continuous/weights.pt',weights_only=True);b=torch.load(tmp_path/'resumed/weights.pt',weights_only=True)
 for key in a:torch.testing.assert_close(a[key],b[key],atol=0,rtol=0,msg=key)
