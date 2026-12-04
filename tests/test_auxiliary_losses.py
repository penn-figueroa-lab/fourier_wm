import copy,math
from unittest.mock import patch
import pytest,torch
from fourier.predictor import FourierBilinearDynamics
from fourier.auxiliary_losses import matryoshka_loss,masked_input_loss

def model():
 torch.manual_seed(7)
 net=FourierBilinearDynamics(4,2,num_frequencies=3,init_scale=.15).double()
 with torch.no_grad():net.bilinear_control.normal_(std=.04)
 return net

def reference_nested(net,z,U,level):
 for u in U.unbind(-2):
  value=z+torch.nn.functional.linear(z,net.autonomous_matrix)+torch.nn.functional.linear(u,net.control_raw)
  if level>0:value=value+torch.einsum('dmj,...j,...m->...d',net.bilinear_control,z,u)
  if level>1:
   value=value+torch.nn.functional.linear(net.features(z,net.omega_f),net.fourier_f)
   g=torch.nn.functional.linear(net.features(z,net.omega_g),net.fourier_g).unflatten(-1,(4,2))
   value=value+(g@u.unsqueeze(-1)).squeeze(-1)
  z=value
 return z

def test_shared_nested_rollouts_match_independent_definitions():
 net=model();z=torch.randn(2,3,4,dtype=torch.double);U=torch.randn(2,3,5,2,dtype=torch.double)
 values=net.nested_terminal(z,U)
 for level in range(3):torch.testing.assert_close(values[...,level,:],reference_nested(net,z,U,level),rtol=1e-12,atol=1e-12)
 torch.testing.assert_close(values[...,2,:],net.rollout(z,U)[...,-1,:],rtol=1e-12,atol=1e-12)
 target=torch.randn_like(z);loss,terms=matryoshka_loss(net,z,U,target)
 torch.testing.assert_close(loss,terms.mean())
 loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_analytic_jvp_matches_independent_autodiff_and_has_parameter_gradients():
 net=model();z=torch.randn(4,dtype=torch.double,requires_grad=True);u=torch.randn(2,dtype=torch.double);S=torch.randn(4,2,dtype=torch.double)
 out,g,prop=net.transition_and_jvp(z,u,S)
 A=torch.autograd.functional.jacobian(lambda x:net(x,u),z,create_graph=True)
 B=torch.autograd.functional.jacobian(lambda x:net(z,x),u,create_graph=True)
 torch.testing.assert_close(out,net(z,u),rtol=1e-12,atol=1e-12)
 torch.testing.assert_close(g,B,rtol=1e-12,atol=1e-12)
 torch.testing.assert_close(prop,A@S,rtol=1e-12,atol=1e-12)
 grads=torch.autograd.grad(prop.square().sum(),tuple(net.parameters()),allow_unused=True)
 assert any(g is not None and g.abs().max()>0 for g in grads)


def naive(net,start,U,target,low,high,mu=1e-3,eps=1e-8):
 terms=[];endpoints=[];sens=[];recovered=[]
 for k in range(U.shape[-2]):
  zero=torch.zeros_like(U[k],requires_grad=True)
  def terminal(v):
   masked=torch.cat((U[:k],v[None],U[k+1:]),dim=0)
   return net.rollout(start,masked)[-1]
  end=terminal(zero);S=torch.autograd.functional.jacobian(terminal,zero,create_graph=True)
  residual=(end-target)/2;J=S/2;g=J.T@residual
  eta=g.square().sum()/((J@g).square().sum()+mu*g.square().sum()+eps)
  rec=(-eta*g).clamp(low,high)
  terms.append((rec-U[k]).square().mean());endpoints.append(end);sens.append(S);recovered.append(rec)
 return torch.stack(terms).mean(),torch.stack(endpoints),torch.stack(sens),torch.stack(recovered)

@pytest.mark.parametrize('bounds',[(-100.,100.),(-.015,.015)])
def test_mask_reuse_values_and_training_gradients_match_naive_autodiff(bounds):
 net=model();other=copy.deepcopy(net);z=torch.randn(4,dtype=torch.double,requires_grad=True);U=torch.randn(5,2,dtype=torch.double)*.2;target=torch.randn(4,dtype=torch.double,requires_grad=True)
 low,high=bounds
 with patch.object(net,'local_jacobians',side_effect=AssertionError('No full Jacobian')):
  loss,nominal,details=masked_input_loss(net,z,U,target,[low]*2,[high]*2)
 ref,end,S,rec=naive(other,z,U,target,low,high)
 for a,b in [(loss,ref),(details['terminal'],end),(details['sensitivity'],S),(details['recovered'],rec),(nominal,net.rollout(z,U)[-1])]:torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-11)
 a=torch.autograd.grad(loss,tuple(net.parameters())+(z,target),retain_graph=True)
 b=torch.autograd.grad(ref,tuple(other.parameters())+(z,target))
 for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=1e-7,atol=1e-9)


def test_mask_batching_horizon_work_and_zero_sensitivity_are_finite():
 net=model();z=torch.randn(2,3,4,dtype=torch.double);U=torch.randn(2,3,5,2,dtype=torch.double);target=torch.randn_like(z)
 sizes=[];original=net.transition_and_jvp
 def count(z,u,tangent=None):sizes.append(z.numel()//4);return original(z,u,tangent)
 with patch.object(net,'transition_and_jvp',side_effect=count):loss,_,_=masked_input_loss(net,z,U,target,[-1]*2,[1]*2)
 assert sum(sizes)==6*(5+10) and len(sizes)==9
 assert torch.isfinite(loss)
 with torch.no_grad():
  net.control_raw.zero_();net.bilinear_control.zero_();net.fourier_g.zero_()
 loss,_,d=masked_input_loss(net,z,U,target,[-1]*2,[1]*2)
 assert torch.isfinite(loss) and torch.count_nonzero(d['recovered'])==0
 loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())

@pytest.mark.parametrize('weights',[(1,1,1),(-1,1,1),(float('nan'),0,1)])
def test_invalid_weights_rejected(weights):
 with pytest.raises(ValueError):matryoshka_loss(model(),torch.zeros(4),torch.zeros(5,2),torch.zeros(4),weights)

def test_nested_parameter_gradients_match_three_independent_rollouts():
 net=model();other=copy.deepcopy(net)
 z=torch.randn(2,3,4,dtype=torch.double);U=torch.randn(2,3,5,2,dtype=torch.double)
 target=torch.randn_like(z)
 loss,_=matryoshka_loss(net,z,U,target)
 ref=sum((reference_nested(other,z,U,level)-target).square().mean()/3 for level in range(3))
 a=torch.autograd.grad(loss,tuple(net.parameters()))
 b=torch.autograd.grad(ref,tuple(other.parameters()))
 for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=1e-10,atol=1e-12)

def test_seven_action_channels_and_context_batching_match_independent_samples():
 torch.manual_seed(9)
 net=FourierBilinearDynamics(5,7,num_frequencies=3,init_scale=.15).double()
 with torch.no_grad():net.bilinear_control.normal_(std=.04)
 z=torch.randn(2,3,5,dtype=torch.double);U=torch.randn(2,3,5,7,dtype=torch.double)*.1
 target=torch.randn_like(z);low=[-2]*7;high=[2]*7
 loss,_,details=masked_input_loss(net,z,U,target,low,high)
 individual=[]
 for i in range(2):
  for j in range(3):
   value,_,d=masked_input_loss(net,z[i,j],U[i,j],target[i,j],low,high)
   individual.append(value)
   torch.testing.assert_close(details['terminal'][i,j],d['terminal'],rtol=1e-10,atol=1e-12)
 torch.testing.assert_close(loss,torch.stack(individual).mean(),rtol=1e-10,atol=1e-12)
 # Independent state/action derivatives at a multi-input operating point.
 state=z[0,0].requires_grad_();control=U[0,0,0];S=torch.randn(5,7,dtype=torch.double)
 _,G,AS=net.transition_and_jvp(state,control,S)
 A=torch.autograd.functional.jacobian(lambda x:net(x,control),state)
 B=torch.autograd.functional.jacobian(lambda x:net(state,x),control)
 torch.testing.assert_close(G,B,rtol=1e-10,atol=1e-12)
 torch.testing.assert_close(AS,A@S,rtol=1e-10,atol=1e-12)
