"""External Fourier mathematical and upstream-interface regression checks."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
import jax
import jax.numpy as jnp
from fourier.predictor import FourierDynamics
from fourier.world_model import FourierPredictor,FourierWorldModel
from fourier.training import endpoint_loss,world_model_loss,SIGReg,swm_forward
from fourier.legacy_projected_gn import stack_parameters,make_projected_gn,LegacyProjectedGNSolver,shift_warm_start
from stable_worldmodel.wm.lewm.lewm import LeWM
from stable_worldmodel.wm.loss import SIGReg as UpstreamSIGReg
from stable_worldmodel.planning import ShootingCostEvaluator,GoalMSE
from stable_worldmodel.policy import PlanConfig
from gymnasium.spaces import Box

torch.set_num_threads(2)


def dynamics(m=2,d=6):
    torch.manual_seed(42)
    return FourierDynamics(d,m,7,init_scale=.15).double()


@pytest.mark.parametrize('m',[2,5])
def test_physical_transition_and_affinity(m):
    f=dynamics(m);z=torch.randn(2,3,6,dtype=torch.double);u=torch.randn(2,3,m,dtype=torch.double)
    pf=torch.cat(((z@f.omega_f.T).sin(),(z@f.omega_f.T).cos()),-1)
    pg=torch.cat(((z@f.omega_g.T).sin(),(z@f.omega_g.T).cos()),-1)
    g=f.control_raw+(pg@f.fourier_g.T).reshape(2,3,6,m)
    expected=z+z@f.autonomous_matrix.T+pf@f.fourier_f.T+(g@u[...,None])[...,0]
    torch.testing.assert_close(f(z,u),expected,atol=1e-12,rtol=1e-12)
    v=torch.randn_like(u)
    torch.testing.assert_close(f(z,.3*u+.7*v),.3*f(z,u)+.7*f(z,v),atol=1e-12,rtol=1e-12)


@pytest.mark.parametrize('m',[2,5])
@pytest.mark.parametrize('h',[1,5,15])
def test_analytic_terminal_jacobian(m,h):
    f=dynamics(m);z=torch.randn(6,dtype=torch.double);u=torch.randn(h,m,dtype=torch.double,requires_grad=True)
    value,jac=f.terminal_with_action_jacobian(z,u)
    reference=torch.autograd.functional.jacobian(lambda a:f.rollout(z,a)[-1],u).flatten(1)
    torch.testing.assert_close(value,f.rollout(z,u)[-1],atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(jac,reference,atol=1e-10,rtol=1e-10)


def test_batched_analytic_jacobian_and_weight_gradients():
    f=dynamics(5);z=torch.randn(2,3,6,dtype=torch.double);u=torch.randn(2,3,5,5,dtype=torch.double,requires_grad=True)
    value,jac=f.terminal_with_action_jacobian(z,u)
    v=torch.randn_like(value)
    exact=torch.autograd.grad((f.rollout(z,u)[...,-1,:]*v).sum(),u)[0]
    torch.testing.assert_close(torch.einsum('...d,...dk->...k',v,jac).reshape_as(u),exact,atol=1e-10,rtol=1e-10)
    derivative_grads=torch.autograd.grad(jac.square().sum(),tuple(f.parameters()))
    assert all(torch.isfinite(g).all() and g.norm()>0 for g in derivative_grads)


@pytest.mark.parametrize('m',[2,5])
def test_action_blocks_and_sparse_endpoints(m):
    torch.manual_seed(42);p=FourierPredictor(input_dim=6,action_dim=m*5,num_frequencies=7).double()
    z=torch.randn(2,4,6,dtype=torch.double,requires_grad=True);u=torch.randn(2,3,5,m,dtype=torch.double)
    prediction=p(z[:,:-1],u.flatten(-2))
    manual=[]
    for k in range(3):
        current=z[:,k]
        for j in range(5):current=p.dynamics(current,u[:,k,j])
        manual.append(current)
    torch.testing.assert_close(prediction,torch.stack(manual,1),atol=1e-12,rtol=1e-12)
    loss=endpoint_loss(p.dynamics,z,u)
    torch.testing.assert_close(loss,(prediction-z[:,1:]).square().mean())
    gradient=torch.autograd.grad(loss,z)[0]
    assert (gradient.norm(dim=(0,2))>0).all(), 'Both sources and targets must receive gradients'


def test_sigreg_matches_upstream_and_joint_loss():
    torch.manual_seed(42);z=torch.randn(4,8,6,requires_grad=True)
    reg=SIGReg(num_proj=32);other=UpstreamSIGReg(num_proj=32)
    torch.manual_seed(103);first=reg(z)
    torch.manual_seed(103);second=other(z)
    torch.testing.assert_close(first,second,atol=0,rtol=0)
    f=dynamics().float();emb=z.transpose(0,1);u=torch.randn(8,3,5,2)
    torch.manual_seed(104);loss,parts=world_model_loss(f,emb,u,reg)
    torch.manual_seed(104);expected=endpoint_loss(f,emb,u)+.09*reg(z)
    torch.testing.assert_close(loss,expected,atol=0,rtol=0)
    loss.backward();assert z.grad is not None and z.grad.norm()>0
    assert all(p.grad is not None and p.grad.norm()>0 for p in f.parameters())


@pytest.mark.parametrize('m',[2,5])
@pytest.mark.parametrize('h',[1,5])
def test_jax_torch_rollout_cost_and_monotone_solver(m,h):
    f=dynamics(m).float();p=stack_parameters(f.numpy_parameters());z=torch.randn(2,6);u=torch.randn(2,h,m).clamp(-3,3);goal=torch.randn(2,6)
    solver,cost=make_projected_gn(horizon=h,action_dim=m,iterations=5)
    arrays=[jnp.asarray(x.detach().numpy()) for x in [z,goal,u]]
    terminal=f.rollout(z,u)[:,-1]
    expected=(terminal-goal).square().mean(-1)
    if h>1:expected+=.1*torch.diff(u,dim=1).square().mean((1,2))
    np.testing.assert_allclose(cost(p,*arrays),expected.detach().numpy(),atol=2e-6,rtol=2e-6)
    result=solver(p,*arrays);value=cost(p,arrays[0],arrays[1],result)
    assert np.isfinite(result).all() and np.max(np.abs(result))<=3
    assert np.all(np.asarray(value)<=np.asarray(cost(p,*arrays))+1e-6)


def test_jax_ensemble_objective():
    f=dynamics().float();g=copy.deepcopy(f)
    with torch.no_grad():g.control_raw.add_(.1)
    p=stack_parameters([f.numpy_parameters(),g.numpy_parameters()])
    _,cost=make_projected_gn(horizon=5,iterations=0)
    z=torch.randn(2,6);u=torch.randn(2,5,2);goal=torch.randn(2,6)
    expected=torch.stack([(x.rollout(z,u)[:,-1]-goal).square().mean(-1) for x in [f,g]]).mean(0)+.1*torch.diff(u,dim=1).square().mean((1,2))
    np.testing.assert_allclose(cost(p,jnp.asarray(z.numpy()),jnp.asarray(goal.numpy()),jnp.asarray(u.numpy())),expected.detach().numpy(),atol=2e-6,rtol=2e-6)


def test_repeat_last_warm_start():
    u=jnp.arange(2*5*2).reshape(2,5,2)
    expected=np.concatenate([np.asarray(u)[:,2:],np.repeat(np.asarray(u)[:,-1:],2,1)],1)
    np.testing.assert_array_equal(shift_warm_start(u,2),expected)


def build_model(m=2):
    from stable_pretraining.backbone.utils import vit_hf
    from stable_worldmodel.wm.lewm.module import MLP
    p=FourierPredictor(input_dim=192,action_dim=m*5,num_frequencies=8)
    return LeWM(encoder=vit_hf(size='tiny',image_size=28,patch_size=14,pretrained=False,use_mask_token=False),
        predictor=p,action_encoder=nn.Identity(),projector=MLP(input_dim=192,output_dim=192,hidden_dim=32,norm_fn=nn.BatchNorm1d),pred_proj=nn.Identity())


def test_real_encoder_upstream_loss_gradient_flow_and_block_targets():
    from omegaconf import OmegaConf
    model=build_model();model.train()
    cfg=OmegaConf.create({'model':{'_target_':'stable_worldmodel.wm.lewm.LeWM'},'wm':{'history_size':3,'num_preds':1},'loss':{'sigreg':{'weight':.09}}})
    shell=SimpleNamespace(model=model,sigreg=UpstreamSIGReg(num_proj=32),log_dict=lambda *a,**k:None)
    pixels=torch.randn(2,4,3,28,28);actions=torch.randn(2,4,10)
    output=swm_forward(shell,dict(pixels=pixels,action=actions),stage='fit',cfg=cfg)
    z=output['emb'];z.retain_grad()
    pred=model.predict(z[:,:3],actions[:,:3])
    torch.testing.assert_close(output['pred_loss'],(pred-z[:,1:]).square().mean())
    output['loss'].backward()
    assert all(model.predictor.dynamics.state_dict()[k].shape==p.shape for k,p in model.predictor.dynamics.named_parameters())
    for name,p in [('encoder',model.encoder.embeddings.patch_embeddings.projection.weight),('projector',model.projector.net[-1].weight),*model.predictor.dynamics.named_parameters()]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0,name
    assert (z.grad.norm(dim=(0,2))>0).all()


def test_cem_rollout_matches_primitive_dynamics():
    model=build_model().eval();batch,samples,h=2,3,4
    image=torch.randn(batch,1,3,28,28);actions=torch.randn(batch,samples,h,10)
    info=dict(pixels=image[:,None].expand(-1,samples,-1,-1,-1,-1))
    with torch.no_grad():
        initial=model.encode({'pixels':image})['emb'][:,0]
        output=model.rollout(info,actions)['predicted_emb']
        z=initial[:,None].expand(-1,samples,-1)
        expected=[z]
        for block in actions.unbind(2):
            z=model.predictor.dynamics.rollout(z,block.reshape(batch,samples,5,2))[...,-1,:];expected.append(z)
        torch.testing.assert_close(output,torch.stack(expected,2),atol=2e-6,rtol=2e-6)


def test_current_sqp_requires_training_normalization():
    model=build_model().eval();solver=LegacyProjectedGNSolver(ShootingCostEvaluator(model,GoalMSE()),device='cpu')
    with pytest.raises(ValueError,match='training_metadata'):
        solver.configure(action_space=Box(-1,1,shape=(2,2),dtype=np.float32),n_envs=2,
            config=PlanConfig(horizon=5,receding_horizon=1,action_block=5))


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_cem_policy_action_normalization_and_warm_replanning(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No CUDA')
    from stable_worldmodel.policy import WorldModelPolicy
    from stable_worldmodel.planning.solver.cem import CEMSolver
    from sklearn.preprocessing import StandardScaler
    model=build_model(m=5).to(device).eval()
    class RecordingCEM(CEMSolver):
        def solve(self,info_dict,init_action=None):
            self.inputs=getattr(self,'inputs',[])+[None if init_action is None else init_action.clone()]
            self.outputs=super().solve(info_dict,init_action)
            return self.outputs
    solver=RecordingCEM(ShootingCostEvaluator(model,GoalMSE()),num_samples=4,topk=2,n_steps=2,device=device)
    config=PlanConfig(horizon=2,receding_horizon=1,action_block=5,history_len=1,warm_start=True)
    raw=np.random.default_rng(84).normal(size=(64,5)).astype('float32')*np.arange(1,6)+np.arange(5)
    scaler=StandardScaler().fit(raw)
    policy=WorldModelPolicy(solver,config,process={'action':scaler})
    env=SimpleNamespace(num_envs=2,action_space=Box(-1,1,shape=(2,5),dtype=np.float32),single_action_space=Box(-1,1,shape=(5,),dtype=np.float32))
    policy.set_env(env)
    info=dict(pixels=torch.randn(2,1,3,28,28),goal=torch.randn(2,1,3,28,28),action=np.zeros((2,1,5),dtype=np.float32),terminated=np.zeros(2,dtype=bool))
    with torch.no_grad():
        action=policy.get_action(dict(info))
        planned=solver.outputs['actions'].clone();expected=scaler.inverse_transform(planned[:,0,:5].numpy())
        np.testing.assert_allclose(action,expected,atol=1e-6)
        for step in range(1,5):
            action=policy.get_action(dict(info))
            np.testing.assert_allclose(action,scaler.inverse_transform(planned[:,0,step*5:(step+1)*5].numpy()),atol=1e-6)
        policy.get_action(dict(info))
    assert len(solver.inputs)==2
    torch.testing.assert_close(solver.inputs[1],planned[:,1:],atol=0,rtol=0)


def test_legacy_sqp_normalization_conversion_and_repeat_tail(monkeypatch):
    from sklearn.preprocessing import StandardScaler
    import stable_worldmodel.data as data
    current=build_model().eval()
    model=FourierWorldModel(current.encoder,current.predictor.dynamics,projector=current.projector,
        action_block=5,action_mean=[1.,2.],action_scale=[.5,.7]).eval()
    raw=np.random.default_rng(85).normal(size=(64,2)).astype('float32')*.2
    stats=StandardScaler().fit(raw)
    monkeypatch.setattr(data,'load_dataset',lambda *a,**k:SimpleNamespace(get_col_data=lambda key:raw))
    solver=LegacyProjectedGNSolver(ShootingCostEvaluator(model,GoalMSE()),iterations=0,bound=100,device='cpu',stats_dataset='fake')
    solver.configure(action_space=Box(-1,1,shape=(2,2),dtype=np.float32),n_envs=2,config=PlanConfig(horizon=2,receding_horizon=1,action_block=5))
    warm=torch.randn(2,1,10)
    info=dict(pixels=torch.randn(2,1,3,28,28),goal=torch.randn(2,1,3,28,28),action=torch.zeros(2,1,2))
    result=solver.solve(info,warm)['actions'].reshape(2,10,2)
    expected=torch.cat([warm.reshape(2,5,2),warm.reshape(2,5,2)[:,-1:].expand(-1,5,-1)],1)
    torch.testing.assert_close(result,expected,atol=3e-6,rtol=3e-6)
