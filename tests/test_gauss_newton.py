import pytest
import torch
from types import SimpleNamespace
from gymnasium.spaces import Box
from stable_worldmodel.planning import ShootingCostEvaluator, GoalMSE
from fourier.gauss_newton import projected_step, TorchGaussNewtonSolver
from fourier.predictor import FourierDynamics, FourierBilinearDynamics, LinearDynamics, BilinearDynamics, AdjacentHistoryDynamics


@pytest.mark.parametrize('cls,kind',[(LinearDynamics,'linear'),(BilinearDynamics,'bilinear'),(FourierDynamics,'fourier'),(FourierBilinearDynamics,'fourier_bilinear')])
def test_adjacent_analytic_tangents_and_feedback_jacobians(cls,kind):
    torch.manual_seed(14)
    args=dict(latent_dim=6,action_dim=2,init_scale=.1)
    if 'fourier' in kind:args['num_frequencies']=5
    model=AdjacentHistoryDynamics(cls(**args),2,kind).double()
    z=torch.randn(2,6,dtype=torch.double);u=torch.randn(2,3,2,dtype=torch.double)
    terminal,jac=model.terminal_with_action_jacobian(z,u)
    expected=torch.func.vmap(torch.func.jacrev(lambda s,a:model.rollout(s,a)[-1],argnums=1))(z,u).flatten(-2)
    torch.testing.assert_close(terminal,model.rollout(z,u)[:,-1],rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(jac,expected,rtol=1e-10,atol=1e-10)
    a,b=model.local_jacobians(z,u[:,0])
    ref=torch.func.vmap(torch.func.jacrev(model,argnums=(0,1)))(z,u[:,0])
    torch.testing.assert_close(a,ref[0],rtol=1e-10,atol=1e-10)
    torch.testing.assert_close(b,ref[1],rtol=1e-10,atol=1e-10)
    eps=1e-5;change=torch.randn_like(u)
    fd=(model.rollout(z,u+eps*change)[:,-1]-model.rollout(z,u-eps*change)[:,-1])/(2*eps)
    torch.testing.assert_close((jac@change.flatten(-2)[...,None]).squeeze(-1),fd,rtol=1e-7,atol=1e-7)


def test_batched_gn_solves_linear_goal_and_respects_native_boxes():
    initial=torch.zeros(4,3,2,dtype=torch.double)
    def terminal(u):return u.sum(-2)
    def linearize(u):return terminal(u),torch.eye(2,dtype=u.dtype).repeat(1,3).expand(len(u),-1,-1)
    goal=torch.tensor([[2.,-1.]]).double().expand(4,-1)
    result,cost=projected_step(terminal,linearize,initial,goal,torch.tensor(-.8),torch.tensor(.8),20,1e-4,1.)
    assert result.abs().max()<=.8+1e-7 and cost.max()<1e-12


def test_correlated_large_float32_tangents_preserve_damping_and_model_dtype():
    torch.manual_seed(91)
    matrix=1000*(torch.randn(192,1)@torch.randn(1,50))
    initial=torch.zeros(2,25,2)
    goal=(matrix@torch.full((50,),.001)).expand(2,-1)
    def terminal(u):return u.flatten(-2)@matrix.T
    def linearize(u):return terminal(u),matrix.expand(len(u),-1,-1)
    result,cost=projected_step(terminal,linearize,initial,goal,torch.tensor(-1.),torch.tensor(1.),3,.01,1.)
    assert result.dtype==torch.float32 and torch.isfinite(result).all() and torch.isfinite(cost).all()
    assert result.abs().max()<=1 and (cost<(goal.square().mean(-1))).all()


def test_float32_normal_solve_matches_double_precision_reference_on_regular_problem():
    torch.manual_seed(3)
    matrix=torch.randn(12,6)
    goal=torch.randn(2,12)
    def run(dtype):
        a=matrix.to(dtype);target=goal.to(dtype);initial=torch.zeros(2,3,2,dtype=dtype)
        def terminal(u):return u.flatten(-2)@a.T
        def linearize(u):return terminal(u),a.expand(len(u),-1,-1)
        return projected_step(terminal,linearize,initial,target,torch.tensor(-1.),torch.tensor(1.),1,.01,1.)
    controls,cost=run(torch.float32);reference,reference_cost=run(torch.float64)
    torch.testing.assert_close(controls.double(),reference,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(cost.double(),reference_cost,rtol=1e-5,atol=1e-6)


class ToyLeWM(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.eye(2));self.predictor=SimpleNamespace(num_frames=3)
    def encode(self,info):
        info['emb']=info['pixels'];return info
    def rollout(self,info,actions):
        emb=info['emb']
        # Five recorded primitive commands, not five repetitions of one action.
        increments=actions.reshape(*actions.shape[:3],5,2).sum(-2)
        info['predicted_emb']=torch.cat((emb,emb[:,:,-1:]+increments.cumsum(-2)),dim=2)
        return info


def test_lewm_gn_autodiff_works_inside_evaluation_inference_mode():
    model=ToyLeWM().eval().requires_grad_(False)
    cost=ShootingCostEvaluator(model,GoalMSE())
    solver=TorchGaussNewtonSolver(cost,[-1.,-1.],[1.,1.],starts=2,iterations=3)
    cfg=SimpleNamespace(horizon=1,action_block=5)
    solver.configure(action_space=Box(-1,1,(1,2)),n_envs=1,config=cfg)
    with torch.inference_mode():
        info=dict(pixels=torch.zeros(1,1,2),goal=torch.ones(1,1,2),action=torch.zeros(1,1,2))
        out=solver(info)
    assert out['actions'].shape==(1,1,10)
    assert out['costs'][0]<1e-5
    assert all(p.grad is None for p in model.parameters())
    assert solver.diagnostics[-1]['derivatives']=='autodiff'
