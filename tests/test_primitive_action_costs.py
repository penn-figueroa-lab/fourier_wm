"""Compare block-stage penalties against independent primitive-time problems."""
import numpy as np
import pytest
import torch
from fourier.ilqr import ilqr_step
from fourier.regularized_gn import projected_step,objective,SlewGoalObjective


class BlockLinear(torch.nn.Module):
    def __init__(self,a,b,block):
        super().__init__();self.a=a;self.b=b;self.block=block
        self.aa=torch.linalg.matrix_power(a,block)
        self.bb=torch.cat([torch.linalg.matrix_power(a,block-1-k)@b for k in range(block)],-1)
    def forward(self,x,u):return x@self.aa.T+u@self.bb.T
    def local_jacobians(self,x,u):
        return self.aa.expand(*x.shape[:-1],*self.aa.shape),self.bb.expand(*x.shape[:-1],*self.bb.shape)


@pytest.mark.parametrize('blocks',[1,3])
@pytest.mark.parametrize('primitive_m',[1,2])
def test_block_ilqr_matches_independent_primitive_time_quadratic(blocks,primitive_m):
    torch.manual_seed(19);block=3;steps=blocks*block;variables=steps*primitive_m
    a=torch.tensor([[.9,.1],[0.,1.]],dtype=torch.double)
    b=torch.randn(2,primitive_m,dtype=torch.double)*.2
    x=torch.tensor([.1,-.2],dtype=torch.double);goal=torch.tensor([.8,.3],dtype=torch.double)
    def endpoint(flat):
        state=x
        for u in flat.reshape(steps,primitive_m):state=a@state+b@u
        return state
    zero=x.new_zeros(variables);j=torch.func.jacrev(endpoint)(zero).numpy();e=(endpoint(zero)-goal).numpy()
    diff=np.eye(variables)[primitive_m:]-np.eye(variables)[:-primitive_m]
    smooth=.3;mag=.2
    q=j.T@j/2+smooth/(variables-primitive_m)*(diff.T@diff)+mag/variables*np.eye(variables)
    expected=-np.linalg.solve(q,j.T@e/2)
    dyn=BlockLinear(a,b,block)
    u,cost,proof=ilqr_step(dyn,x[None],torch.zeros(1,blocks,block*primitive_m,dtype=torch.double),
        goal[None],-100.,100.,iterations=1,damping=1e-12,smoothness=smooth,magnitude=mag,
        step_norm='none',primitive_action_dim=primitive_m)
    np.testing.assert_allclose(u.numpy().ravel(),expected,rtol=1e-8,atol=1e-9)
    actual=u.reshape(1,steps,primitive_m)
    torch.testing.assert_close(cost,objective(endpoint(u.flatten())[None],goal[None],actual,smooth,mag))
    assert proof['commands_per_transition']==block


def test_gn_magnitude_and_slew_match_independent_condensed_solution():
    torch.manual_seed(31);j=torch.randn(3,6,dtype=torch.double);target=torch.randn(1,3,dtype=torch.double)
    diff=np.eye(6)[2:]-np.eye(6)[:-2]
    q=j.numpy().T@j.numpy()/3+.2/4*(diff.T@diff)+.3/6*np.eye(6)
    expected=np.linalg.solve(q,j.numpy().T@target.numpy()[0]/3)
    terminal=lambda u:u.flatten(1)@j.T
    linearize=lambda u:(terminal(u),j[None].expand(len(u),-1,-1))
    u,cost=projected_step(terminal,linearize,torch.zeros(1,3,2,dtype=torch.double),target,-100.,100.,
        iterations=1,damping=1e-12,smoothness=.2,magnitude=.3,step_norm='none',input_mode='box_qp')
    np.testing.assert_allclose(u.numpy().ravel(),expected,rtol=1e-8,atol=1e-9)
    torch.testing.assert_close(cost,objective(terminal(u),target,u,.2,.3))


def test_lewm_solver_uses_both_costs_without_changing_its_history():
    from types import SimpleNamespace
    from gymnasium.spaces import Box
    from stable_worldmodel.planning import ShootingCostEvaluator,GoalMSE
    from tests.test_lewm_control import model_for
    from fourier.ilqr import TorchILQRSolver
    class Encoder(torch.nn.Module):
        def __init__(self):super().__init__();self.anchor=torch.nn.Parameter(torch.zeros(1))
        def forward(self,pixels,**kwargs):return SimpleNamespace(last_hidden_state=pixels[:,None]+self.anchor)
    model=model_for(3).float();model.encoder=Encoder();model.eval().requires_grad_(False)
    solver=TorchILQRSolver(ShootingCostEvaluator(model,GoalMSE()),[-.5],[.5],starts=2,iterations=2,
        step_norm='none',require_cuda=False,allow_autodiff=True,objective_smoothness=.1,objective_magnitude=.01)
    solver.configure(action_space=Box(-.5,.5,(1,1)),n_envs=1,config=SimpleNamespace(horizon=3,action_block=2))
    with torch.inference_mode():out=solver(dict(pixels=torch.randn(1,1,3)*.1,goal=torch.zeros(1,1,3),action=torch.zeros(1,3,2)))
    proof=solver.diagnostics[-1]
    assert proof['objective_smoothness']==.1 and proof['objective_magnitude']==.01
    assert proof['initial_context_frames']==1 and proof['context_frames']==3
    assert proof['primitive_action_dim']==1 and proof['commands_per_transition']==2
    assert out['actions'].abs().max()<=.5 and proof['final_best']<=proof['initial_best']


@pytest.mark.parametrize('reduction',['mean','sum'])
@pytest.mark.parametrize('steps',[1,6])
def test_cem_includes_input_cost_even_with_one_command(reduction,steps):
    from stable_worldmodel.planning import GoalMSE
    base=GoalMSE(goal_key='goal',pred_key='pred',reduction=reduction)
    obj=SlewGoalObjective(base,2,smoothness=.2,magnitude=.3)
    u=torch.arange(steps*2,dtype=torch.double).reshape(1,1,steps,2)/10
    info={'action_candidates':u,'goal':torch.zeros(1,1,3,dtype=torch.double),
          'pred':torch.ones(1,1,1,3,dtype=torch.double)}
    value=obj(info)
    expected=objective(torch.ones(1,1,3,dtype=torch.double),torch.zeros(1,1,3,dtype=torch.double),u,.2,.3)
    torch.testing.assert_close(value,expected*(3 if reduction=='sum' else 1))


@pytest.mark.parametrize('factory_name',['make_gn','make_solver'])
def test_jax_input_cost_matches_one_step_closed_form(factory_name):
    jax=pytest.importorskip('jax');import jax.numpy as jnp
    from fourier import jax_control_kernels as kernels
    factory=getattr(kernels,factory_name)
    out=factory(iterations=1,smoothness=0.,magnitude=.5,damping=1e-12)(
        {'B':jnp.eye(2),'autonomous_matrix':jnp.zeros((2,2))},jnp.zeros((1,2)),
        jnp.zeros((1,1,2)),jnp.array([[.6,-.3]]),jnp.full(2,-10.),jnp.full(2,10.))
    np.testing.assert_allclose(out[0],[[[.4,-.2]]],atol=1e-8,rtol=1e-8)
    assert float(out[2])<=1e-9
