import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fourier.ilqr import ilqr_step, _right_transition, TorchILQRSolver
from fourier.predictor import FourierDynamics, LinearDynamics, AdjacentHistoryDynamics


class Linear(torch.nn.Module):
    def __init__(self,a,b):
        super().__init__();self.register_buffer('a',a);self.register_buffer('b',b)
    def forward(self,x,u):return x@self.a.T+u@self.b.T
    def local_jacobians(self,x,u):return self.a.expand(*x.shape[:-1],*self.a.shape),self.b.expand(*x.shape[:-1],*self.b.shape)


def condensed(dynamics,x,goal,horizon,m,smoothness,magnitude):
    # Independent autograd condensing of the full linear trajectory, not an
    # iLQR backward pass or the production analytical derivative routine.
    def trajectory(flat):
        z=x
        for u in flat.reshape(horizon,m):z=dynamics(z,u)
        return z[:len(goal)]
    zero=x.new_zeros(horizon*m);j=torch.func.jacrev(trajectory)(zero).numpy()
    e=(trajectory(zero)-goal).numpy();d=len(goal)
    diff=np.eye(horizon*m)[m:]-np.eye(horizon*m)[:-m]
    q=j.T@j/d+magnitude/(horizon*m)*np.eye(horizon*m)
    if horizon>1:q+=smoothness/((horizon-1)*m)*(diff.T@diff)
    return q,j.T@e/d


def test_linear_one_iteration_matches_independent_condensed_lqr():
    torch.manual_seed(5)
    a=torch.eye(3,dtype=torch.double)+torch.randn(3,3,dtype=torch.double)*.03
    b=torch.randn(3,2,dtype=torch.double)*.2;dyn=Linear(a,b)
    x=torch.randn(3,dtype=torch.double);goal=torch.randn(3,dtype=torch.double)
    q,g=condensed(dyn,x,goal,4,2,0.,.2);expected=-np.linalg.solve(q,g)
    initial=torch.randn(2,4,2,dtype=torch.double)*.1
    u,cost,proof=ilqr_step(dyn,x.expand(2,-1),initial,goal.expand(2,-1),-100.,100.,
        iterations=1,damping=1e-12,smoothness=0.,magnitude=.2,max_step=1e6)
    np.testing.assert_allclose(u[0].numpy().ravel(),expected,atol=1e-9,rtol=1e-8)
    torch.testing.assert_close(u[0],u[1],atol=1e-9,rtol=1e-8)
    assert proof['qp_solves']==4 and proof['maximum_scaled_qp_kkt_residual']<=1e-9


def test_smoothness_augmentation_matches_exact_linear_problem():
    dyn=Linear(torch.tensor([[.9,.1],[0.,1.]],dtype=torch.double),torch.tensor([[.2],[.1]],dtype=torch.double))
    x=torch.tensor([.1,-.2],dtype=torch.double);goal=torch.tensor([1.,.5],dtype=torch.double)
    q,g=condensed(dyn,x,goal,5,1,.3,.1)
    u,cost,proof=ilqr_step(dyn,x[None],torch.zeros(1,5,1,dtype=torch.double),goal[None],-100.,100.,
        iterations=1,damping=1e-12,smoothness=.3,magnitude=.1,max_step=1e6)
    np.testing.assert_allclose(u.numpy().ravel(),-np.linalg.solve(q,g),atol=1e-9,rtol=1e-8)
    assert proof['augmented_previous_command']
    expected=(dyn_forward(dyn,x,u[0])-goal).square().mean()+.3*u.diff(dim=1).square().mean()+.1*u.square().mean()
    torch.testing.assert_close(cost[0],expected)


def dyn_forward(dyn,x,u):
    for action in u:x=dyn(x,action)
    return x


def exhaustive(q,g,lo,hi):
    best=None
    for face in itertools.product([-1,0,1],repeat=len(g)):
        active=np.array(face)!=0;free=~active;u=np.zeros(len(g));u[active]=np.where(np.array(face)[active]<0,lo,hi)
        if free.any():u[free]=np.linalg.solve(q[np.ix_(free,free)],-g[free]-q[np.ix_(free,active)]@u[active])
        if np.any(u<lo-1e-10) or np.any(u>hi+1e-10):continue
        value=.5*u@q@u+g@u
        if best is None or value<best[0]:best=(value,u)
    return best[1]


def test_control_limited_iteration_matches_independent_exhaustive_box_solution():
    dyn=Linear(torch.tensor([[1.,.1],[0.,1.]],dtype=torch.double),torch.tensor([[.5,.2],[.1,.4]],dtype=torch.double))
    x=torch.zeros(2,dtype=torch.double);goal=torch.tensor([1.,-.3],dtype=torch.double)
    q,g=condensed(dyn,x,goal,2,2,0.,.15);expected=exhaustive(q,g,-.35,.35)
    u,cost,proof=ilqr_step(dyn,x[None],torch.zeros(1,2,2,dtype=torch.double),goal[None],-.35,.35,
        iterations=10,damping=1e-8,smoothness=0.,magnitude=.15,max_step=1e6)
    np.testing.assert_allclose(u.numpy().ravel(),expected,atol=1e-7,rtol=1e-7)
    assert u.abs().max()<=.35 and proof['maximum_scaled_qp_kkt_residual']<=1e-9


def test_companion_product_matches_full_matrix_with_augmented_command():
    torch.manual_seed(2);n,d,m=9,3,2
    top=torch.randn(2,d,n+m,dtype=torch.double);top[...,-m:]=0
    a=torch.zeros(2,n+m,n+m,dtype=torch.double);a[:,:d]=top;a[:,d:n,:n-d]=torch.eye(n-d)
    c=torch.randn(2,5,n+m,dtype=torch.double)
    torch.testing.assert_close(_right_transition(c,top,(n,d)),c@a,atol=1e-12,rtol=1e-12)


@pytest.mark.parametrize('slew',[0.,.1])
def test_fourier_history_ilqr_is_feasible_and_monotone(slew):
    torch.manual_seed(8)
    dyn=AdjacentHistoryDynamics(FourierDynamics(latent_dim=6,action_dim=2,num_frequencies=4,init_scale=.08),2,'fourier').double()
    x=torch.randn(2,6,dtype=torch.double)*.1;u=torch.randn(2,4,2,dtype=torch.double).clamp(-.5,.5)
    target=torch.ones(2,2,dtype=torch.double)*.5
    out,cost,proof=ilqr_step(dyn,x,u,target,-.5,.5,iterations=4,smoothness=slew)
    assert out.abs().max()<=.5 and torch.isfinite(cost).all() and proof['history_shift_optimized']
    assert all(h['best_after']<=h['best_before'] for h in proof['iteration_history'])


def test_solver_encodes_goal_and_optimizes_inside_inference_mode():
    from gymnasium.spaces import Box
    from stable_worldmodel.planning import ShootingCostEvaluator,GoalMSE
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.predictor=SimpleNamespace(dynamics=LinearDynamics(2,2,init_scale=.1));self.anchor=torch.nn.Parameter(torch.zeros(1))
        def encode(self,info):return {**info,'emb':info['pixels']}
    model=Model().eval().requires_grad_(False)
    cost=ShootingCostEvaluator(model,GoalMSE())
    solver=TorchILQRSolver(cost,[-1.,-1.],[1.,1.],starts=2,iterations=3,diagnostic_commands=True,require_cuda=False)
    solver.configure(action_space=Box(-1,1,(1,2)),n_envs=1,config=SimpleNamespace(horizon=3,action_block=1))
    with torch.inference_mode():out=solver(dict(pixels=torch.zeros(1,1,2),goal=torch.ones(1,1,2)*.1,action=torch.zeros(1,1,2)))
    assert out['actions'].shape==(1,3,2) and solver.diagnostics[-1]['algorithm']=='control_limited_ilqr'
    assert solver.diagnostics[-1]['qp_solves']==9 and solver.diagnostics[-1]['planned_outside_box_commands']==0
    assert model.anchor.grad is None


def test_production_ilqr_rejects_silent_cpu_execution():
    with pytest.raises(ValueError,match='requires a GPU'):
        TorchILQRSolver(None,[-1.,-1.],[1.,1.])


@pytest.mark.parametrize('slew',[0.,.1])
def test_device_backward_qps_match_active_set_reference(slew):
    torch.manual_seed(47)
    dyn=FourierDynamics(latent_dim=8,action_dim=2,num_frequencies=5,init_scale=.2).double()
    x=torch.randn(3,8,dtype=torch.double)*.1;initial=torch.randn(3,5,2,dtype=torch.double)*.2
    target=torch.randn(3,8,dtype=torch.double)*.1
    kwargs=dict(iterations=5,smoothness=slew)
    fast=ilqr_step(dyn,x,initial,target,-.4,.4,**kwargs)
    original=ilqr_step(dyn,x,initial,target,-.4,.4,qp_backend='active_set',**kwargs)
    torch.testing.assert_close(fast[0],original[0],atol=1e-8,rtol=1e-7)
    torch.testing.assert_close(fast[1],original[1],atol=1e-10,rtol=1e-9)
    assert fast[2]['derivatives']=='analytic' and fast[2]['qp_backend']=='enumerated_faces'
