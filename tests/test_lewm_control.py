"""Independent rollout and derivative checks for the LeWM controller adapter."""
from types import SimpleNamespace

import pytest
import torch

from fourier.lewm_control import LeWMHistoryDynamics
from fourier.ilqr import ilqr_step


def model_for(history):
    from stable_worldmodel.wm.lewm.lewm import LeWM
    class Predictor(torch.nn.Module):
        def __init__(self):
            super().__init__();self.num_frames=history
        def forward(self,z,a):
            return .7*z+.1*torch.tanh(z.cumsum(1))+.2*a.cumsum(1)
    return LeWM(torch.nn.Identity(),Predictor(),torch.nn.Linear(2,3,bias=False)).double().eval()


@pytest.mark.parametrize('history',[1,3])
def test_history_transition_matches_original_lewm_rollout_and_full_autodiff(history):
    torch.manual_seed(8);model=model_for(history)
    emb=torch.randn(2,history,3,dtype=torch.double)
    past=torch.randn(2,history-1,2,dtype=torch.double)
    commands=torch.randn(2,4,2,dtype=torch.double)
    dyn=LeWMHistoryDynamics(model,history,2);state=dyn.context_state(emb,past)
    original=model.rollout({'pixels':torch.empty(2,1,history,1,1,1),
        'emb':emb[:,None],'action_history':past[:,None]},commands[:,None])['predicted_emb'][:,0]
    for k in range(4):
        a,b=dyn.local_jacobians(state,commands[:,k])
        ref_a,ref_b=torch.func.vmap(torch.func.jacrev(dyn,argnums=(0,1)))(state,commands[:,k])
        torch.testing.assert_close(a,ref_a,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(b,ref_b,rtol=1e-12,atol=1e-12)
        # Central differences independently check both model and history shifts.
        direction=torch.randn_like(state);du=torch.randn_like(commands[:,k]);eps=1e-6
        finite=(dyn(state+eps*direction,commands[:,k]+eps*du)-dyn(state-eps*direction,commands[:,k]-eps*du))/(2*eps)
        torch.testing.assert_close(finite,(a@direction[...,None]+b@du[...,None]).squeeze(-1),rtol=1e-7,atol=1e-8)
        state=dyn(state,commands[:,k])
        torch.testing.assert_close(state[:,:3],original[:,history+k],rtol=1e-12,atol=1e-12)


def test_autodiff_ilqr_has_native_bounds_and_nonincreasing_objective():
    torch.manual_seed(9);model=model_for(3)
    dyn=LeWMHistoryDynamics(model,3,2)
    state=dyn.context_state(torch.randn(2,3,3,dtype=torch.double),torch.randn(2,2,2,dtype=torch.double))
    initial=torch.randn(2,4,2,dtype=torch.double).clamp(-.5,.5);goal=torch.zeros(2,3,dtype=torch.double)
    out,cost,proof=ilqr_step(dyn,state,initial,goal,-.5,.5,iterations=3,step_norm='none')
    assert out.abs().max()<=.5 and torch.isfinite(cost).all()
    assert proof['derivatives']=='autodiff' and proof['maximum_scaled_qp_kkt_residual']<=1e-9
    assert all(x['best_after']<=x['best_before'] for x in proof['iteration_history'])


@pytest.mark.parametrize('initial_history',[1,2])
def test_causal_warmup_matches_original_without_fabricating_frames(initial_history):
    torch.manual_seed(73);model=model_for(3)
    emb=torch.randn(2,initial_history,3,dtype=torch.double)
    past=torch.randn(2,initial_history-1,2,dtype=torch.double)
    commands=torch.randn(2,5,2,dtype=torch.double)
    dyn=LeWMHistoryDynamics(model,initial_history,2);state=dyn.context_state(emb,past)
    reference=model.rollout(dict(pixels=torch.empty(2,1,initial_history,1,1,1),
        emb=emb[:,None],action_history=past[:,None]),commands[:,None])['predicted_emb'][:,0]
    for k in range(5):
        a,b=dyn.local_jacobians(state,commands[:,k],k)
        fn=lambda x,u:dyn.transition_at(k,x,u)
        ra,rb=torch.func.vmap(torch.func.jacrev(fn,argnums=(0,1)))(state,commands[:,k])
        torch.testing.assert_close(a,ra,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(b,rb,rtol=1e-12,atol=1e-12)
        state=fn(state,commands[:,k])
        torch.testing.assert_close(state[:,:3],reference[:,initial_history+k],rtol=1e-12,atol=1e-12)
    # The formal time-varying iLQR rollout must use the same causal schedule.
    state=dyn.context_state(emb,past);goal=torch.zeros(2,3,dtype=torch.double)
    _,cost,proof=ilqr_step(dyn,state,commands,goal,-5.,5.,iterations=0,smoothness=0.)
    torch.testing.assert_close(cost,(reference[:,-1]-goal).square().mean(-1),rtol=1e-12,atol=1e-12)


def test_incomplete_context_and_training_dropout_rejected():
    model=model_for(3)
    with pytest.raises(ValueError,match='exceeds'):LeWMHistoryDynamics(model,4,2)
    with pytest.raises(ValueError,match='eval'):LeWMHistoryDynamics(model.train(),3,2)


def test_solver_keeps_primitive_order_and_encodes_outside_optimization():
    from gymnasium.spaces import Box
    from stable_worldmodel.planning import ShootingCostEvaluator,GoalMSE
    from fourier.ilqr import TorchILQRSolver
    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__();self.anchor=torch.nn.Parameter(torch.zeros(1));self.calls=0
        def forward(self,pixels,**kwargs):
            self.calls+=1
            return SimpleNamespace(last_hidden_state=pixels[:,None]+self.anchor)
    model=model_for(3).float();model.encoder=Encoder();model.eval().requires_grad_(False)
    solver=TorchILQRSolver(ShootingCostEvaluator(model,GoalMSE()),[-.5],[.5],
        starts=2,iterations=2,step_norm='none',require_cuda=False,allow_autodiff=True)
    solver.configure(action_space=Box(-.5,.5,(1,1)),n_envs=1,
        config=SimpleNamespace(horizon=3,action_block=2))
    with torch.inference_mode():
        result=solver(dict(pixels=torch.randn(1,3,3)*.1,goal=torch.zeros(1,1,3),
            action_history=torch.randn(1,2,2)*.1,action=torch.zeros(1,3,2)))
    assert result['actions'].shape==(1,3,2)
    assert result['actions'].abs().max()<=.5
    assert model.encoder.calls==2  # observation context once, goal once
    assert solver.diagnostics[-1]['transition_physical_steps']==2
    assert solver.diagnostics[-1]['derivatives']=='autodiff'
    assert all(p.grad is None for p in model.parameters())


def test_float32_gn_native_face_remains_feasible_across_iterations():
    from fourier.regularized_gn import projected_step
    # Non-binary faces reproduce the conversion boundary, unlike +/-1 boxes.
    lo=torch.tensor([-4.7646,-4.8760]);hi=torch.tensor([4.8396,4.8096])
    initial=torch.zeros(8,5,2);goal=torch.full((8,2),100.)
    def terminal(u):return u.sum(1)
    def linearize(u):
        return terminal(u),torch.eye(2).repeat(1,5).expand(len(u),-1,-1)
    out,cost=projected_step(terminal,linearize,initial,goal,lo,hi,
        iterations=10,damping=.00001,smoothness=0.,step_norm='none',input_mode='box_qp')
    assert ((out>=lo)&(out<=hi)).all() and torch.isfinite(cost).all()
