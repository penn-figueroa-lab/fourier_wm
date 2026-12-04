"""Control-limited iLQR with local derivatives and square-root value recursion.

Structured models use analytic derivatives; an opt-in LeWM pilot uses autodiff.
Each iteration recomputes local dynamics, solves the per-time control box QPs,
and rolls out the resulting affine policies through the nonlinear model.
The value approximation is stored as .5*||b + C*dx||^2, avoiding dense latent
Riccati matrices. Adjacent-history shifts are applied without dense products.
See Tassa, Mansard and Todorov, ICRA 2014, Control-Limited DDP; this version
uses first derivatives of dynamics (iLQR), not their second derivatives.
"""
import math
import time

import torch

from .box_qp import solve_box_qp, solve_box_qp_enumerated
from .gauss_newton import TorchGaussNewtonSolver
from .regularized_gn import objective


def _right_transition(matrix, derivative, shift):
    if shift is None:
        return matrix @ derivative
    # A=[top; identity history shift; zero previous-command rows].
    n, d = shift
    result = matrix[..., :d] @ derivative
    result[..., :n-d] += matrix[..., d:n]
    return result


@torch.no_grad()
def ilqr_step(dynamics, state, initial, target, lower, upper, *, iterations=30,
              damping=.01, smoothness=.1, magnitude=0., max_step=1.,
              step_norm='l2', derivative_chunk_size=16, adaptive_damping=True,
              qp_backend='auto',primitive_action_dim=None):
    """Optimize a batched population; bounds and controls use model coordinates.

    The objective is terminal mean-square error plus mean squared command
    magnitude and adjacent-command differences. Damping affects the local
    policy, not the objective. Previous command is an internal augmented state
    when smoothness is nonzero; no penalty is added across planning calls.
    Forward affine-policy commands are clamped to the native box, as in
    control-limited iLQR. This is distinct from clipped shooting GN.
    """
    if iterations < 0 or derivative_chunk_size < 1:
        raise ValueError('Nonnegative iterations and positive derivative chunk required')
    if not all(math.isfinite(v) for v in (damping,smoothness,magnitude,max_step)):
        raise ValueError('Finite iLQR settings required')
    if damping <= 0 or max_step <= 0 or min(smoothness,magnitude) < 0 or step_norm not in {'l2','linf','none'}:
        raise ValueError('Invalid iLQR regularization or step settings')
    if qp_backend not in {'auto', 'active_set'}:
        raise ValueError('Unknown iLQR box-QP backend')
    controls=initial.clamp(lower,upper)
    batch,horizon,m=controls.shape
    n=state.shape[-1];width=target.shape[-1]
    primitive_m=m if primitive_action_dim is None else primitive_action_dim
    if not isinstance(primitive_m,int) or primitive_m<1 or m%primitive_m:
        raise ValueError('Primitive action dimension must divide the block control width')
    block=m//primitive_m
    if horizon < 1 or not 1<=width<=n or state.shape!=(batch,n) or target.shape!=(batch,width):
        raise ValueError('Invalid iLQR state, target or horizon')
    if not all(torch.isfinite(v).all() for v in (state,controls,target)):
        raise ValueError('Finite state, controls and target required')
    slew=smoothness>0 and horizon*block>1
    augmented=n+m if slew else n
    start=torch.cat((state,state.new_zeros(batch,m)),-1) if slew else state
    adjacent=hasattr(dynamics,'observation_dim')
    shift=(n,dynamics.observation_dim) if adjacent else None
    identity=torch.eye(m,device=state.device,dtype=torch.float64)
    within=identity[primitive_m:]-identity[:-primitive_m]
    regularization=torch.full((batch,),damping,device=state.device,dtype=torch.float64)
    weights=state.new_tensor([1.,.5,.25,.125,0.])
    rows=torch.arange(batch,device=state.device)

    def cost(states,commands):
        return objective(states[...,-1,:width],target,primitive_controls(commands),smoothness,magnitude)

    def primitive_controls(commands):
        return commands.reshape(*commands.shape[:-2],horizon*block,primitive_m)

    def simulate(commands):
        trajectory=[start]
        for k,action in enumerate(commands.unbind(1)):
            z=transition(k,trajectory[-1][...,:n],action)
            trajectory.append(torch.cat((z,action),-1) if slew else z)
        return torch.stack(trajectory,1)

    def transition(k,z,u):
        return dynamics.transition_at(k,z,u) if getattr(dynamics,'stage_dependent',False) else dynamics(z,u)

    states=simulate(controls)
    costs=cost(states,controls)
    if not torch.isfinite(costs).all():raise ValueError('Nonfinite initial iLQR objective')
    history=[];maximum_kkt=costs.new_zeros((),dtype=torch.float64)
    valid_factors=torch.ones((),device=state.device,dtype=torch.bool)
    monotone=valid_factors.clone();qp_solves=0;backward_seconds=forward_seconds=0.
    enumerated=qp_backend=='auto' and m<=5
    events=[]
    for _ in range(iterations):
        begin=time.perf_counter()
        if state.is_cuda:
            marks=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            marks[0].record()
        # Derivative chunks cap dense local-Jacobian scratch memory. Only the
        # newest-frame derivative is retained for companion/history dynamics.
        if getattr(dynamics,'stage_dependent',False):
            a_sequence,b_sequence=dynamics.trajectory_jacobians(states[:,:-1,:n],controls,derivative_chunk_size)
        else:
            zs=states[:,:-1,:n].reshape(-1,n);us=controls.reshape(-1,m)
            aa=[];bb=[]
            for index in range(0,len(zs),derivative_chunk_size):
                a,b=dynamics.local_jacobians(zs[index:index+derivative_chunk_size],us[index:index+derivative_chunk_size])
                aa.append((a[...,:shift[1],:] if adjacent else a).clone())
                bb.append(b)
            a_sequence=torch.cat(aa).reshape(batch,horizon,-1,n)
            b_sequence=torch.cat(bb).reshape(batch,horizon,n,m)
        residual=(states[:,-1,:width]-target).double()/math.sqrt(width)
        factor=torch.eye(augmented,device=state.device,dtype=torch.float64)[:width]
        factor=factor.expand(batch,-1,-1)/math.sqrt(width)
        feedforward=[];feedback=[]
        for k in range(horizon-1,-1,-1):
            a=a_sequence[:,k].double();b=b_sequence[:,k].double()
            if slew:
                a=torch.nn.functional.pad(a,(0,m))
                if not adjacent:a=torch.nn.functional.pad(a,(0,0,0,m))
                b=torch.cat((b,identity.expand(batch,-1,-1)),-2)
            dx=_right_transition(factor,a,shift)
            du=factor@b
            if magnitude>0:
                scale=math.sqrt(magnitude/(horizon*m))
                residual=torch.cat((residual,scale*controls[:,k].double()),-1)
                dx=torch.cat((dx,dx.new_zeros(batch,m,augmented)),-2)
                du=torch.cat((du,scale*identity.expand(batch,-1,-1)),-2)
            if slew:
                scale=math.sqrt(smoothness/((horizon*block-1)*primitive_m))
                # Consecutive primitive commands within each learned block.
                if block>1:
                    residual=torch.cat((residual,scale*(controls[:,k,primitive_m:]-controls[:,k,:-primitive_m]).double()),-1)
                    dx=torch.cat((dx,dx.new_zeros(batch,m-primitive_m,augmented)),-2)
                    du=torch.cat((du,(scale*within).expand(batch,-1,-1)),-2)
                # Last primitive command of the preceding executed block.
                if k>0:
                    residual=torch.cat((residual,scale*(controls[:,k,:primitive_m]-states[:,k,-primitive_m:]).double()),-1)
                    stage=dx.new_zeros(batch,primitive_m,augmented)
                    stage[...,-primitive_m:]=-scale*identity[:primitive_m,:primitive_m]
                    dx=torch.cat((dx,stage),-2)
                    du=torch.cat((du,(scale*identity[:primitive_m]).expand(batch,-1,-1)),-2)
            gradient=(du.transpose(-1,-2)@residual[...,None]).squeeze(-1)
            normal=du.transpose(-1,-2)@du+regularization[:,None,None]*identity
            cross=du.transpose(-1,-2)@dx
            lo=(lower-controls[:,k]).double();hi=(upper-controls[:,k]).double()
            if enumerated:
                step,certificate=solve_box_qp_enumerated(normal,gradient,lo,hi)
            else:
                step,proof=solve_box_qp(normal,gradient,lo,hi)
                certificate=maximum_kkt.new_tensor(proof['maximum_scaled_kkt_residual'])
            maximum_kkt=torch.maximum(maximum_kkt,certificate);qp_solves+=1
            # Clamped controls have zero feedback. Factor the free subspace,
            # including cross-control coupling, rather than clipping an LQR gain.
            active=(torch.isclose(step,lo,rtol=0,atol=1e-10)|torch.isclose(step,hi,rtol=0,atol=1e-10))
            free=(~active).double()
            reduced=normal*free[:,:,None]*free[:,None,:]+identity*(1-free)[:,None,:]
            chol,info=torch.linalg.cholesky_ex(reduced,check_errors=False)
            valid_factors &= (info==0).all()
            intermediate=torch.linalg.solve_triangular(chol,-cross*free[:,:,None],upper=False)
            gain=torch.linalg.solve_triangular(chol.transpose(-1,-2),intermediate,upper=True)
            residual=residual+(du@step[...,None]).squeeze(-1)
            factor=dx+du@gain
            feedforward.append(step);feedback.append(gain)
        kk=torch.stack(feedforward[::-1],1);gains=torch.stack(feedback[::-1],1)
        backward_seconds+=time.perf_counter()-begin
        if state.is_cuda:marks[1].record()
        begin=time.perf_counter()
        if step_norm=='none':
            scales=kk.new_ones(batch)
        else:
            size=kk.flatten(1).norm(dim=-1) if step_norm=='l2' else kk.flatten(1).abs().amax(-1)
            scales=max_step/size.clamp_min(max_step)
        alphas=scales[:,None]*weights[None]
        trial=start[:,None].expand(-1,len(weights),-1)
        trial_states=[trial];trial_controls=[]
        for k in range(horizon):
            deviation=(trial-states[:,None,k]).double()
            increment=alphas[:,:,None].double()*kk[:,None,k]+torch.einsum('bmn,bwn->bwm',gains[:,k],deviation)
            action=(controls[:,None,k]+increment).to(controls.dtype).clamp(lower,upper)
            z=transition(k,trial[...,:n].reshape(-1,n),action.reshape(-1,m)).reshape(batch,len(weights),n)
            trial=torch.cat((z,action),-1) if slew else z
            trial_states.append(trial);trial_controls.append(action)
        candidate_states=torch.stack(trial_states,2)
        candidate_controls=torch.stack(trial_controls,2)
        values=objective(candidate_states[:,:,-1,:width],target[:,None],primitive_controls(candidate_controls),smoothness,magnitude)
        values=torch.where(torch.isfinite(values),values,torch.full_like(values,float('inf')))
        # Keep the exact incumbent, not a numerically recomputed alpha=0 case.
        candidate_states[:,-1]=states;candidate_controls[:,-1]=controls;values[:,-1]=costs
        choice=values.argmin(-1)
        new_costs=values[rows,choice]
        monotone &= (new_costs<=costs).all()
        improved=new_costs<costs-1e-7*(1+costs.abs())
        history.append(torch.stack((costs.min().double(),new_costs.min().double(),
                       (new_costs<costs).sum().double(),regularization.min(),regularization.max())))
        if adaptive_damping:
            regularization=torch.where(improved,regularization*.5,regularization*10).clamp(1e-9,1e9)
        states=candidate_states[rows,choice];controls=candidate_controls[rows,choice];costs=new_costs
        forward_seconds+=time.perf_counter()-begin
        if state.is_cuda:
            marks[2].record();events.append(marks)
    if events:
        events[-1][-1].synchronize()
        backward_seconds=sum(a.elapsed_time(b) for a,b,_ in events)/1000
        forward_seconds=sum(b.elapsed_time(c) for _,b,c in events)/1000
    if not bool(valid_factors & monotone & torch.isfinite(maximum_kkt) & (maximum_kkt<=1e-9)):
        raise RuntimeError('iLQR factorization, monotonicity or box-QP KKT certificate failed; no trajectory accepted')
    keys=('best_before','best_after','accepted_starts','minimum_damping','maximum_damping')
    history=[dict(zip(keys,row)) for row in torch.stack(history).cpu().tolist()] if history else []
    for row in history:row['accepted_starts']=int(row['accepted_starts'])
    return controls,costs,dict(algorithm='control_limited_ilqr',input_mode='control_limited',iterations=iterations,
        qp_solves=qp_solves,maximum_scaled_qp_kkt_residual=float(maximum_kkt),
        backward_seconds=backward_seconds,forward_seconds=forward_seconds,
        value_recursion='square_root',history_shift_optimized=adjacent,
        adaptive_damping=adaptive_damping,augmented_previous_command=slew,iteration_history=history,
        primitive_action_dim=primitive_m,commands_per_transition=block,
        compute_device=str(state.device),derivatives=getattr(dynamics,'derivative_method','analytic'),rollout_dtype=str(state.dtype),
        linear_solve_dtype='torch.float64',qp_backend='enumerated_faces' if enumerated else 'active_set',
        timing_method='cuda_events' if state.is_cuda else 'perf_counter')


class TorchILQRSolver(TorchGaussNewtonSolver):
    """Share validated goal encoding, initial starts and action normalization."""
    def __init__(self,*args,adaptive_damping=True,require_cuda=True,allow_autodiff=False,**kwargs):
        if kwargs.get('compile_mode'):raise ValueError('Compiled iLQR requires separate acceptance')
        if require_cuda and torch.device(kwargs.get('device','cpu')).type!='cuda':
            raise ValueError('iLQR evaluation requires a GPU; set require_cuda=False only for CPU diagnostics')
        super().__init__(*args,**kwargs)
        self.adaptive_damping=adaptive_damping
        self.require_cuda=require_cuda
        self.allow_autodiff=allow_autodiff

    def _autodiff_trajectory(self,model,context,past,initial):
        if not self.allow_autodiff:
            raise ValueError('LeWM iLQR requires explicit allow_autodiff acceptance')
        from .lewm_control import LeWMHistoryDynamics
        dynamics=LeWMHistoryDynamics(model,context.shape[1],self.action_dim)
        return dynamics,dynamics.context_state(context,past),initial

    def _trajectory_optimizer(self,dynamics,state,initial,target):
        if dynamics is None or not hasattr(dynamics,'local_jacobians'):
            raise ValueError('iLQR requires accepted local dynamics derivatives')
        if self.require_cuda and not state.is_cuda:
            raise ValueError('iLQR model and trajectory must reside on the GPU')
        damping=self.damping if self.damping_convention=='mean' else self.damping/(2*target.shape[-1])
        if getattr(dynamics,'derivative_method',None)=='autodiff':
            # LeWM predicts one trained block per transition. Preserve all
            # primitive commands, their order, and their individual native box.
            controls,costs,proof=ilqr_step(dynamics,state.expand(len(initial),-1),
                initial.reshape(len(initial),self.horizon,self.action_dim),target,
                self.lower.repeat(self.cfg.action_block),self.upper.repeat(self.cfg.action_block),
                iterations=self.iterations,damping=damping,smoothness=self.objective_smoothness,
                magnitude=self.objective_magnitude,primitive_action_dim=self.m,
                max_step=self.max_step,step_norm=self.step_norm,adaptive_damping=self.adaptive_damping,
                derivative_chunk_size=self.derivative_chunk_size)
            proof.update(transition_physical_steps=self.cfg.action_block,context_frames=dynamics.history_len,
                initial_context_frames=dynamics.initial_history)
            return controls.reshape_as(initial),costs,proof
        return ilqr_step(dynamics,state.expand(len(initial),-1),initial,target,self.lower,self.upper,
            iterations=self.iterations,damping=damping,smoothness=self.objective_smoothness,magnitude=self.objective_magnitude,
            max_step=self.max_step,step_norm=self.step_norm,adaptive_damping=self.adaptive_damping)
