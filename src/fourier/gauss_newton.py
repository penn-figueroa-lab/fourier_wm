"""GPU-resident damped Gauss--Newton with explicit input-feasibility options.

The default is box-projected shooting. The optional box-QP mode solves its
constrained quadratic subproblem; the iLQR subclass supplies a separate
trajectory optimization strategy while sharing encodings and random starts.
Structured transitions use exact action tangents; LeWM uses autodiff through
its unchanged block rollout. No encoder is differentiated during planning.
"""
import math
import time
import numpy as np
import torch


def projected_step(terminal, linearize, initial, target, lower, upper,
                   iterations=10, damping=.01, max_step=1.):
    """Batched starts, small normal equations, and a non-increasing line search."""
    if iterations < 0 or damping <= 0 or max_step <= 0:
        raise ValueError('Positive damping/step and nonnegative iteration count required')
    controls = initial.clamp(lower, upper)
    n = controls.shape[-2]*controls.shape[-1]
    # Form the small normal equations in double precision. In float32,
    # J.T @ J can lose the positive damping diagonal for large, correlated
    # action tangents, so an algebraically SPD system can fail Cholesky.
    eye = torch.eye(n, device=controls.device, dtype=torch.float64)
    alphas = controls.new_tensor([1., .5, .25, .125, 0.])
    with torch.no_grad():
        for _ in range(iterations):
            predicted, jacobian = linearize(controls)
            width = predicted.shape[-1]
            residual = predicted-target
            solve_jacobian = jacobian.to(torch.float64)
            solve_residual = residual.to(torch.float64)
            hessian = solve_jacobian.transpose(-1,-2)@solve_jacobian/width + damping*eye
            rhs = (solve_jacobian.transpose(-1,-2)@solve_residual[...,None])/width
            # Damping makes this SPD. Cholesky avoids a general LU solve.
            factor = torch.linalg.cholesky(hessian)
            delta = torch.cholesky_solve(rhs, factor).squeeze(-1)
            delta = delta*(max_step/delta.norm(dim=-1,keepdim=True).clamp_min(max_step))
            delta = delta.to(controls.dtype)
            candidates = (controls[:,None]-alphas[None,:,None,None]*delta[:,None].reshape(
                len(controls),1,*controls.shape[-2:])).clamp(lower,upper)
            losses = (terminal(candidates.flatten(0,1))-target[:,None].expand(
                -1,len(alphas),-1).flatten(0,1)).square().mean(-1).reshape(len(controls),-1)
            best = losses.argmin(-1)
            controls = candidates[torch.arange(len(controls),device=controls.device),best]
        costs = (terminal(controls)-target).square().mean(-1)
    return controls, costs


class TorchGaussNewtonSolver:
    def __init__(self, cost, lower, upper, *, iterations=10, starts=8,
                 damping=.01, max_step=1., device='cpu', seed=42,
                 compile_mode=None, derivative_chunk_size=1,
                 objective_smoothness=.1, damping_convention='mean', step_norm='l2',
                 input_mode='projected', diagnostic_commands=False,objective_magnitude=0.):
        if min(starts,derivative_chunk_size)<1 or iterations<0:
            raise ValueError('Invalid starts, derivative chunk size or iterations')
        if not all(math.isfinite(x) and x>0 for x in (damping,max_step)):
            raise ValueError('Positive finite damping and step required')
        self.cost,self.device=cost,torch.device(device)
        self.lower=torch.as_tensor(lower,device=device,dtype=torch.float32)
        self.upper=torch.as_tensor(upper,device=device,dtype=torch.float32)
        if not torch.isfinite(self.lower).all() or not torch.isfinite(self.upper).all() or (self.lower>self.upper).any():
            raise ValueError('Finite ordered primitive bounds required')
        self.iterations,self.starts,self.damping,self.max_step=iterations,starts,damping,max_step
        self.torch_gen=torch.Generator(device=device).manual_seed(seed)
        self.compile_mode=compile_mode
        self.derivative_chunk_size=derivative_chunk_size
        if not math.isfinite(objective_smoothness) or objective_smoothness < 0:
            raise ValueError('Finite nonnegative objective smoothness required')
        if damping_convention not in {'mean','legacy_sum'} or step_norm not in {'l2','linf','none'}:
            raise ValueError('Unknown damping or step convention')
        self.objective_smoothness=objective_smoothness
        if not math.isfinite(objective_magnitude) or objective_magnitude<0:
            raise ValueError('Finite nonnegative input magnitude weight required')
        self.objective_magnitude=objective_magnitude
        self.damping_convention=damping_convention
        self.step_norm=step_norm
        if input_mode not in {'projected','unconstrained','feasible_line_search','box_qp'}:
            raise ValueError('Unknown input feasibility mode')
        self.input_mode=input_mode
        self.diagnostic_commands=diagnostic_commands
        self.compilation_seconds=0.
        self._compiled={}
        self.diagnostics=[]

    def configure(self, *, action_space, n_envs, config):
        self.cfg=config;self.n_envs=n_envs
        self.m=int(np.prod(action_space.shape[1:]))
        self.horizon=config.horizon
        self.action_dim=self.m*config.action_block
        if self.lower.numel()!=self.m:raise ValueError('Primitive action bound dimension differs')

    @torch.inference_mode(False)
    def __call__(self, info_dict, init_action=None):
        model=self.cost.model;device=next(model.parameters()).device
        local={k:v.to(device).clone() for k,v in info_dict.items() if torch.is_tensor(v)}
        if len(local['pixels'])!=1:raise ValueError('Sequential matched evaluations require one environment')
        with torch.no_grad():
            embeddings=local.get('emb')
            if embeddings is None:
                embeddings=model.encode({k:v for k,v in local.items() if k not in {'action','action_history'}})['emb']
            expanded={k:v[:,None] for k,v in local.items()}
            goal=self.cost.encode_goal(model,expanded)[:,-1].reshape(1,-1).detach()
        predictor=model.predictor
        dynamics=getattr(predictor,'dynamics',None)
        structured=dynamics is not None and hasattr(dynamics,'terminal_with_action_jacobian')
        if structured and hasattr(predictor,'context_state') and getattr(predictor,'history_stride_physical_steps',None)!=1:
            raise ValueError('Legacy block-history checkpoint requires its own rollout/controller acceptance')
        length=self.horizon*self.cfg.action_block
        if structured:
            with torch.no_grad():
                state=predictor.context_state(embeddings) if hasattr(predictor,'context_state') else embeddings[:,-1]
            width=goal.shape[-1]
            def endpoint(z,u):return dynamics.rollout(z,u)[...,-1,:width]
            def tangent(z,u):
                value,jac=dynamics.terminal_with_action_jacobian(z,u)
                return value[...,:width],jac[...,:width,:]
            if self.compile_mode:
                key=(length,device.type)
                if key not in self._compiled:
                    if device.type!='cuda':raise ValueError('Compile mode is reserved for allocated GPU acceptance')
                    begin=time.perf_counter()
                    funcs=(torch.compile(endpoint,mode=self.compile_mode,fullgraph=True),
                           torch.compile(tangent,mode=self.compile_mode,fullgraph=True))
                    probe=state.new_zeros(self.starts,length,self.m)
                    with torch.no_grad():
                        funcs[0](state.expand(self.starts,-1),probe)
                        funcs[1](state.expand(self.starts,-1),probe)
                        population=probe.repeat_interleave(5,0)
                        funcs[0](state.expand(len(population),-1),population)
                    torch.cuda.synchronize(device)
                    self.compilation_seconds+=time.perf_counter()-begin
                    self._compiled[key]=funcs
                endpoint,tangent=self._compiled[key]
            # Pass the current state explicitly: compiled kernels never capture
            # a prior task's observation or goal in a Python closure.
            def terminal(u):return endpoint(state.expand(len(u),-1),u)
            def linearize(u):return tangent(state.expand(len(u),-1),u)
        else:
            if getattr(model,'extra_encoders',None):raise ValueError('DINO-WM remains a CEM baseline')
            context=embeddings.detach()
            past=local.get('action_history',context.new_zeros(1,0,self.action_dim))
            def one(u):
                actions=u.reshape(1,1,self.horizon,self.action_dim)
                info={'pixels':local['pixels'][:,None], 'emb':context[:,None],
                      'action_history':past[:,None]}
                return model.rollout(info,actions)['predicted_emb'][0,0,-1]
            def terminal(u):
                return torch.func.vmap(one,chunk_size=self.derivative_chunk_size)(u)
            def linearize(u):
                # Flash attention lacks the forward-AD rule needed by jacfwd.
                # Only the predictor derivative uses the supported math kernel.
                from torch.nn.attention import sdpa_kernel, SDPBackend
                with torch.enable_grad(),sdpa_kernel(SDPBackend.MATH):
                    value=terminal(u)
                    jac=torch.func.vmap(torch.func.jacfwd(one),chunk_size=self.derivative_chunk_size)(u)
                return value.detach(),jac.detach().flatten(-2)
        initial=torch.randn((self.starts,length,self.m),generator=self.torch_gen,device=device)
        initial[0]=0
        if init_action is not None and init_action.numel():
            initial[0]=init_action.to(device).reshape(length,self.m)
        initial=initial.clamp(self.lower,self.upper)
        target=goal.expand(self.starts,-1)
        from .regularized_gn import objective as planning_objective
        qp_diagnostics=[]
        trajectory_diagnostics={}
        if hasattr(self,'_trajectory_optimizer'):
            if not structured:
                if not callable(getattr(self,'_autodiff_trajectory',None)):
                    raise ValueError('This trajectory backend requires explicit structured dynamics')
                dynamics,state,initial=self._autodiff_trajectory(model,context,past,initial)
            controls,costs,trajectory_diagnostics=self._trajectory_optimizer(dynamics,state,initial,target)
            before=trajectory_diagnostics.pop('_initial_costs',None)
            if before is None:
                with torch.no_grad():before=planning_objective(terminal(initial),target,initial,self.objective_smoothness,self.objective_magnitude)
        else:
            with torch.no_grad():before=planning_objective(terminal(initial),target,initial,self.objective_smoothness,self.objective_magnitude)
            if self.objective_magnitude==0 and self.objective_smoothness == 0 and self.damping_convention == 'mean' and self.step_norm == 'l2' and self.input_mode == 'projected':
                controls,costs=projected_step(terminal,linearize,initial,target,self.lower,self.upper,
                    self.iterations,self.damping,self.max_step)
            else:
                from .regularized_gn import projected_step as regularized_step
                controls,costs=regularized_step(terminal,linearize,initial,target,self.lower,self.upper,
                    self.iterations,self.damping,self.max_step,smoothness=self.objective_smoothness,
                    damping_convention=self.damping_convention,step_norm=self.step_norm,input_mode=self.input_mode,
                    qp_diagnostics=qp_diagnostics,magnitude=self.objective_magnitude)
        if not torch.isfinite(controls).all() or not torch.isfinite(costs).all():raise ValueError('Nonfinite GN result')
        if (costs>before+1e-5*(1+before.abs())).any():raise ValueError('GN increased a start objective')
        best=costs.argmin()
        objective=getattr(getattr(self.cost,'base',self.cost),'objective',None)
        factor=goal.shape[-1] if getattr(objective,'reduction','sum')=='sum' else 1
        self.diagnostics.append(dict(derivatives='analytic' if structured else 'autodiff',
            initial_best=float(before.min())*factor,final_best=float(costs.min())*factor,starts=self.starts,
            objective_reduction=getattr(objective,'reduction','sum'),damping_convention=self.damping_convention,
            objective_smoothness=self.objective_smoothness,step_norm=self.step_norm,input_mode=self.input_mode,
            objective_magnitude=self.objective_magnitude,
            physical_horizon=length,iterations=self.iterations,compiled=bool(self.compile_mode and structured)))
        if qp_diagnostics:
            self.diagnostics[-1].update(qp_solves=len(qp_diagnostics),
                maximum_scaled_qp_kkt_residual=max(v['maximum_scaled_kkt_residual'] for v in qp_diagnostics),
                maximum_qp_iterations=max(v['iterations'] for v in qp_diagnostics))
        self.diagnostics[-1].update(trajectory_diagnostics)
        if self.diagnostic_commands:
            selected=controls[best]
            limited=selected.clamp(self.lower,self.upper)
            excess=torch.maximum((self.lower-selected).clamp_min(0),(selected-self.upper).clamp_min(0))
            with torch.no_grad():
                limited_cost=planning_objective(terminal(limited[None]),target[:1],limited[None],self.objective_smoothness,self.objective_magnitude)
            self.diagnostics[-1].update(planned_model_actions=selected.cpu().tolist(),
                actuator_limited_model_actions=limited.cpu().tolist(),
                planned_outside_box_commands=int((excess>1e-6).any(-1).sum()),
                maximum_normalized_box_excess=float(excess.max()),
                actuator_limited_objective=float(limited_cost[0])*factor)
        return dict(actions=controls[best].reshape(1,self.horizon,self.action_dim).detach().cpu(),costs=[float(costs[best])*factor])
