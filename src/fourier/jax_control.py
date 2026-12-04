"""Optional compiled GPU controllers; explicit acceptance precedes deployment.

Eight starts are parallel candidates for one task, not eight evaluation tasks.
The model encoder stays in Torch. DLPack exchanges device arrays without a
host round trip. Full solves and TV-LQR recursions are separately JIT compiled.
"""
import time
import torch
from .gauss_newton import TorchGaussNewtonSolver


class JaxGaussNewtonSolver(TorchGaussNewtonSolver):
    algorithm='gauss_newton_box_qp'

    def __init__(self,*args,require_cuda=True,sensitivity_backend='contracted',**kwargs):
        if sensitivity_backend not in {'contracted','dense'}:raise ValueError('Unknown sensitivity backend')
        self.sensitivity_backend=sensitivity_backend
        self.jax_step_norm=kwargs.get('step_norm','none')
        if self.jax_step_norm=='none':kwargs['step_norm']='linf'
        if kwargs.get('compile_mode'):
            raise ValueError('JAX compiles the complete solver; do not request a Torch compile mode')
        if not require_cuda or torch.device(kwargs.get('device','cpu')).type!='cuda':
            raise ValueError('Compiled JAX controller requires an allocated GPU')
        kwargs.setdefault('input_mode','box_qp')
        super().__init__(*args,**kwargs)
        if self.step_norm!='linf' or self.damping_convention!='legacy_sum':
            raise ValueError('This version requires declared globalization and legacy_sum damping')
        if self.algorithm=='gauss_newton_box_qp' and self.input_mode!='box_qp':
            raise ValueError('Formal bounded GN requires its quadratic subproblem, not clipping an unconstrained step')
        import jax
        if not jax.devices() or any(d.platform!='gpu' for d in jax.devices()):
            raise ValueError('GPU JAX plugin unavailable; CPU fallback is not an accepted execution backend')
        self._jax_cache={}
        self._jax_parameters={}

    def _array(self,value):
        import jax.dlpack
        return jax.dlpack.from_dlpack(value.detach().contiguous())

    def _params(self,dynamics):
        if id(dynamics) not in self._jax_parameters:
            values={k:self._array(v) for k,v in dynamics.state_dict().items()}
            values['B']=values.pop('control_raw')
            self._jax_parameters[id(dynamics)]=values
        return self._jax_parameters[id(dynamics)]

    def _trajectory_optimizer(self,dynamics,state,initial,target):
        import jax
        from .jax_control_kernels import make_solver,make_gn
        state=state.expand(len(initial),-1)
        args=(self._params(dynamics),self._array(state),self._array(initial),self._array(target),self._array(self.lower),self._array(self.upper))
        key=(id(dynamics),self.algorithm,tuple(initial.shape),target.shape[-1])
        if key not in self._jax_cache:
            kwargs=dict(iterations=self.iterations,smoothness=self.objective_smoothness,
                        magnitude=self.objective_magnitude,
                        damping=self.damping/(2*target.shape[-1]),max_step=self.max_step)
            if self.algorithm=='control_limited_ilqr':fn=make_solver(**kwargs,step_norm=self.jax_step_norm)
            else:
                if self.jax_step_norm=='none':kwargs['max_step']=None
                fn=make_gn(**kwargs,input_mode='box_qp',sensitivity_backend=self.sensitivity_backend)
            before=time.perf_counter();self._jax_cache[key]=fn.lower(*args).compile()
            self.compilation_seconds+=time.perf_counter()-before
        out=jax.block_until_ready(self._jax_cache[key](*args))
        controls,costs=map(torch.utils.dlpack.from_dlpack,out[:2])
        certificate=float(out[2])
        if not certificate<=1e-9:raise RuntimeError('Compiled controller QP KKT gate failed; no action accepted')
        if self.algorithm=='control_limited_ilqr' and not bool(out[3]):
            raise RuntimeError('Compiled iLQR factorization/monotonicity gate failed')
        if not ((controls>=self.lower-1e-6)&(controls<=self.upper+1e-6)).all():
            raise RuntimeError('Compiled controller returned infeasible commands')
        return controls,costs,dict(algorithm=self.algorithm,compute_device=str(controls.device),
            derivatives='analytic',backend='jax_jit',compiled=True,starts=self.starts,iterations=self.iterations,
            maximum_scaled_qp_kkt_residual=certificate,rollout_dtype='float32',linear_solve_dtype='float64',
            native_boxes_only=True,step_norm=self.jax_step_norm,
            sensitivity_backend=self.sensitivity_backend if self.algorithm=='gauss_newton_box_qp' else 'analytic_local_dynamics',
            damping_policy='adaptive' if self.algorithm=='control_limited_ilqr' else 'fixed',
            initial_normal_damping=self.damping/(2*target.shape[-1]),
            line_search='parallel_cost_minimum',line_search_alphas=[1.,.5,.25,.125,0.],
            _initial_costs=torch.utils.dlpack.from_dlpack(out[5] if self.algorithm=='control_limited_ilqr' else out[3]))

    def feedback_plan(self,dynamics,initial,actions,q=1.,r=1.,terminal=1.,*,free_inputs=None):
        import jax
        from .jax_control_kernels import make_feedback
        args=(self._params(dynamics),self._array(initial),self._array(actions))
        mask = None if free_inputs is None else tuple(bool(v) for v in free_inputs.detach().cpu().tolist())
        key=(id(dynamics),'feedback',tuple(actions.shape),q,r,terminal,mask)
        if key not in self._jax_cache:
            start=time.perf_counter();self._jax_cache[key]=make_feedback(q,r,terminal,free_inputs=mask).lower(*args).compile()
            self.compilation_seconds+=time.perf_counter()-start
        result=jax.block_until_ready(self._jax_cache[key](*args))
        values=tuple(torch.utils.dlpack.from_dlpack(v) for v in result)
        if not all(torch.isfinite(v).all() for v in values):raise RuntimeError('Nonfinite compiled TV-LQR plan')
        return values


class JaxILQRSolver(JaxGaussNewtonSolver):
    algorithm='control_limited_ilqr'
