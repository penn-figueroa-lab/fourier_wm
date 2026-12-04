"""Explicit objective and step conventions for versioned GN comparisons.

Controls are in checkpoint-normalized command coordinates. ``legacy_sum``
matches the former JAX solver after dividing its normal equations by 2*d.
The ``box_qp`` mode solves the constrained quadratic subproblem. Projection
and scalar feasibility search are separate diagnostic alternatives.
"""
import math
import torch


def objective(prediction, target, controls, smoothness=0.0, magnitude=0.0):
    terminal = (prediction - target).square().mean(-1)
    if magnitude:
        terminal = terminal + magnitude * controls.square().mean(dim=(-2, -1))
    if controls.shape[-2] < 2 or smoothness == 0:
        return terminal
    return terminal + smoothness * controls.diff(dim=-2).square().mean(dim=(-2, -1))


class SlewGoalObjective(torch.nn.Module):
    """Give a flat-latent CEM baseline the same normalized slew objective.

    The candidate actions must already have been projected for native execution.
    Multi-source DINO objectives require an explicitly specified source weighting.
    """
    def __init__(self, base, action_dim, smoothness=.1, magnitude=0.):
        super().__init__()
        if action_dim < 1 or not all(math.isfinite(v) and v>=0 for v in (smoothness,magnitude)):
            raise ValueError('Positive action dimension and finite nonnegative smoothness required')
        if not all(hasattr(base, key) for key in ('goal_key', 'pred_key', 'reduction')):
            raise ValueError('An explicit flat GoalMSE objective is required')
        self.base, self.action_dim, self.smoothness = base, action_dim, smoothness
        self.magnitude=magnitude
        self.reduction = base.reduction

    def forward(self, info):
        terminal = self.base(info)
        actions = info['action_candidates']
        controls = actions.reshape(*actions.shape[:-2], -1, self.action_dim)
        width = info[self.base.goal_key][:, -1].flatten(1).shape[-1]
        factor = width if self.reduction == 'sum' else 1
        if self.magnitude:
            terminal=terminal+factor*self.magnitude*controls.square().mean(dim=(-2,-1))
        if controls.shape[-2]>=2 and self.smoothness:
            terminal=terminal+factor*self.smoothness*controls.diff(dim=-2).square().mean(dim=(-2,-1))
        return terminal


def projected_step(terminal, linearize, initial, target, lower, upper,
                   iterations=30, damping=.01, max_step=1., *,
                   smoothness=.1, damping_convention='legacy_sum', step_norm='linf',
                   input_mode='projected', qp_diagnostics=None, magnitude=0.):
    """Damped shooting step with an explicit input-feasibility convention.

    The historical function name remains for compatibility. ``unconstrained``
    never clips trial commands; ``feasible_line_search`` limits only the scalar
    step length; ``projected`` retains the original projected candidates.
    ``box_qp`` solves a box-constrained QP before feasible line search.
    All modes use the same feasible initial population.
    """
    if iterations < 0 or not all(math.isfinite(x) for x in (damping, max_step, smoothness,magnitude)):
        raise ValueError('Finite parameters and nonnegative iterations required')
    if damping <= 0 or max_step <= 0 or min(smoothness,magnitude) < 0:
        raise ValueError('Positive damping/step and nonnegative smoothness required')
    if damping_convention not in {'mean', 'legacy_sum'} or step_norm not in {'l2', 'linf', 'none'}:
        raise ValueError('Unknown damping or step convention')
    if input_mode not in {'projected', 'unconstrained', 'feasible_line_search', 'box_qp'}:
        raise ValueError('Unknown input feasibility mode')
    # Start from the same feasible multistart population in all comparisons.
    # Unconstrained updates below contain no action clipping or projection.
    controls = initial.clamp(lower, upper)
    batch, horizon, action_dim = controls.shape
    n = horizon * action_dim
    eye = torch.eye(n, device=controls.device, dtype=torch.float64)
    # D*u is the adjacent command difference, with no penalty across replans.
    difference = eye[action_dim:] - eye[:-action_dim]
    regularizer = smoothness / max((horizon-1)*action_dim, 1) * (difference.T @ difference)
    if magnitude:regularizer=regularizer+magnitude/n*eye
    alphas = controls.new_tensor([1., .5, .25, .125, 0.])
    with torch.no_grad():
        for _ in range(iterations):
            predicted, jacobian = linearize(controls)
            width = predicted.shape[-1]
            j = jacobian.double()
            residual = (predicted-target).double()
            flat = controls.flatten(-2).double()
            effective_damping = damping if damping_convention == 'mean' else damping/(2*width)
            normal = j.transpose(-1, -2) @ j / width + regularizer + effective_damping*eye
            rhs = (j.transpose(-1, -2) @ residual[..., None]).squeeze(-1)/width + flat @ regularizer
            if input_mode == 'box_qp':
                from .box_qp import solve_box_qp
                lo = torch.as_tensor(lower, device=controls.device, dtype=controls.dtype)
                hi = torch.as_tensor(upper, device=controls.device, dtype=controls.dtype)
                step, proof = solve_box_qp(normal, rhs, (lo-controls).flatten(-2).double(),
                                           (hi-controls).flatten(-2).double())
                delta = -step
                if qp_diagnostics is not None:qp_diagnostics.append(proof)
            else:
                factor = torch.linalg.cholesky(normal)
                delta = torch.cholesky_solve(rhs[..., None], factor).squeeze(-1)
            if step_norm != 'none':
                size = delta.norm(dim=-1, keepdim=True) if step_norm == 'l2' else delta.abs().amax(-1, keepdim=True)
                delta *= max_step / size.clamp_min(max_step)
            if input_mode != 'box_qp':delta = delta.to(controls.dtype)
            delta = delta.reshape(batch, horizon, action_dim)
            trial_alphas = alphas.expand(batch, -1)
            if input_mode == 'feasible_line_search':
                lo = torch.as_tensor(lower, device=controls.device, dtype=controls.dtype)
                hi = torch.as_tensor(upper, device=controls.device, dtype=controls.dtype)
                direction = -delta
                distance = torch.where(direction > 0, hi-controls, controls-lo)
                ratio = torch.where(direction != 0, distance/direction.abs().clamp_min(1e-30),
                                    torch.full_like(direction, float('inf')))
                largest = ratio.flatten(1).amin(-1).clamp(0, 1)
                # Back off a box intersection slightly to avoid a float32
                # roundoff overshoot. This scales gamma; it never projects U.
                largest = torch.where(largest < 1, largest*(1-1e-6), largest)
                trial_alphas = trial_alphas*largest[:, None]
            candidates = (controls[:, None] - trial_alphas[:, :, None, None]*delta[:, None]).to(controls.dtype)
            if input_mode == 'projected':
                candidates = candidates.clamp(lower, upper)
            elif input_mode == 'box_qp':
                # The QP step is feasible in float64. Conversion to rollout
                # precision can cross a face by one ULP. Repair only rounding;
                # a materially infeasible QP must still fail, never be hidden
                # by a projected unconstrained update.
                lo=torch.as_tensor(lower,device=controls.device,dtype=controls.dtype)
                hi=torch.as_tensor(upper,device=controls.device,dtype=controls.dtype)
                allowance=8*torch.finfo(controls.dtype).eps*torch.maximum(lo.abs(),hi.abs()).clamp_min(1)
                if ((candidates<lo-allowance)|(candidates>hi+allowance)).any():
                    raise RuntimeError('Box-QP trial is infeasible beyond rollout rounding tolerance')
                candidates=candidates.clamp(lo,hi)
            population = candidates.flatten(0, 1)
            predictions = terminal(population)
            targets = target[:, None].expand(-1, len(alphas), -1).flatten(0, 1)
            losses = objective(predictions, targets, population, smoothness,magnitude).reshape(batch, -1)
            # A zero step preserves a finite incumbent; overflowing trials
            # must never be selected as a spurious improvement.
            losses = torch.where(torch.isfinite(losses), losses, torch.full_like(losses, float('inf')))
            controls = candidates[torch.arange(batch, device=controls.device), losses.argmin(-1)]
        costs = objective(terminal(controls), target, controls, smoothness,magnitude)
    return controls, costs
