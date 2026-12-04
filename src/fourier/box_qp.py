"""Batched primal active-set solve for small strictly convex box QPs.

Solve .5*x.T@H@x + g.T@x with lower <= x <= upper. The zero initial
step must be feasible. A blocking bound enters the working set; a bound
with a wrong-sign multiplier leaves it. No clipped Newton step is used.
"""
from functools import lru_cache
from itertools import product

import torch


@lru_cache(maxsize=16)
def _faces(width, device):
    return torch.tensor(list(product((-1, 0, 1), repeat=width)),
                        device=device, dtype=torch.int8)


@torch.no_grad()
def solve_box_qp_enumerated(hessian, gradient, lower, upper):
    """Exact face enumeration for 1--5 controls, with no host synchronization.

    All free faces are solved together on the input device. Return the best
    feasible minimizer and a *device tensor* KKT certificate. The caller must
    check that certificate before executing the resulting trajectory. This
    permits one certificate check per plan instead of per backward stage.
    """
    batch, width = gradient.shape
    if not 1 <= width <= 5 or hessian.shape != (batch, width, width):
        raise ValueError('Face enumeration requires H[B,m,m], g[B,m], 1<=m<=5')
    if gradient.dtype != torch.float64 or hessian.dtype != torch.float64:
        raise ValueError('Use float64 for the small QP solve')
    lower, upper = torch.broadcast_tensors(lower.to(gradient), upper.to(gradient))
    lower, upper = lower.expand_as(gradient), upper.expand_as(gradient)
    faces = _faces(width, str(gradient.device))
    free = (faces == 0).to(gradient.dtype)
    fixed = torch.where(faces[None] < 0, lower[:, None],
                        torch.where(faces[None] > 0, upper[:, None], 0.))
    matrix = hessian[:, None]*free[None, :, :, None]*free[None, :, None, :]
    matrix = matrix+torch.diag_embed(1-free)[None]
    rhs = -(gradient[:, None]+(hessian[:, None]@fixed[..., None]).squeeze(-1))
    factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
    intermediate = torch.linalg.solve_triangular(factor, (rhs*free)[..., None], upper=False)
    delta = torch.linalg.solve_triangular(factor.transpose(-1,-2), intermediate, upper=True).squeeze(-1)
    candidates = fixed+delta*free
    feasible = ((candidates >= lower[:, None]) & (candidates <= upper[:, None])).all(-1)
    feasible &= (info == 0) & torch.isfinite(candidates).all(-1)
    values = (.5*(candidates[..., None, :]@hessian[:, None]@candidates[..., None]).squeeze(-1).squeeze(-1)
              +(gradient[:, None]*candidates).sum(-1))
    values = torch.where(feasible, values, torch.full_like(values, float('inf')))
    choice = values.argmin(-1)
    x = candidates[torch.arange(batch, device=gradient.device), choice]
    derivative = (hessian@x[..., None]).squeeze(-1)+gradient
    selected = faces[choice]
    residual = torch.where(selected == -1, derivative.clamp_max(0), derivative)
    residual = torch.where(selected == 1, derivative.clamp_min(0), residual)
    residual = torch.where(lower == upper, torch.zeros_like(residual), residual)
    certificate = residual.abs().amax(-1)/(1+gradient.abs().amax(-1))
    valid = (lower <= upper).all(-1) & (lower <= 0).all(-1) & (upper >= 0).all(-1)
    valid &= torch.isfinite(values.gather(1, choice[:, None]).squeeze(-1))
    valid &= torch.isfinite(hessian).all(dim=(-2, -1)) & torch.isfinite(gradient).all(-1)
    valid &= torch.isfinite(lower).all(-1) & torch.isfinite(upper).all(-1)
    valid &= (info == 0).all(-1)
    certificate = torch.where(valid, certificate, torch.full_like(certificate, float('inf')))
    return x, certificate.amax()


def solve_box_qp(hessian, gradient, lower, upper, *, tolerance=1e-9, max_iterations=None):
    if hessian.dtype != torch.float64 or gradient.dtype != torch.float64:
        raise ValueError('Use float64 for the small QP solve')
    batch, n = gradient.shape
    if hessian.shape != (batch, n, n):
        raise ValueError('Expected H[B,n,n], g[B,n]')
    lower, upper = torch.broadcast_tensors(lower.to(gradient), upper.to(gradient))
    lower, upper = lower.expand_as(gradient), upper.expand_as(gradient)
    if tolerance <= 0 or (lower > 0).any() or (upper < 0).any() or (lower > upper).any():
        raise ValueError('Positive tolerance and a feasible zero step required')
    if not all(torch.isfinite(v).all() for v in (hessian, gradient, lower, upper)):
        raise ValueError('Finite QP data required')
    limit = max_iterations if max_iterations is not None else 8*n+50
    x = torch.zeros_like(gradient)
    # -1: lower active; +1: upper active; 2: fixed interval; 0: free.
    working = torch.zeros_like(gradient, dtype=torch.int8)
    working = torch.where(lower == 0, -torch.ones_like(working), working)
    working = torch.where(upper == 0, torch.ones_like(working), working)
    working = torch.where(lower == upper, torch.full_like(working, 2), working)
    eye = torch.eye(n, device=gradient.device, dtype=gradient.dtype)
    rows = torch.arange(batch, device=gradient.device)
    done = torch.zeros(batch, device=gradient.device, dtype=torch.bool)
    scale = 1+gradient.abs().amax(-1)
    with torch.no_grad():
        for iteration in range(limit):
            derivative = (hessian@x[..., None]).squeeze(-1)+gradient
            residual = torch.where(working == -1, derivative.clamp_max(0), derivative)
            residual = torch.where(working == 1, derivative.clamp_min(0), residual)
            residual = torch.where(working == 2, torch.zeros_like(residual), residual)
            done |= residual.abs().amax(-1) <= tolerance*scale
            if bool(done.all()):
                return x, dict(iterations=iteration, maximum_scaled_kkt_residual=float(
                    (residual.abs().amax(-1)/scale).max()))
            free = (working == 0) & ~done[:, None]
            mask = free.to(gradient.dtype)
            reduced = hessian*mask[:, :, None]*mask[:, None, :]+eye*(1-mask)[:, None, :]
            factor = torch.linalg.cholesky(reduced)
            direction = torch.cholesky_solve((-derivative*mask)[..., None], factor).squeeze(-1)
            stationary = (derivative*mask).abs().amax(-1) <= tolerance*scale
            # At an equality-constrained stationary point, release the active
            # bound whose multiplier most violates the box KKT sign rule.
            violation = torch.where(working == -1, -derivative,
                        torch.where(working == 1, derivative, torch.zeros_like(derivative)))
            value, index = violation.max(-1)
            release = stationary & ~done & (value > tolerance*scale)
            working[rows[release], index[release]] = 0
            moving = ~stationary & ~done
            distance = torch.where(direction > 0, upper-x, lower-x)
            ratio = torch.where(direction != 0, distance/direction,
                                torch.full_like(direction, float('inf')))
            ratio = torch.where(free, ratio, torch.full_like(ratio, float('inf')))
            blocking, blocker = ratio.min(-1)
            alpha = blocking.clamp(0, 1)
            alpha = torch.where(moving, alpha, torch.zeros_like(alpha))
            x = x+alpha[:, None]*direction
            hit = moving & (blocking <= 1)
            hit_rows, hit_index = rows[hit], blocker[hit]
            at_upper = direction[hit_rows, hit_index] > 0
            x[hit_rows, hit_index] = torch.where(at_upper,
                upper[hit_rows, hit_index], lower[hit_rows, hit_index])
            working[hit_rows, hit_index] = torch.where(at_upper,
                torch.ones_like(hit_index, dtype=working.dtype),
                -torch.ones_like(hit_index, dtype=working.dtype))
        raise RuntimeError('Box QP did not meet its KKT tolerance; no approximate result accepted')
