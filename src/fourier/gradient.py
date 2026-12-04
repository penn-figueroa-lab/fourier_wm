"""Box-projected multistart Adam through the unchanged SWM rollout/objective."""

import numpy as np
import torch
from stable_worldmodel.planning import CEMSolver


class BoundedCost(torch.nn.Module):
    """Score the command that native execution will actually receive."""

    def __init__(self, base, lower, upper, block, *, adapter=None, mean=None, scale=None, signed_channels=()):
        super().__init__()
        self.base = base
        self.register_buffer("lo", torch.as_tensor(lower, dtype=torch.float32).repeat(block))
        self.register_buffer("hi", torch.as_tensor(upper, dtype=torch.float32).repeat(block))
        self.adapter, self.block = adapter, block
        self.project_population = False
        self.signed_channels = tuple(signed_channels)
        if self.signed_channels and adapter is not None:
            raise ValueError("Choose one physical command projection")
        if adapter is not None or self.signed_channels:
            self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
            self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    @property
    def model(self):
        return self.base.model

    def encode_goal(self, *args):
        return self.base.encode_goal(*args)

    def project(self, actions):
        value = actions.clamp(self.lo.to(actions), self.hi.to(actions))
        if self.adapter is not None:
            value = value.unflatten(-1, (self.block, len(self.adapter.spec.kinds)))
            mean, scale = self.mean.to(value), self.scale.to(value)
            physical = value * scale + mean
            physical = self.adapter.to_model(self.adapter.to_native(physical))
            value = ((physical - mean) / scale).flatten(-2)
        elif self.signed_channels:
            # Native OSC grippers execute sign(command), not its magnitude.
            # Baseline models must score exactly that same physical command.
            value = value.unflatten(-1, (self.block, self.mean.numel()))
            mean, scale = self.mean.to(value), self.scale.to(value)
            native = value * scale + mean
            mask = torch.zeros(self.mean.numel(), device=value.device, dtype=torch.bool)
            mask[list(self.signed_channels)] = True
            native = torch.where(mask, native.sign(), native)
            value = ((native - mean) / scale).flatten(-2)
        return value

    def get_cost(self, info, actions):
        feasible = self.project(actions)
        if self.project_population:
            # CEM owns these inference-only samples. Fit its next distribution
            # to the feasible elites that were scored, including boundary hits.
            actions.copy_(feasible)
        return self.base.get_cost(info, feasible)


class BoundedCEMSolver(CEMSolver):
    """Project candidates for scoring and return the same feasible commands.

    This is explicitly a project variant; the upstream CEM remains unchanged.
    Gaussian samples may project to the boundary, rather than becoming a
    truncated Gaussian distribution.
    """

    def solve(self, info_dict, init_action=None):
        previous = self.cost.project_population
        self.cost.project_population = True
        try:
            result = super().solve(info_dict, init_action=init_action)
        finally:
            self.cost.project_population = previous
        result["actions"] = self.cost.project(result["actions"])
        return result


class BoundedGradientSolver:
    """Same future action variables as CEM; autograd through all predicted blocks.

    Bounds are expressed in the policy's normalized action coordinates. This
    adapter supports state-independent native inputs only; absolute targets
    need state-dependent conversion, not a guessed global velocity bound.
    """

    def __init__(
        self, cost, lower, upper, n_steps=30, num_samples=8, lr=0.1, device="cpu", seed=42
    ):
        if min(n_steps, num_samples) < 1 or not np.isfinite(lr) or lr <= 0:
            raise ValueError("Positive iterations, starts, and learning rate required")
        self.cost, self.device = cost, torch.device(device)
        self.lower = torch.as_tensor(lower, device=device, dtype=torch.float32)
        self.upper = torch.as_tensor(upper, device=device, dtype=torch.float32)
        if (
            not torch.isfinite(self.lower).all()
            or not torch.isfinite(self.upper).all()
            or (self.lower >= self.upper).any()
        ):
            raise ValueError("Finite, ordered per-channel bounds required")
        self.n_steps, self.num_samples, self.lr = n_steps, num_samples, lr
        self.torch_gen = torch.Generator(device=device).manual_seed(seed)

    def configure(self, *, action_space, n_envs, config):
        self._config, self.n_envs = config, n_envs
        self.horizon = config.horizon
        self.action_dim = int(np.prod(action_space.shape[1:])) * config.action_block
        self.lo = self.lower.repeat(config.action_block)
        self.hi = self.upper.repeat(config.action_block)
        if self.lo.numel() != self.action_dim:
            raise ValueError("Bounds must describe primitive action channels")

    def __call__(self, info_dict, init_action=None):
        model = self.cost.model
        device = next(model.parameters()).device
        batch = len(next(iter(info_dict.values())))
        starts = self.num_samples
        shape = (batch, starts, self.horizon, self.action_dim)
        controls = torch.randn(shape, generator=self.torch_gen, device=device)
        controls[:, 0] = 0
        if init_action is not None and init_action.shape[1]:
            count = min(init_action.shape[1], self.horizon)
            controls[:, 0, :count] = init_action[:, :count].to(device)
        controls = controls.clamp(self.lo, self.hi).detach().requires_grad_()
        expanded = {
            k: v.to(device).unsqueeze(1).expand(batch, starts, *v.shape[1:])
            for k, v in info_dict.items()
            if torch.is_tensor(v)
        }
        # Encode once outside the differentiable action optimization.
        with torch.no_grad():
            self.cost.get_cost(expanded, controls.detach())
        optimizer = torch.optim.Adam([controls], lr=self.lr)
        best_cost = torch.full((batch, starts), float("inf"), device=device)
        best_controls = controls.detach().clone()
        with torch.enable_grad():
            for iteration in range(self.n_steps + 1):
                values = self.cost.get_cost(dict(expanded), controls)
                if not torch.isfinite(values).all():
                    raise ValueError("Nonfinite differentiable rollout cost")
                with torch.no_grad():
                    improved = values < best_cost
                    best_controls = torch.where(
                        improved[..., None, None], controls.detach(), best_controls
                    )
                    best_cost = torch.minimum(best_cost, values.detach())
                if iteration == self.n_steps:
                    break
                (gradient,) = torch.autograd.grad(values.sum(), controls)
                if not torch.isfinite(gradient).all():
                    raise ValueError("Nonfinite action gradient")
                optimizer.zero_grad(set_to_none=True)
                controls.grad = gradient
                optimizer.step()
                with torch.no_grad():
                    controls.clamp_(self.lo, self.hi)
        selected = best_cost.argmin(1)
        index = torch.arange(batch, device=device)
        return {
            "actions": best_controls[index, selected].cpu(),
            "costs": best_cost[index, selected].cpu().tolist(),
        }
