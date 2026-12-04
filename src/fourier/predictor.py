"""Residual control-affine Fourier dynamics, with exact action Jacobians."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class FourierDynamics(nn.Module):
    """z+ = z + Az + Wf phi_f(z) + [B + reshape(Wg phi_g(z))] u.

    One forward call is one primitive transition. ``rollout`` recursively
    applies any number of controls; no macro-step flattening is implicit.
    All six parameter names match the former single-head implementation.
    """

    def __init__(
        self,
        latent_dim=192,
        action_dim=2,
        num_frequencies=768,
        frequency_scales=(0.25, 0.5, 1.0, 2.0),
        init_scale=1e-3,
        learnable_frequencies=True,
    ):
        super().__init__()
        if min(latent_dim, action_dim, num_frequencies) < 1:
            raise ValueError("Dimensions must be positive")
        if not math.isfinite(init_scale) or init_scale <= 0:
            raise ValueError("init_scale must be finite and positive")
        if not frequency_scales or any(not math.isfinite(s) or s <= 0 for s in frequency_scales):
            raise ValueError("frequency_scales must be finite and positive")
        self.latent_dim, self.action_dim = latent_dim, action_dim
        self.num_frequencies = num_frequencies
        self.frequency_scales = tuple(frequency_scales)
        self.init_scale = init_scale
        self.autonomous_matrix = nn.Parameter(torch.empty(latent_dim, latent_dim))
        self.control_raw = nn.Parameter(torch.empty(latent_dim, action_dim))
        self.omega_f = nn.Parameter(
            torch.empty(num_frequencies, latent_dim), requires_grad=learnable_frequencies
        )
        self.omega_g = nn.Parameter(
            torch.empty(num_frequencies, latent_dim), requires_grad=learnable_frequencies
        )
        self.fourier_f = nn.Parameter(torch.empty(latent_dim, 2 * num_frequencies))
        self.fourier_g = nn.Parameter(torch.empty(latent_dim * action_dim, 2 * num_frequencies))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        # Same Gaussian distributions/fan-in scaling as the near-zero runs.
        # Removing obsolete initialization draws changes seeded RNG ordering.
        row_scales = self.omega_f.new_tensor(self.frequency_scales)[
            torch.arange(self.num_frequencies, device=self.omega_f.device)
            % len(self.frequency_scales)
        ]
        for omega in (self.omega_f, self.omega_g):
            nn.init.normal_(omega, std=1 / math.sqrt(self.latent_dim))
            omega.mul_(row_scales[:, None])
        nn.init.normal_(self.autonomous_matrix, std=self.init_scale / math.sqrt(self.latent_dim))
        nn.init.normal_(self.control_raw, std=self.init_scale / math.sqrt(self.latent_dim))
        for weight in (self.fourier_f, self.fourier_g):
            nn.init.normal_(weight, std=self.init_scale / math.sqrt(2 * self.num_frequencies))

    @staticmethod
    def features(z, omega):
        phase = F.linear(z, omega)
        return torch.cat((phase.sin(), phase.cos()), -1)

    def _control(self, z, features=None):
        features = self.features(z, self.omega_g) if features is None else features
        control = self.control_raw + F.linear(features, self.fourier_g).unflatten(
            -1, (self.latent_dim, self.action_dim)
        )
        if hasattr(self, "bilinear_control"):
            control = control + torch.einsum("dmj,...j->...dm", self.bilinear_control, z)
        return control

    def forward(self, z, u):
        if z.shape[-1] != self.latent_dim or u.shape[-1] != self.action_dim:
            raise ValueError("Wrong state or action width")
        if z.shape[:-1] != u.shape[:-1]:
            raise ValueError("State and action batch dimensions must match")
        control = self._control(z)
        return (
            z
            + F.linear(z, self.autonomous_matrix)
            + F.linear(self.features(z, self.omega_f), self.fourier_f)
            + (control @ u.unsqueeze(-1)).squeeze(-1)
        )

    def rollout(self, z, controls):
        """[..., D], [..., H, m] -> [..., H, D], excluding initial state."""
        self._check_sequence(z, controls)
        states = []
        for u in controls.unbind(-2):
            z = self(z, u)
            states.append(z)
        return torch.stack(states, -2)

    def local_jacobians(self, z, u):
        """Exact dF/dz and dF/du for arbitrary leading batch dimensions.

        Contract the input channels before forming the gain derivative. No
        autodiff graph or [batch, state, input, state] tensor is needed.
        """
        if hasattr(self, "observation_dim"):
            raise ValueError("History-shift dynamics require their own augmented-state linearization")
        if z.shape[-1] != self.latent_dim or u.shape != (*z.shape[:-1], self.action_dim):
            raise ValueError("State and action batch dimensions must match")
        a = self.autonomous_matrix + torch.eye(self.latent_dim, device=z.device, dtype=z.dtype)
        if hasattr(self, "omega_f"):
            for omega, weight in (
                (self.omega_f, self.fourier_f),
                (self.omega_g, torch.einsum(
                    "dmf,...m->...df",
                    self.fourier_g.reshape(self.latent_dim, self.action_dim, -1), u)),
            ):
                phase = F.linear(z, omega)
                slope = torch.cat((phase.cos(), -phase.sin()), -1)
                a = a + (weight * slope[..., None, :]) @ torch.cat((omega, omega), 0)
        if hasattr(self, "bilinear_control"):
            a = a + torch.einsum("dmj,...m->...dj", self.bilinear_control, u)
        batch = z.shape[:-1]
        return (a.expand(*batch, self.latent_dim, self.latent_dim),
                self._control(z).expand(*batch, self.latent_dim, self.action_dim))

    def _check_sequence(self, z, controls):
        if (
            controls.ndim < 2
            or controls.shape[-2] < 1
            or controls.shape[:-2] != z.shape[:-1]
            or controls.shape[-1] != self.action_dim
            or z.shape[-1] != self.latent_dim
        ):
            raise ValueError("Expected matching [..., D] and [..., H>=1, m]")

    def terminal_with_action_jacobian(self, z, controls):
        """Exact terminal state and d z_H/d vec(U), differentiable in weights."""
        self._check_sequence(z, controls)
        # Future input columns are identically zero. Grow the tangent as each
        # command enters instead of multiplying all horizon columns at every step.
        tangent = z.new_zeros(*z.shape[:-1], self.latent_dim, 0)
        for index, u in enumerate(controls.unbind(-2)):
            features, derivatives = [], []
            for omega in (self.omega_f, self.omega_g):
                phase = F.linear(z, omega)
                phase_tangent = torch.einsum("rd,...dk->...rk", omega, tangent)
                sine, cosine = phase.sin(), phase.cos()
                features.append(torch.cat((sine, cosine), -1))
                derivatives.append(
                    torch.cat(
                        (
                            cosine[..., None] * phase_tangent,
                            -sine[..., None] * phase_tangent,
                        ),
                        -2,
                    )
                )
            control = self._control(z, features[1])
            next_z = z + F.linear(z, self.autonomous_matrix) + F.linear(features[0], self.fourier_f)
            next_z = next_z + (control @ u.unsqueeze(-1)).squeeze(-1)
            effective_gain = torch.einsum(
                "dmf,...m->...df", self.fourier_g.reshape(self.latent_dim, self.action_dim, -1), u
            )
            bilinear_tangent = effective_gain @ derivatives[1]
            previous_tangent = tangent
            tangent = tangent + torch.einsum("di,...ik->...dk", self.autonomous_matrix, tangent)
            if hasattr(self, "bilinear_control"):
                tangent = tangent + torch.einsum(
                    "dmj,...m,...jk->...dk", self.bilinear_control, u, previous_tangent
                )
            tangent = (
                tangent
                + torch.einsum("dr,...rk->...dk", self.fourier_f, derivatives[0])
                + bilinear_tangent
            )
            tangent = torch.cat((tangent, control.expand(*z.shape[:-1], self.latent_dim, self.action_dim)), -1)
            z = next_z
        return z, tangent

    def numpy_parameters(self):
        """FP32 CPU arrays for the optional JAX solver; call after training."""
        values = {
            key: value.detach().float().cpu().numpy().copy()
            for key, value in self.state_dict().items()
        }
        values["B"] = values.pop("control_raw")
        return values


class FourierBilinearDynamics(FourierDynamics):
    """Fourier transition plus explicit sum_j u_j N_j z; still control affine."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # A zero residual starts at the identical Fourier transition, and does
        # not perturb the encoder/projector's seeded initialization stream.
        self.bilinear_control = nn.Parameter(
            torch.zeros(self.latent_dim, self.action_dim, self.latent_dim)
        )

    def nested_terminal(self, z, controls):
        """Shared-parameter L, B, F+B rollouts, in that order on axis -2."""
        self._check_sequence(z, controls)
        states = z.unsqueeze(-2).expand(*z.shape[:-1], 3, self.latent_dim)
        for u in controls.unbind(-2):
            base = states + F.linear(states, self.autonomous_matrix)
            base = base + F.linear(u, self.control_raw).unsqueeze(-2)
            bilinear = torch.einsum("dmj,...lj,...m->...ld", self.bilinear_control,
                                    states[..., 1:, :], u)
            full = states[..., 2, :]
            residual = F.linear(self.features(full, self.omega_f), self.fourier_f)
            gain = F.linear(self.features(full, self.omega_g), self.fourier_g)
            residual = residual + (gain.unflatten(-1, (self.latent_dim, self.action_dim))
                                   @ u.unsqueeze(-1)).squeeze(-1)
            states = torch.stack((base[..., 0, :], base[..., 1, :] + bilinear[..., 0, :],
                                  base[..., 2, :] + bilinear[..., 1, :] + residual), -2)
        return states

    def transition_and_jvp(self, z, u, tangent=None):
        """Return F(z,u), G(z), and analytical (dF/dz)@tangent.

        No full state Jacobian or nested autodiff. All expressions retain the
        ordinary first-order training graph, including frequency derivatives.
        """
        if z.shape[-1] != self.latent_dim or u.shape != (*z.shape[:-1], self.action_dim):
            raise ValueError("State and action dimensions must match")
        phases = [F.linear(z, omega) for omega in (self.omega_f, self.omega_g)]
        features = [torch.cat((p.sin(), p.cos()), -1) for p in phases]
        gain = self._control(z, features[1])
        next_z = z + F.linear(z, self.autonomous_matrix) + F.linear(features[0], self.fourier_f)
        next_z = next_z + (gain @ u.unsqueeze(-1)).squeeze(-1)
        if tangent is None:
            return next_z, gain, None
        if tangent.shape[:-2] != z.shape[:-1] or tangent.shape[-2] != self.latent_dim:
            raise ValueError("Tangent must have shape [..., D, K]")
        derivatives = []
        for phase, omega in zip(phases, (self.omega_f, self.omega_g)):
            omega_s = omega @ tangent
            derivatives.append(torch.cat((phase.cos().unsqueeze(-1) * omega_s,
                                          -phase.sin().unsqueeze(-1) * omega_s), -2))
        propagated = tangent + self.autonomous_matrix @ tangent
        propagated = propagated + self.fourier_f @ derivatives[0]
        # Contract the narrow tangent first. Contracting u first would create
        # a batch of D-by-feature matrices (or full D-by-D state Jacobians).
        for weights, derivative in ((self.fourier_g, derivatives[1]),
                                     (self.bilinear_control.flatten(0, 1), tangent)):
            action_tangents = (weights @ derivative).unflatten(-2, (self.latent_dim, self.action_dim))
            propagated = propagated + (action_tangents * u.unsqueeze(-2).unsqueeze(-1)).sum(-2)
        return next_z, gain, propagated


class LinearDynamics(FourierDynamics):
    """Nested ablation: z+ = z + Az + Bu, with no Fourier features or bias."""

    def __init__(self, latent_dim=192, action_dim=2, init_scale=1e-3):
        nn.Module.__init__(self)
        if min(latent_dim, action_dim) < 1 or not math.isfinite(init_scale) or init_scale <= 0:
            raise ValueError("Require positive dimensions and finite positive initialization")
        self.latent_dim, self.action_dim = latent_dim, action_dim
        self.init_scale = init_scale
        self.autonomous_matrix = nn.Parameter(torch.empty(latent_dim, latent_dim))
        self.control_raw = nn.Parameter(torch.empty(latent_dim, action_dim))
        LinearDynamics.reset_parameters(self)

    @torch.no_grad()
    def reset_parameters(self):
        nn.init.normal_(self.autonomous_matrix, std=self.init_scale / math.sqrt(self.latent_dim))
        nn.init.normal_(self.control_raw, std=self.init_scale / math.sqrt(self.latent_dim))

    def _control(self, z):
        return self.control_raw

    def _state_matrix(self, u):
        return self.autonomous_matrix

    def forward(self, z, u):
        if (
            z.shape[-1] != self.latent_dim
            or u.shape[-1] != self.action_dim
            or z.shape[:-1] != u.shape[:-1]
        ):
            raise ValueError("State and action dimensions must match")
        return (
            z
            + F.linear(z, self.autonomous_matrix)
            + (self._control(z) @ u.unsqueeze(-1)).squeeze(-1)
        )

    def terminal_with_action_jacobian(self, z, controls):
        self._check_sequence(z, controls)
        horizon = controls.shape[-2]
        tangent = z.new_zeros(*z.shape[:-1], self.latent_dim, horizon * self.action_dim)
        for index, u in enumerate(controls.unbind(-2)):
            control = self._control(z)
            tangent = tangent + self._state_matrix(u) @ tangent
            tangent = tangent + F.pad(
                control, (index * self.action_dim, (horizon - index - 1) * self.action_dim)
            )
            z = self(z, u)
        return z, tangent


class BilinearDynamics(LinearDynamics):
    """Nested control-affine ablation: z+ = z + Az + Bu + sum_j u_j N_j z."""

    def __init__(self, latent_dim=192, action_dim=2, init_scale=1e-3):
        super().__init__(latent_dim, action_dim, init_scale)
        self.bilinear_control = nn.Parameter(torch.empty(latent_dim, action_dim, latent_dim))
        nn.init.normal_(self.bilinear_control, std=init_scale / math.sqrt(latent_dim * action_dim))

    def _control(self, z):
        return self.control_raw + torch.einsum("dmj,...j->...dm", self.bilinear_control, z)

    def _state_matrix(self, u):
        return self.autonomous_matrix + torch.einsum("dmj,...m->...dj", self.bilinear_control, u)


class AdjacentHistoryDynamics(FourierDynamics):
    """Learn the newest latent; shift older primitive-frame latents exactly.

    The supplied transition initializes the same Fourier/linear/bilinear family.
    Only output rows for the newest frame are retained as trainable parameters.
    """

    def __init__(self, transition, observation_dim, dynamics_type):
        nn.Module.__init__(self)
        self.latent_dim, self.action_dim = transition.latent_dim, transition.action_dim
        self.observation_dim, self.dynamics_type = observation_dim, dynamics_type
        for name, parameter in transition.named_parameters():
            value = parameter
            if name in {"autonomous_matrix", "control_raw", "fourier_f", "bilinear_control"}:
                value = parameter[:observation_dim]
            elif name == "fourier_g":
                value = parameter[: observation_dim * self.action_dim]
            self.register_parameter(
                name, nn.Parameter(value.detach().clone(), requires_grad=parameter.requires_grad)
            )

    def forward(self, z, u):
        if (
            z.shape[-1] != self.latent_dim
            or u.shape[-1] != self.action_dim
            or z.shape[:-1] != u.shape[:-1]
        ):
            raise ValueError("State and action dimensions must match")
        d = self.observation_dim
        newest = z[..., :d] + F.linear(z, self.autonomous_matrix)
        control = self.control_raw
        if self.dynamics_type in {"fourier", "fourier_bilinear"}:
            newest = newest + F.linear(self.features(z, self.omega_f), self.fourier_f)
            control = control + F.linear(self.features(z, self.omega_g), self.fourier_g).unflatten(
                -1, (d, self.action_dim)
            )
        if self.dynamics_type in {"bilinear", "fourier_bilinear"}:
            control = control + torch.einsum("dmj,...j->...dm", self.bilinear_control, z)
        newest = newest + (control @ u.unsqueeze(-1)).squeeze(-1)
        return torch.cat((newest, z[..., :-d]), -1)

    def terminal_with_action_jacobian(self, z, controls):
        """Exact action tangents, including the deterministic history shift."""
        self._check_sequence(z, controls)
        d=self.observation_dim
        tangent=z.new_zeros(*z.shape[:-1],self.latent_dim,0)
        for u in controls.unbind(-2):
            newest=z[...,:d]+F.linear(z,self.autonomous_matrix)
            top=tangent[...,:d,:]+self.autonomous_matrix@tangent
            gain=self.control_raw.expand(*z.shape[:-1],d,self.action_dim)
            if hasattr(self,'omega_f'):
                pf,pg=F.linear(z,self.omega_f),F.linear(z,self.omega_g)
                ff,fg=torch.cat((pf.sin(),pf.cos()),-1),torch.cat((pg.sin(),pg.cos()),-1)
                newest=newest+F.linear(ff,self.fourier_f)
                gain=gain+F.linear(fg,self.fourier_g).unflatten(-1,(d,self.action_dim))
                df=torch.cat((pf.cos(),-pf.sin()),-1)[...,None]*(torch.cat((self.omega_f,self.omega_f),0)@tangent)
                dg=torch.cat((pg.cos(),-pg.sin()),-1)[...,None]*(torch.cat((self.omega_g,self.omega_g),0)@tangent)
                weight=torch.einsum('dmf,...m->...df',self.fourier_g.reshape(d,self.action_dim,-1),u)
                top=top+self.fourier_f@df+weight@dg
            if hasattr(self,'bilinear_control'):
                gain=gain+torch.einsum('dmj,...j->...dm',self.bilinear_control,z)
                top=top+torch.einsum('dmj,...m,...jk->...dk',self.bilinear_control,u,tangent)
            newest=newest+(gain@u[...,None]).squeeze(-1)
            old=tangent[...,:-d,:]
            tangent=torch.cat((torch.cat((top,gain),-1),torch.cat((old,old.new_zeros(*old.shape[:-1],self.action_dim)),-1)),-2)
            z=torch.cat((newest,z[...,:-d]),-1)
        return z,tangent

    def local_jacobians(self,z,u):
        """Exact newest-frame derivative and identity history-shift rows."""
        d,n=self.observation_dim,self.latent_dim
        top=self.autonomous_matrix+torch.eye(n,device=z.device,dtype=z.dtype)[:d]
        gain=self.control_raw.expand(*z.shape[:-1],d,self.action_dim)
        if hasattr(self,'omega_f'):
            for omega,weight in [(self.omega_f,self.fourier_f),
                (self.omega_g,torch.einsum('dmf,...m->...df',self.fourier_g.reshape(d,self.action_dim,-1),u))]:
                phase=F.linear(z,omega)
                top=top+(weight*torch.cat((phase.cos(),-phase.sin()),-1)[...,None,:])@torch.cat((omega,omega),0)
            gain=gain+F.linear(self.features(z,self.omega_g),self.fourier_g).unflatten(-1,(d,self.action_dim))
        if hasattr(self,'bilinear_control'):
            top=top+torch.einsum('dmj,...m->...dj',self.bilinear_control,u)
            gain=gain+torch.einsum('dmj,...j->...dm',self.bilinear_control,z)
        shift=torch.eye(n,device=z.device,dtype=z.dtype)[:-d].expand(*z.shape[:-1],n-d,n)
        return torch.cat((top.expand(*z.shape[:-1],d,n),shift),-2),torch.cat((gain,gain.new_zeros(*z.shape[:-1],n-d,self.action_dim)),-2)

    def numpy_parameters(self):
        raise ValueError(
            "The legacy JAX planner does not support history-state dynamics; use a Torch planner"
        )
