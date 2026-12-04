"""Independent, opt-in objectives for shared Fourier+bilinear dynamics."""
import math
import torch


def matryoshka_loss(dynamics, start, commands, target, weights=(1/3, 1/3, 1/3)):
    if (len(weights) != 3 or any(not math.isfinite(w) or w < 0 for w in weights)
            or not math.isclose(sum(weights), 1., rel_tol=1e-6, abs_tol=1e-6)):
        raise ValueError("Three nonnegative nested weights must sum to one")
    predicted = dynamics.nested_terminal(start, commands)
    error = (predicted - target.unsqueeze(-2)).square().mean(-1)
    return (error * error.new_tensor(weights)).sum(-1).mean(), error.mean(tuple(range(error.ndim-1)))


def masked_input_loss(dynamics, start, commands, target, low, high, mu=1e-3, eps=1e-8):
    """Zero each normalized command separately, take one update, recover it.

    H nominal transitions plus H(H-1)/2 branch transitions. Only previously
    masked branches run at each step; updates are out-of-place. The returned
    nominal terminal is reused by ordinary prediction supervision.
    """
    dynamics._check_sequence(start, commands)
    if not math.isfinite(mu) or mu < 0 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Require finite mu>=0 and eps>0")
    low = torch.as_tensor(low, device=start.device, dtype=start.dtype)
    high = torch.as_tensor(high, device=start.device, dtype=start.dtype)
    if (low.shape != (dynamics.action_dim,) or high.shape != low.shape
            or not torch.isfinite(low).all() or not torch.isfinite(high).all()
            or not (low < high).all() or not ((low <= 0) & (high >= 0)).all()):
        raise ValueError("Finite command box must contain the zero initialization")
    nominal, gains = [], []
    z = start
    for u in commands.unbind(-2):
        z, gain, _ = dynamics.transition_and_jvp(z, u)
        nominal.append(z); gains.append(gain)
    states = torch.stack(nominal, -2)
    sensitivities = torch.stack(gains, -3)
    masked = states - (sensitivities @ commands.unsqueeze(-1)).squeeze(-1)
    horizon = commands.shape[-2]
    for t in range(1, horizon):
        u = commands[..., t, :].unsqueeze(-2).expand(*commands.shape[:-2], t, commands.shape[-1])
        active, _, propagated = dynamics.transition_and_jvp(masked[..., :t, :], u,
                                                            sensitivities[..., :t, :, :])
        masked = torch.cat((active, masked[..., t:, :]), -2)
        sensitivities = torch.cat((propagated, sensitivities[..., t:, :, :]), -3)
    residual = (masked - target.unsqueeze(-2)) / math.sqrt(dynamics.latent_dim)
    jacobian = sensitivities / math.sqrt(dynamics.latent_dim)
    gradient = (jacobian.transpose(-1, -2) @ residual.unsqueeze(-1)).squeeze(-1)
    jg = (jacobian @ gradient.unsqueeze(-1)).squeeze(-1)
    g2 = gradient.square().sum(-1)
    eta = g2 / (jg.square().sum(-1) + mu*g2 + eps)
    recovered = torch.maximum(low, torch.minimum(high, -eta.unsqueeze(-1)*gradient))
    loss = (recovered - commands).square().mean()
    return loss, z, dict(recovered=recovered, terminal=masked, sensitivity=sensitivities)


def swm_auxiliary_forward(module, batch, stage, cfg):
    from .predictor import FourierBilinearDynamics
    predictor = module.model.predictor
    if not isinstance(getattr(predictor, 'dynamics', None), FourierBilinearDynamics):
        raise ValueError("Auxiliary objectives require FourierBilinearDynamics")
    if cfg.wm.num_preds != 1 or predictor.action_block != 5:
        raise ValueError("This registered experiment requires H=5 and one endpoint prediction")
    # Match the existing source protocol's boundary handling and one encoder call.
    batch['action'] = torch.nan_to_num(batch['action'], 0.)
    output = module.model.encode(batch)
    emb = output['emb']; context = cfg.wm.history_size
    commands = output['act_emb'][:, :context].unflatten(-1, (5, predictor.dynamics.action_dim))
    if emb.shape[1] != context+1 or not torch.isfinite(commands).all():
        raise ValueError("Invalid endpoint/action alignment")
    options = cfg.loss.dynamics_objective
    # Encoder keeps the original mixed precision. Small analytical dynamics and
    # recovery arithmetic use FP32 to avoid ill-conditioned BF16 step lengths.
    with torch.autocast(device_type=emb.device.type, enabled=False):
        start, target, controls = emb[:, :context].float(), emb[:, 1:].float(), commands.float()
        if options.kind == 'matryoshka':
            prediction, terms = matryoshka_loss(predictor.dynamics, start, controls, target,
                                               tuple(options.weights))
            output.update({name+'_loss': term for name, term in zip(('linear', 'bilinear', 'full'), terms)})
            output['pred_loss'] = prediction
        elif options.kind == 'masked_input':
            if not math.isfinite(options.weight) or options.weight < 0:
                raise ValueError("Masked recovery weight must be finite and nonnegative")
            mask, terminal, _ = masked_input_loss(predictor.dynamics, start, controls, target,
                options.normalized_low, options.normalized_high, options.mu, options.eps)
            output['pred_loss'] = (terminal-target).square().mean()
            output['mask_loss'] = mask
            prediction = output['pred_loss'] + options.weight*mask
        else:
            raise ValueError("Unknown dynamics objective")
    output['sigreg_loss'] = module.sigreg(emb.transpose(0, 1))
    output['loss'] = prediction + cfg.loss.sigreg.weight*output['sigreg_loss']
    module.log_dict({f'{stage}/{k}':v.detach() for k,v in output.items() if 'loss' in k},
                    on_step=True, sync_dist=True)
    return output
