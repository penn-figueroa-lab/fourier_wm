"""Explicit Fourier + bilinear term: equations, derivatives and causal history."""
import torch
from fourier.predictor import FourierBilinearDynamics, AdjacentHistoryDynamics


def test_nonzero_bilinear_formula_and_recursive_jacobian():
    torch.manual_seed(12)
    model = FourierBilinearDynamics(6, 2, num_frequencies=7, init_scale=.08).double()
    with torch.no_grad():
        model.bilinear_control.normal_(std=.07)
    z = torch.randn(2, 3, 6, dtype=torch.double)
    actions = torch.randn(2, 3, 5, 2, dtype=torch.double, requires_grad=True)
    u = actions[..., 0, :]
    features = model.features(z, model.omega_g)
    control = model.control_raw + (features @ model.fourier_g.T).unflatten(-1, (6, 2))
    control = control + torch.einsum('dmj,...j->...dm', model.bilinear_control, z)
    expected = z + z @ model.autonomous_matrix.T + model.features(z, model.omega_f) @ model.fourier_f.T
    expected = expected + (control @ u.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(model(z, u), expected, rtol=1e-12, atol=1e-12)
    terminal, jacobian = model.terminal_with_action_jacobian(z, actions)
    torch.testing.assert_close(terminal, model.rollout(z, actions)[..., -1, :])
    v = torch.randn_like(terminal)
    gradient = torch.autograd.grad((terminal * v).sum(), actions, retain_graph=True)[0]
    torch.testing.assert_close((v.unsqueeze(-2) @ jacobian).squeeze(-2).reshape_as(actions), gradient, rtol=1e-10, atol=1e-10)
    ref = torch.autograd.functional.jacobian(lambda a: model.rollout(z[0, 0], a)[-1], actions[0, 0]).flatten(1)
    torch.testing.assert_close(jacobian[0, 0], ref, rtol=1e-10, atol=1e-10)
    jacobian.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_adjacent_history_keeps_both_terms_and_exact_shift():
    torch.manual_seed(13)
    full = FourierBilinearDynamics(6, 2, num_frequencies=7, init_scale=.08).double()
    with torch.no_grad():
        full.bilinear_control.normal_(std=.07)
    history = AdjacentHistoryDynamics(full, 2, 'fourier_bilinear')
    z = torch.randn(3, 6, dtype=torch.double)
    u = torch.randn(3, 2, dtype=torch.double)
    result = history(z, u)
    torch.testing.assert_close(result[:, :2], full(z, u)[:, :2])
    torch.testing.assert_close(result[:, 2:], z[:, :-2], rtol=0, atol=0)
