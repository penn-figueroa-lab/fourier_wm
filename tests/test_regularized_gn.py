import numpy as np
import pytest
import torch

from fourier.gauss_newton import projected_step as current_step
from fourier.regularized_gn import objective, projected_step, SlewGoalObjective


def linear_problem(dtype=torch.float64):
    torch.manual_seed(51)
    matrix = torch.randn(7, 6, dtype=dtype)
    target = torch.randn(3, 7, dtype=dtype)
    initial = torch.randn(3, 3, 2, dtype=dtype)*.3
    def terminal(u):
        return u.flatten(-2) @ matrix.T
    def linearize(u):
        return terminal(u), matrix.expand(len(u), -1, -1)
    return matrix, target, initial, terminal, linearize


def test_restored_step_matches_independent_previous_sum_equations_and_search():
    a, target, initial, terminal, linearize = linear_problem()
    actual, costs = projected_step(terminal, linearize, initial, target, -.7, .7,
                                  iterations=4, smoothness=.1)
    a, target, u = a.numpy(), target.numpy(), initial.numpy().clip(-.7, .7)
    d, n, m = 7, 6, 2
    diff = np.eye(n)[m:] - np.eye(n)[:-m]
    reg = 2*.1*d/4 * diff.T @ diff
    for _ in range(4):
        flat = u.reshape(3, n)
        residual = flat @ a.T - target
        normal = 2*a.T @ a + reg + .01*np.eye(n)
        gradient = 2*residual @ a + flat @ reg
        delta = np.linalg.solve(normal, gradient.T).T
        delta /= np.maximum(1, np.abs(delta).max(-1, keepdims=True))
        candidates = np.clip(flat[:, None] - np.array([1., .5, .25, .125, 0.])[None, :, None]*delta[:, None], -.7, .7).reshape(3, 5, 3, 2)
        loss = ((candidates.reshape(3, 5, n) @ a.T-target[:, None])**2).mean(-1)
        loss += .1*np.diff(candidates, axis=2).__pow__(2).mean(axis=(-2, -1))
        u = candidates[np.arange(3), loss.argmin(-1)]
    np.testing.assert_allclose(actual.numpy(), u, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(costs, objective(terminal(actual), torch.tensor(target), actual, .1))


@pytest.mark.parametrize('horizon', [1, 3])
def test_zero_smoothness_mean_l2_reproduces_current_solver(horizon):
    _, target, initial, terminal, linearize = linear_problem()
    if horizon == 1:
        initial = initial[:, :1]
        terminal = lambda u: u[:, 0]
        linearize = lambda u: (terminal(u), torch.eye(2).double().expand(len(u), -1, -1))
        target = target[:, :2]
    reference, reference_cost = current_step(terminal, linearize, initial, target, torch.tensor(-.7), torch.tensor(.7), 4, .01, 1.)
    actual, actual_cost = projected_step(terminal, linearize, initial, target, -.7, .7,
        iterations=4, smoothness=0, damping_convention='mean', step_norm='l2')
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(actual_cost, reference_cost, rtol=1e-6, atol=1e-7)


def test_full_objective_controls_line_search_and_costs_not_just_terminal_error():
    initial = torch.tensor([[[1.], [-1.], [1.], [-1.]]], dtype=torch.float64)
    terminal = lambda u: u.flatten(-2)
    linearize = lambda u: (terminal(u), torch.eye(4).double().expand(len(u), -1, -1))
    # Initially terminal-perfect but unnecessarily rough: smoothing must be
    # allowed to increase terminal error while reducing the combined objective.
    target = initial.flatten(-2).clone()
    actual, costs = projected_step(terminal, linearize, initial, target, -1., 1., smoothness=.1)
    assert (terminal(actual)-target).square().mean() > 0
    assert costs.item() < objective(terminal(initial), target, initial, .1).item()
    torch.testing.assert_close(costs, objective(terminal(actual), target, actual, .1))
    assert actual.abs().max() <= 1


def test_correlated_float32_tangents_are_finite_with_legacy_damping():
    torch.manual_seed(91)
    a = 1000*(torch.randn(192, 1)@torch.randn(1, 50))
    initial = torch.zeros(2, 25, 2)
    target = (a@torch.full((50,), .001)).expand(2, -1)
    terminal = lambda u: u.flatten(-2)@a.T
    linearize = lambda u: (terminal(u), a.expand(len(u), -1, -1))
    actual, costs = projected_step(terminal, linearize, initial, target, -1., 1., iterations=3)
    assert actual.dtype == torch.float32 and torch.isfinite(actual).all()
    assert torch.isfinite(costs).all()
    assert (costs < objective(terminal(initial), target, initial, .1)).all()


@pytest.mark.parametrize('reduction', ['mean', 'sum'])
def test_cem_primitive_slew_cost_matches_gn_including_block_boundaries(reduction):
    from stable_worldmodel.planning import GoalMSE
    torch.manual_seed(3)
    controls = torch.randn(2, 3, 10, 2)
    prediction = torch.randn(2, 3, 7)
    target = torch.randn(2, 7)
    info = dict(predicted_emb=prediction[:, :, None], goal_emb=target[:, None],
                action_candidates=controls.reshape(2, 3, 2, 10))
    actual = SlewGoalObjective(GoalMSE(reduction=reduction), 2, .1)(info)
    reference = objective(prediction, target[:, None], controls, .1)
    torch.testing.assert_close(actual, reference*(7 if reduction == 'sum' else 1))


def test_evaluation_uses_full_cost_to_select_start_and_reports_actual_settings():
    from types import SimpleNamespace
    from gymnasium.spaces import Box
    from stable_worldmodel.planning import ShootingCostEvaluator, GoalMSE
    from tests.test_gauss_newton import ToyLeWM
    from fourier.gauss_newton import TorchGaussNewtonSolver
    model = ToyLeWM().eval().requires_grad_(False)
    solver = TorchGaussNewtonSolver(ShootingCostEvaluator(model, GoalMSE()), [-1., -1.], [1., 1.],
        starts=8, iterations=30, objective_smoothness=.1, damping_convention='legacy_sum', step_norm='linf')
    solver.configure(action_space=Box(-1, 1, (1, 2)), n_envs=1,
                     config=SimpleNamespace(horizon=1, action_block=5))
    with torch.inference_mode():
        out = solver(dict(pixels=torch.zeros(1, 1, 2), goal=torch.ones(1, 1, 2), action=torch.zeros(1, 1, 2)))
    controls = out['actions'].reshape(1, 5, 2)
    expected = objective(controls.sum(-2), torch.ones(1, 2), controls, .1)*2
    assert out['costs'][0] == pytest.approx(expected.item(), abs=1e-9)
    assert solver.diagnostics[-1]['starts'] == 8 and solver.diagnostics[-1]['iterations'] == 30
    assert solver.diagnostics[-1]['objective_smoothness'] == .1
    assert solver.diagnostics[-1]['step_norm'] == 'linf'
