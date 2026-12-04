import pytest
import torch

from fourier.regularized_gn import projected_step


def solve(mode, initial=None):
    if initial is None:
        initial=torch.zeros(2, 3, 1, dtype=torch.float64)
    terminal=lambda u:u.sum(-2)
    linearize=lambda u:(terminal(u),torch.ones(len(u),1,3,dtype=u.dtype))
    target=torch.full((2,1),3.,dtype=torch.float64)
    return projected_step(terminal,linearize,initial,target,-.1,.1,iterations=30,
        smoothness=0.,damping_convention='mean',step_norm='l2',input_mode=mode)


def test_unprojected_updates_can_cross_native_box_while_projected_updates_cannot():
    unconstrained,cost=solve('unconstrained')
    bounded,bounded_cost=solve('projected')
    assert unconstrained.max()>.9 and cost.max()<1e-12
    assert bounded.max()<=.1 and bounded_cost.min()>7
    # This test deliberately requires a reachable mathematical target outside
    # the actuator box: silently clipping the unconstrained variant must fail.


def test_feasible_line_search_reaches_box_intersection_without_projection():
    controls,cost=solve('feasible_line_search')
    assert controls.min()>=-.1 and controls.max()<=.1
    torch.testing.assert_close(controls,torch.full_like(controls,.1),rtol=1e-5,atol=1e-6)
    assert cost.max()<7.291


def test_unprojected_trial_is_exact_straight_newton_step_for_one_iteration():
    initial=torch.tensor([[[.05],[.01],[0.]]],dtype=torch.float64)
    a=torch.tensor([[1.,2.,3.],[2.,-.5,1.]],dtype=torch.float64)
    target=torch.tensor([[2.,1.]],dtype=torch.float64)
    terminal=lambda u:u.flatten(-2)@a.T
    linearize=lambda u:(terminal(u),a[None])
    delta=torch.linalg.solve(a.T@a/2+.01*torch.eye(3),a.T@(target[0]-terminal(initial)[0])/2)
    expected=initial+delta.reshape_as(initial)
    actual,_=projected_step(terminal,linearize,initial,target,-.1,.1,iterations=1,
        smoothness=0.,damping_convention='mean',step_norm='l2',max_step=100.,input_mode='unconstrained')
    torch.testing.assert_close(actual,expected,rtol=1e-8,atol=1e-9)
    assert actual.max()>.1


def test_invalid_input_mode_cannot_silently_revert_to_projection():
    with pytest.raises(ValueError,match='input feasibility'):
        solve('none')


def test_box_qp_shooting_uses_the_constrained_minimizer_without_trial_projection():
    controls,cost=solve('box_qp')
    torch.testing.assert_close(controls,torch.full_like(controls,.1),rtol=1e-5,atol=1e-6)
    assert controls.min()>=-.1 and controls.max()<=.1
    assert cost.max()<7.291
