import numpy as np
import pytest

from fourier.trajectory_metrics import native_slew, realized_costs, remaining_unsatisfied


def test_additive_cost_against_independent_transition_sum():
    commands = np.random.default_rng(8).normal(size=(25, 7))
    actual = realized_costs(3.0, commands, 0.1, "sum", 192)
    for t in range(26):
        reference = 3.0 + sum(
            0.1 * 192 * sum((commands[k, j] - commands[k - 1, j]) ** 2 for j in range(7))
            / (24 * 7)
            for k in range(max(1, t), 25)
        )
        assert actual["additive_cost_to_go"][t] == pytest.approx(reference)
    np.testing.assert_allclose(
        np.diff(actual["additive_cost_to_go"]), -np.asarray(actual["normalized_running_cost"])
    )


def test_suffix_objective_is_distinct_from_additive_cost():
    commands = np.arange(25)[:, None] ** 2
    actual = realized_costs(0.0, commands, 0.1, "sum", 2)
    for t in range(24):
        reference = 0.2 * sum(
            (commands[k + 1, 0] - commands[k, 0]) ** 2 for k in range(t, 24)
        ) / (24 - t)
        assert actual["suffix_objective"][t] == pytest.approx(reference)
    assert actual["suffix_objective"][10] != actual["additive_cost_to_go"][10]


def test_goal_only_and_reduction_units():
    commands = np.arange(25)[:, None]
    goal_only = realized_costs(7.0, commands, 0.0, "sum", 192)
    np.testing.assert_array_equal(goal_only["additive_cost_to_go"], np.full(26, 7.0))
    mean = realized_costs(2.0, commands, 0.1, "mean", 192)
    summed = realized_costs(384.0, commands, 0.1, "sum", 192)
    np.testing.assert_allclose(
        np.asarray(mean["additive_cost_to_go"]) * 192, summed["additive_cost_to_go"]
    )


def test_success_does_not_count_initial_or_erase_later_loss():
    success = np.zeros(26, bool)
    success[0] = True
    assert remaining_unsatisfied(success)[0] == 25
    success[5:10] = True
    actual = remaining_unsatisfied(success)
    assert actual[0] == 20
    np.testing.assert_array_equal(actual[:-1] - actual[1:], (~success[1:]).astype(int))


def test_slew_keeps_transition_across_a_replan():
    commands = np.zeros((25, 2))
    commands[5:] = 1.0
    actual = native_slew(commands)
    assert actual[5] == pytest.approx(1 / 24)
    assert actual[6] == 0.0


@pytest.mark.parametrize("commands", [np.zeros((24, 2)), np.zeros((25, 0)), np.full((25, 2), np.nan)])
def test_incomplete_or_invalid_commands_rejected(commands):
    with pytest.raises(ValueError):
        realized_costs(1.0, commands, 0.1, "mean", 192)


@pytest.mark.parametrize(
    "changes", [{"terminal": float("nan")}, {"beta": float("nan")}, {"beta": -1},
                {"reduction": "unknown"}, {"latent_width": 0}, {"latent_width": 2.5}]
)
def test_invalid_cost_definition_rejected(changes):
    arguments = dict(terminal=1.0, normalized_commands=np.zeros((25, 2)), beta=0.1,
                     reduction="mean", latent_width=192)
    with pytest.raises(ValueError):
        realized_costs(**(arguments | changes))


def test_truncated_observations_are_not_padded():
    with pytest.raises(ValueError):
        remaining_unsatisfied(np.ones(15, bool))
