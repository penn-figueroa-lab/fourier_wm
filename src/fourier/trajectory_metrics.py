"""Realized execution metrics for the declared 25-command evaluation protocol.

These are post-hoc trajectory diagnostics, not an optimizer's Bellman value
function. Latent costs are comparable only with the same encoder, objective,
normalization, task, and execution budget. Short trajectories are rejected;
observations after early termination must never be invented.
"""

import numpy as np


def remaining_unsatisfied(success):
    """Count unsuccessful future observations, excluding the initial state."""
    success = np.asarray(success, bool)
    if success.shape != (26,):
        raise ValueError("Need 26 actual observations; no early-stop padding")
    return np.r_[np.cumsum((~success[1:])[::-1])[::-1], 0].astype(int)


def native_slew(controls):
    """Suffix slew with a fixed full-trajectory denominator of 24.

    Changes across replans are included. The transition into command k is
    charged at k; there is no unrecorded prefix-command penalty.
    """
    controls = np.asarray(controls, float)
    if (
        controls.ndim != 2
        or controls.shape[0] != 25
        or controls.shape[1] == 0
        or not np.isfinite(controls).all()
    ):
        raise ValueError("Need 25 finite executed commands with nonempty action channels")
    values = np.mean(np.diff(controls, axis=0) ** 2, axis=1) / 24
    stages = np.r_[0.0, values]
    return np.r_[np.cumsum(stages[::-1])[::-1], 0.0]


def realized_costs(terminal, normalized_commands, beta, reduction, latent_width):
    """Return additive realized cost-to-go and separately normalized suffix cost.

    ``terminal`` is the measured final goal cost, already using ``reduction``.
    Commands must be actually executed commands in the checkpoint's training
    normalization. ``beta`` and ``latent_width`` reproduce the planner's cost
    convention: a sum-reduced goal also scales the smoothness term by width.

    ``additive_cost_to_go`` uses the original 24-transition denominator;
    ``suffix_objective`` recomputes its denominator for each suffix and is not
    Bellman additive. Both contain entries t=0,...,25.
    """
    u = np.asarray(normalized_commands, dtype=np.float64)
    # Validate the complete command history before computing either convention.
    native_slew(u)
    if not np.isfinite(terminal) or terminal < 0 or not np.isfinite(beta) or beta < 0:
        raise ValueError("Finite nonnegative terminal cost and beta required")
    if reduction not in {"mean", "sum"}:
        raise ValueError("Reduction must be mean or sum")
    if (
        isinstance(latent_width, (bool, np.bool_))
        or not isinstance(latent_width, (int, np.integer))
        or latent_width <= 0
    ):
        raise ValueError("Latent width must be a positive integer")
    factor = latent_width if reduction == "sum" else 1.0
    stage = np.r_[0.0, np.mean(np.diff(u, axis=0) ** 2, axis=1) / 24] * beta * factor
    remaining = np.r_[np.cumsum(stage[::-1])[::-1], 0.0]
    suffix = []
    for t in range(26):
        smooth = float(np.mean(np.diff(u[t:], axis=0) ** 2)) if t < 24 else 0.0
        suffix.append(float(terminal + beta * factor * smooth))
    return {
        "terminal_goal_cost": float(terminal),
        "additive_cost_to_go": (terminal + remaining).tolist(),
        "suffix_objective": suffix,
        "normalized_running_cost": stage.tolist(),
        "running_cost_convention": (
            "Full25 denominator; charge transition at entering command; no prefix penalty"
        ),
        "suffix_convention": (
            "Recompute mean squared differences on remaining commands; not Bellman additive"
        ),
    }
