"""The legacy planner can share a process with x64-enabled JAX planners."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fourier.legacy_projected_gn import make_projected_gn, stack_parameters


@pytest.mark.parametrize("derivative_mode", ["analytic", "autodiff"])
def test_float32_legacy_solve_is_independent_of_global_x64(derivative_mode):
    result = []
    for enabled in (False, True):
        with jax.experimental.enable_x64(enabled):
            parameters = stack_parameters({
                "autonomous_matrix": np.zeros((2, 2), dtype=np.float32),
                "B": np.array([[0.3, 0.1], [0.0, 0.2]], dtype=np.float32),
            })
            state = jnp.zeros((1, 2), dtype=jnp.float32)
            goal = jnp.array([[1.0, -0.5]], dtype=jnp.float32)
            initial = jnp.zeros((1, 4, 2), dtype=jnp.float32)
            solve, cost = make_projected_gn(
                horizon=4, iterations=3, derivative_mode=derivative_mode
            )
            controls = solve(parameters, state, goal, initial)
            assert controls.dtype == jnp.float32
            assert np.isfinite(controls).all()
            assert float(cost(parameters, state, goal, controls)[0]) < float(
                cost(parameters, state, goal, initial)[0]
            )
            result.append(np.asarray(controls))
    np.testing.assert_allclose(result[0], result[1], atol=1e-6, rtol=1e-6)
