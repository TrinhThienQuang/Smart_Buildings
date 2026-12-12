"""Conditional action response with explicit variable air feedback and source memory."""
import numpy as np


def solve_increment(coefficients, adjacency, prior, older, previous_power,
                    baseline_sources, alternate_sources, baseline_end,
                    neighbor_sources):
    """Solve current incremental temperatures, then return predicted power state.

    Physical conductance is in W/K and power state in kW. Coefficients multiply
    kW source powers. This is why conductance is divided by 1000 in the matrix.
    """
    count = len(prior)
    g0, supply0, coil0 = baseline_sources
    g1, supply1, coil1 = alternate_sources
    k, memory, coil_gain, air_gain, old_coil_gain, old_air_gain = coefficients[:, :6].T
    passive = (1.0 - k) * prior + memory * (prior - older)
    coil_delta = (coil1 - coil0) / 1000.0
    affine_air_delta = ((g1 * supply1 - g0 * supply0)
                        - (g1 - g0) * baseline_end) / 1000.0
    rhs = (passive + coil_gain * coil_delta + air_gain * affine_air_delta
           + old_coil_gain * previous_power[0] + old_air_gain * previous_power[1])
    matrix = np.eye(count) + np.diag(air_gain * g1 / 1000.0)
    if neighbor_sources:
        neighbor_coil, neighbor_air, old_neighbor_coil, old_neighbor_air = coefficients[:, 6:].T
        rhs += (neighbor_coil * (adjacency @ coil_delta)
                + neighbor_air * (adjacency @ affine_air_delta)
                + old_neighbor_coil * (adjacency @ previous_power[0])
                + old_neighbor_air * (adjacency @ previous_power[1]))
        matrix += neighbor_air[:, None] * adjacency * (g1[None, :] / 1000.0)
    current = np.linalg.solve(matrix, rhs)
    current_power = np.stack((coil_delta, affine_air_delta - g1 * current / 1000.0))
    reconstructed = (passive + coil_gain * current_power[0] + air_gain * current_power[1]
                     + old_coil_gain * previous_power[0] + old_air_gain * previous_power[1])
    if neighbor_sources:
        reconstructed += (neighbor_coil * (adjacency @ current_power[0])
                          + neighbor_air * (adjacency @ current_power[1])
                          + old_neighbor_coil * (adjacency @ previous_power[0])
                          + old_neighbor_air * (adjacency @ previous_power[1]))
    assert np.isfinite(current).all() and np.isfinite(current_power).all()
    residual = float(np.max(abs(matrix @ current - rhs)))
    equation_residual = float(np.max(abs(current - reconstructed)))
    scale = max(1.0, float(np.max(abs(rhs))), float(np.max(abs(current))))
    assert residual / scale < 1e-10 and equation_residual / scale < 1e-10
    diagnostics = dict(matrix_residual=residual, equation_residual=equation_residual,
                       scaled_residual=max(residual, equation_residual) / scale,
                       matrix_condition=float(np.linalg.cond(matrix)))
    return current, current_power, diagnostics


def predict_response(baseline_plan, alternate_plan, baseline_start, baseline_end,
                     issue_observation, coefficients, adjacency, physical,
                     neighbor_sources, oracle_observations=None):
    """Plans and baseline forecasts are explicit inputs. Primary sensors are issue-only."""
    count = coefficients.shape[0]
    prior = np.zeros(count)
    older = np.zeros(count)
    previous_power = np.zeros((2, count))
    temperatures, powers, diagnostics = [], [], []
    for j in range(len(baseline_start)):
        physical_sources = []
        for branch, plan, start in ((0, baseline_plan, baseline_start[j]),
                                    (1, alternate_plan, baseline_start[j] + prior)):
            observation = (issue_observation if oracle_observations is None
                           else oracle_observations[branch][j])
            command = dict(continuous_action=plan['actions'][j],
                           discrete_action=plan['discrete'][j])
            physical_sources.append(physical(command, observation, start))
        current, current_power, info = solve_increment(
            coefficients, adjacency, prior, older, previous_power,
            physical_sources[0], physical_sources[1], baseline_end[j], neighbor_sources)
        temperatures.append(current)
        powers.append(current_power)
        diagnostics.append(info)
        older, prior = prior, current
        previous_power = current_power
    return dict(temperature=np.asarray(temperatures), power_kw=np.asarray(powers),
                diagnostics=diagnostics)
