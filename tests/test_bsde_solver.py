"""Unit tests for src/bsde_solver.py against closed-form BSDE solutions.

Reference formulas (Section 2.4, Example 2.4, Section 4.3):
  - g = 0: rho_{s,t}(X) = E[-X | F_s] (conditional expectation).
  - g = (gamma/2)|z|^2: for X = -y - z0 * W_T, the entropic risk measure has
    the exact value rho_{0,T}(X) = y + (gamma/2) z0^2 * T
    (src.drivers.entropic_risk_measure).
"""

from __future__ import annotations

import numpy as np

from data.generate_synthetic import simulate_brownian_motion
from src.bsde_solver import solve_bsde
from src.drivers import entropic_driver, entropic_risk_measure, zero_driver


def test_zero_driver_matches_conditional_expectation():
    rng = np.random.default_rng(0)
    times, W = simulate_brownian_motion(0.0, 1.0, n_steps=50, n_paths=40000, dim=1, rng=rng)
    terminal_value = 2.0 * W[:, -1, 0]  # X = 2 * W_T, E[X] = 0
    solution = solve_bsde(zero_driver, times, W, terminal_value)
    assert abs(solution.y0 - 0.0) < 0.05


def test_zero_driver_matches_conditional_expectation_nonzero_mean():
    rng = np.random.default_rng(1)
    times, W = simulate_brownian_motion(0.0, 1.0, n_steps=50, n_paths=40000, dim=1, rng=rng)
    terminal_value = 1.0 + W[:, -1, 0]  # E[-X] = -1
    solution = solve_bsde(zero_driver, times, W, terminal_value)
    assert abs(solution.y0 - (-1.0)) < 0.05


def test_entropic_driver_matches_closed_form():
    """The regression Monte Carlo scheme has a known upward bias for quadratic
    drivers, coming from the noise in the least-squares estimate of Z feeding
    quadratically into g = (gamma/2)|z|^2 (Jensen's inequality on the convex
    driver); more paths reduce this bias, so a larger path count is used here
    than for the (linear) zero-driver tests above."""
    gamma = 2.0
    z0 = 0.8
    rng = np.random.default_rng(2)
    n_steps, horizon = 40, 1.0
    times, W = simulate_brownian_motion(0.0, horizon, n_steps=n_steps, n_paths=100000, dim=1, rng=rng)
    terminal_value = -z0 * W[:, -1, 0]  # X = -z0 * W_T, so rho = 0 + (gamma/2) z0^2 T
    solution = solve_bsde(entropic_driver(gamma), times, W, terminal_value, basis_degree=2)
    expected = entropic_risk_measure(gamma, 0.0, np.array([z0]), horizon)
    assert abs(solution.y0 - expected) < 0.1 * max(abs(expected), 1.0)


def test_solution_shapes():
    rng = np.random.default_rng(3)
    times, W = simulate_brownian_motion(0.0, 1.0, n_steps=20, n_paths=500, dim=1, rng=rng)
    solution = solve_bsde(zero_driver, times, W, np.zeros(500))
    assert solution.Y.shape == (500, 21)
    assert solution.Z.shape == (500, 20, 1)
    assert np.allclose(solution.Y[:, -1], 0.0)


def test_invalid_terminal_value_shape_raises():
    rng = np.random.default_rng(4)
    times, W = simulate_brownian_motion(0.0, 1.0, n_steps=10, n_paths=50, dim=1, rng=rng)
    try:
        solve_bsde(zero_driver, times, W, np.zeros(10))
        assert False, "expected ValueError"
    except ValueError:
        pass
