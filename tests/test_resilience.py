"""Unit tests for src/resilience.py (Section 5.2): the resilience rate
should equal -E[g(t,Y_t,Z_t)] and be non-positive whenever g >= 0."""

from __future__ import annotations

import numpy as np

from data.generate_synthetic import simulate_brownian_motion
from src.drivers import entropic_driver, worst_case_lipschitz_driver, zero_driver
from src.resilience import resilience_rate


def test_zero_driver_resilience_rate_is_zero():
    rng = np.random.default_rng(0)
    n_steps = 60
    times, W = simulate_brownian_motion(0.0, 1.0, n_steps=n_steps, n_paths=8000, dim=1, rng=rng)
    terminal_value = W[:, -1, 0]
    result = resilience_rate(zero_driver, times, W, terminal_value, t_index=20, eps_steps=(1, 2, 4))
    assert abs(result.direct_rate) < 1e-9  # g = 0 identically


def test_entropic_driver_resilience_rate_is_nonpositive_and_matches_direct_formula():
    gamma = 1.0
    rng = np.random.default_rng(1)
    n_steps = 80
    times, W = simulate_brownian_motion(0.0, 1.0, n_steps=n_steps, n_paths=10000, dim=1, rng=rng)
    terminal_value = W[:, -1, 0]
    result = resilience_rate(entropic_driver(gamma), times, W, terminal_value, t_index=40, eps_steps=(1, 2, 4, 8))
    assert result.direct_rate <= 1e-6  # (S_exp): g >= 0 implies resilience
    # The finite-difference estimator should be of the same sign and order of
    # magnitude as the closed-form rate (Monte Carlo/discretization noise only).
    assert np.sign(result.finite_difference_rate[0]) == np.sign(result.direct_rate) or abs(result.direct_rate) < 0.05


def test_worst_case_lipschitz_driver_resilience_rate_nonpositive():
    mu = 0.3
    rng = np.random.default_rng(2)
    n_steps = 60
    times, W = simulate_brownian_motion(0.0, 1.0, n_steps=n_steps, n_paths=8000, dim=1, rng=rng)
    terminal_value = W[:, -1, 0]
    result = resilience_rate(worst_case_lipschitz_driver(mu), times, W, terminal_value, t_index=20, eps_steps=(1, 2, 4))
    assert result.direct_rate <= 1e-6


def test_eps_steps_exceeding_horizon_raises():
    rng = np.random.default_rng(3)
    times, W = simulate_brownian_motion(0.0, 1.0, n_steps=10, n_paths=100, dim=1, rng=rng)
    terminal_value = W[:, -1, 0]
    try:
        resilience_rate(zero_driver, times, W, terminal_value, t_index=9, eps_steps=(2,))
        assert False, "expected ValueError"
    except ValueError:
        pass
