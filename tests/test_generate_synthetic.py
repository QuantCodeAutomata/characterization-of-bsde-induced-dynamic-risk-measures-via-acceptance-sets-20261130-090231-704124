"""Unit tests for data/generate_synthetic.py (Brownian motion simulation)."""

from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic import simulate_brownian_motion


def test_shapes_and_initial_value():
    times, W = simulate_brownian_motion(0.0, 1.0, n_steps=50, n_paths=200, dim=2, rng=np.random.default_rng(1))
    assert times.shape == (51,)
    assert W.shape == (200, 51, 2)
    assert np.allclose(W[:, 0, :], 0.0)


def test_time_grid_starts_at_t_start():
    times, _ = simulate_brownian_motion(0.3, 0.5, n_steps=10, n_paths=5, rng=np.random.default_rng(0))
    assert np.isclose(times[0], 0.3)
    assert np.isclose(times[-1], 0.8)


def test_increment_variance_matches_dt():
    """Var(W_T - W_0) should be close to T (standard Brownian motion scaling)."""
    rng = np.random.default_rng(42)
    _, W = simulate_brownian_motion(0.0, 2.0, n_steps=200, n_paths=20000, dim=1, rng=rng)
    terminal = W[:, -1, 0]
    assert abs(np.var(terminal) - 2.0) < 0.1
    assert abs(np.mean(terminal)) < 0.05


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        simulate_brownian_motion(0.0, -1.0, 10, 5)
    with pytest.raises(ValueError):
        simulate_brownian_motion(0.0, 1.0, 0, 5)
    with pytest.raises(ValueError):
        simulate_brownian_motion(0.0, 1.0, 10, 0)
