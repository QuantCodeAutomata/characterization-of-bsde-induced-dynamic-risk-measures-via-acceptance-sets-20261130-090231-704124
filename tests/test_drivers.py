"""Unit tests for src/drivers.py: analytical driver formulas of Examples
5.8 and 5.9, and their stated structural properties."""

from __future__ import annotations

import numpy as np

from src.drivers import (
    benchmark_switching_driver,
    benchmark_switching_driver_vectorized,
    corridor_driver_scalar,
    entropic_driver,
    entropic_risk_measure,
    worst_case_lipschitz_driver,
    zero_driver,
)


def test_zero_driver_is_identically_zero():
    y = np.array([1.0, -2.0, 0.5])
    z = np.array([[0.1], [0.2], [-0.3]])
    assert np.allclose(zero_driver(0.3, y, z), 0.0)


def test_entropic_driver_quadratic_growth_and_y_independence():
    gamma = 2.0
    driver = entropic_driver(gamma)
    y = np.array([0.0, 5.0, -5.0])
    z = np.array([[1.0], [1.0], [1.0]])
    values = driver(0.5, y, z)
    assert np.allclose(values, 0.5 * gamma * 1.0**2)  # independent of y
    z2 = np.array([[2.0], [2.0], [2.0]])
    assert np.allclose(driver(0.5, y, z2), 0.5 * gamma * 4.0)  # quadratic in z


def test_entropic_risk_measure_matches_driver_scaling():
    gamma, z0, horizon = 1.0, 0.7, 2.0
    rho = entropic_risk_measure(gamma, y=0.0, z=np.array([z0]), horizon=horizon)
    assert abs(rho - 0.5 * gamma * z0**2 * horizon) < 1e-10


def test_corridor_driver_piecewise_linear_in_y():
    """g(y,0) = max_{beta in [r,R]}(-beta*y): for y>0 the maximizer is
    beta=r (g=-r*y), for y<0 it is beta=R (g=R*(-y)) (paper, Section 5.5,
    Example 5.8, formula (5.10) and its equivalent max representation)."""
    r, R, kappa = 0.01, 0.05, 0.2
    g_pos = corridor_driver_scalar(r, R, kappa, y=1.0, z=0.0)
    g_neg = corridor_driver_scalar(r, R, kappa, y=-1.0, z=0.0)
    assert abs(g_pos - (-r * 1.0)) < 1e-12
    assert abs(g_neg - R * 1.0) < 1e-12


def test_corridor_driver_convex_in_z_and_nonnegative_for_r_ge_0():
    r, R, kappa = 0.0, 0.05, 0.3
    z_vals = np.linspace(-2, 2, 21)
    g_vals = np.array([corridor_driver_scalar(r, R, kappa, 0.0, z) for z in z_vals])
    assert np.all(g_vals >= -1e-12)
    mid = len(z_vals) // 2
    assert g_vals[mid] <= 0.5 * (g_vals[mid - 1] + g_vals[mid + 1]) + 1e-9


def test_corridor_driver_y_independent_only_when_r_equals_R_equals_zero():
    """g(y,0) = max_{beta in [r,R]}(-beta*y) is independent of y only when
    the corridor degenerates to the single rate beta=r=R=0 (cash-additivity
    requires a y-independent driver); a nondegenerate corridor, even with
    r=R != 0, still gives g(y,0) = -r*y, which depends on y."""
    kappa = 0.1
    y_vals = np.array([-1.0, 0.0, 1.0])
    g_degenerate = [corridor_driver_scalar(0.0, 0.0, kappa, y, 0.0) for y in y_vals]
    assert np.allclose(g_degenerate, g_degenerate[0])
    g_equal_nonzero = [corridor_driver_scalar(0.03, 0.03, kappa, y, 0.0) for y in y_vals]
    assert not np.allclose(g_equal_nonzero, g_equal_nonzero[0])
    g_corridor = [corridor_driver_scalar(0.01, 0.05, kappa, y, 0.0) for y in y_vals]
    assert not np.allclose(g_corridor, g_corridor[0])


def test_benchmark_switching_driver_is_pointwise_minimum():
    drifts, vols, mu = (0.0, 0.02), (0.0, 0.5), 0.3
    driver = benchmark_switching_driver(drifts, vols, mu)
    z = 0.1
    expected = min(0.0 + mu * abs(z + 0.0), 0.02 + mu * abs(z + 0.5))
    assert abs(driver(0.5, z) - expected) < 1e-12


def test_benchmark_switching_driver_vectorized_matches_scalar():
    drifts, vols, mu = (0.0, 0.02, 0.05), (0.0, 0.4, -0.6), 0.3
    scalar_driver = benchmark_switching_driver(drifts, vols, mu)
    vec_driver = benchmark_switching_driver_vectorized(drifts, vols, mu)
    z_vals = np.array([-1.0, 0.0, 0.3, 1.2])
    y = np.zeros_like(z_vals)
    z_col = z_vals.reshape(-1, 1)
    vec_values = vec_driver(0.5, y, z_col)
    scalar_values = np.array([scalar_driver(0.5, z) for z in z_vals])
    assert np.allclose(vec_values, scalar_values)


def test_benchmark_switching_driver_free_replication_of_a_benchmark():
    """With zero drifts, g(u, -b^i) = 0: replicating benchmark i exactly is free."""
    drifts, vols, mu = (0.0, 0.0, 0.0), (0.0, 0.4, -0.6), 0.3
    driver = benchmark_switching_driver(drifts, vols, mu)
    assert abs(driver(0.5, -0.4)) < 1e-12
    assert abs(driver(0.5, 0.6)) < 1e-12


def test_worst_case_lipschitz_driver_is_mu_times_abs_z():
    mu = 0.4
    driver = worst_case_lipschitz_driver(mu)
    y = np.array([0.0, 0.0])
    z = np.array([[1.0], [-1.0]])
    assert np.allclose(driver(0.0, y, z), mu * 1.0)
