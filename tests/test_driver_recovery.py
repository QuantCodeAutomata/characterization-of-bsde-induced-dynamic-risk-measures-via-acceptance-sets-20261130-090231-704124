"""Unit tests for src/driver_recovery.py: the representation formula (3.5)
should recover a known analytical driver from BSDE simulations on
[t, t + eps] for decreasing eps, within Monte Carlo tolerance."""

from __future__ import annotations

import numpy as np

from src import config
from src.driver_recovery import recover_driver, simulate_rho_bsde
from src.drivers import entropic_driver, zero_driver


def test_recovers_zero_driver():
    rng = np.random.default_rng(10)
    eps_values = 1.0 * 2.0 ** (-np.arange(2, 7).astype(float))

    def rho_function(t, eps, y, z):
        return simulate_rho_bsde(zero_driver, t, eps, y, np.array([z]), n_steps_sub=40, n_paths=4000, rng=rng)

    result = recover_driver(rho_function, t=0.3, y=0.5, z=0.7, eps_values=eps_values, degree=1)
    assert abs(result.g_hat - 0.0) < 0.1


def test_recovers_entropic_driver_quadratic_in_z():
    gamma = 1.5
    rng = np.random.default_rng(11)
    eps_values = 1.0 * 2.0 ** (-np.arange(2, 7).astype(float))

    def rho_function(t, eps, y, z, _z=1.0):
        return simulate_rho_bsde(entropic_driver(gamma), t, eps, y, np.array([_z]),
                                  n_steps_sub=40, n_paths=6000, rng=rng)

    result = recover_driver(rho_function, t=0.4, y=0.0, z=1.0, eps_values=eps_values, degree=1)
    expected = 0.5 * gamma * 1.0**2
    assert abs(result.g_hat - expected) < 0.3 * expected


def test_recovery_quotients_have_correct_length():
    rng = np.random.default_rng(12)
    eps_values = 1.0 * 2.0 ** (-np.arange(2, 5).astype(float))

    def rho_function(t, eps, y, z):
        return y + 0.0 * eps

    result = recover_driver(rho_function, 0.0, 0.0, 0.0, eps_values, degree=1)
    assert result.quotients.shape == eps_values.shape
    assert abs(result.g_hat) < 1e-8
