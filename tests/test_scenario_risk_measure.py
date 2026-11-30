"""Unit tests for src/scenario_risk_measure.py (Example 5.8's worst-case
risk measure over the scenario set S = {(beta, q): beta in [r,R], |q|<=kappa})."""

from __future__ import annotations

import numpy as np

from src.drivers import corridor_driver_scalar
from src.scenario_risk_measure import ScenarioRiskMeasure


def test_rho_closed_form_matches_analytical_driver_in_the_small_eps_limit():
    """As eps -> 0, [rho_closed_form(eps,y,z) - y]/eps -> R y^- - r y^+ + kappa|z|
    (Example 5.8, formula (5.10))."""
    r, R, kappa = 0.01, 0.05, 0.3
    measure = ScenarioRiskMeasure(r, R, kappa, n_paths=10, beta_grid_size=41, q_grid_size=41, seed=0)
    y, z = 0.5, 0.4
    eps = 1e-5
    quotient = (measure.rho_closed_form(eps, y, z) - y) / eps
    analytical = corridor_driver_scalar(r, R, kappa, y, z)
    assert abs(quotient - analytical) < 1e-2


def test_monte_carlo_rho_close_to_closed_form():
    r, R, kappa = 0.0, 0.05, 0.2
    measure = ScenarioRiskMeasure(r, R, kappa, n_paths=20000, beta_grid_size=21, q_grid_size=21, seed=1)
    y, z, eps = 0.2, 0.3, 0.05
    mc_value = measure.rho(eps, y, z)
    cf_value = measure.rho_closed_form(eps, y, z)
    assert abs(mc_value - cf_value) < 0.05


def test_invalid_corridor_raises():
    try:
        ScenarioRiskMeasure(0.1, 0.05, 0.2, 10, 5, 5, 0)
        assert False, "expected ValueError"
    except ValueError:
        pass
