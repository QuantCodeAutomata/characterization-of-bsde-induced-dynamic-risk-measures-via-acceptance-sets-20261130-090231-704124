"""Representation formula (3.5) (and its specializations (4.6), (5.11)):
recovering the driver g(t, y, z) from the risk measure evaluated on simple
perturbations -y - z . Delta_eps W_t (Theorem 3.12).

Custom implementation of the paper's equation (3.5):

    g(t, y, z) = L^q-lim_{eps -> 0} [rho_{t,t+eps}(-y - z.Delta_eps W_t) - y] / eps.

Since an exact eps -> 0 limit cannot be taken numerically, the quotient is
evaluated at a geometrically decreasing sequence of eps values and
extrapolated to eps = 0 by a least-squares polynomial fit in sqrt(eps): the
leading-order Monte Carlo/discretization error of a backward-Euler scheme
driven by Brownian increments of size sqrt(eps) is O(sqrt(eps)) (implementation_notes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from data.generate_synthetic import simulate_brownian_motion
from src.bsde_solver import Driver, solve_bsde

RhoFunction = Callable[[float, float, float, np.ndarray], float]


def simulate_rho_bsde(
    driver: Driver,
    t: float,
    eps: float,
    y: float,
    z: np.ndarray,
    n_steps_sub: int,
    n_paths: int,
    rng: np.random.Generator,
    basis_degree: int = 2,
) -> float:
    """rho_{t,t+eps}^g(-y - z.Delta_eps W_t), by Monte Carlo BSDE simulation
    of the short window [t, t+eps] with terminal condition X = -y - z.Delta_eps W_t
    (Theorem 3.12's representation formula (3.5)).

    ``n_steps_sub`` is interpreted as a step density (steps per unit time), not
    an absolute step count: the number of substeps used to resolve [t, t+eps] is
    ``max(1, round(n_steps_sub * eps))``, so the backward-Euler step size stays
    of order ``1/n_steps_sub`` instead of shrinking to ``eps/n_steps_sub`` as
    eps -> 0. Holding the absolute step count fixed while eps shrinks was found
    to blow up the regression-based Z estimate (its sampling noise is divided
    by the step size dt at every backward step), which biases the driver
    recovery at the very small eps needed for the eps -> 0 extrapolation.
    """
    z = np.atleast_1d(np.asarray(z, dtype=float))
    dim = z.shape[0]
    steps = max(1, round(n_steps_sub * eps))
    _, W = simulate_brownian_motion(t, eps, steps, n_paths, dim=dim, rng=rng)
    terminal_value = -y - W[:, -1, :] @ z
    solution = solve_bsde(driver, np.linspace(t, t + eps, steps + 1), W, terminal_value, basis_degree)
    return solution.y0


@dataclass
class DriverRecoveryResult:
    """Output of :func:`recover_driver`.

    eps_values: the eps_k used.
    quotients: [rho_{t,t+eps}(-y-z.DeltaW) - y] / eps for each eps_k.
    g_hat: the extrapolated value of g(t, y, z) at eps -> 0.
    fit_coeffs: coefficients of the polynomial fit in sqrt(eps).
    """

    eps_values: np.ndarray
    quotients: np.ndarray
    g_hat: float
    fit_coeffs: np.ndarray


def recover_driver(
    rho_function: RhoFunction,
    t: float,
    y: float,
    z: np.ndarray,
    eps_values: np.ndarray,
    degree: int = 2,
) -> DriverRecoveryResult:
    """Apply formula (3.5): evaluate the difference quotient at each eps in
    ``eps_values`` and extrapolate to eps = 0 by polynomial regression in
    sqrt(eps).

    ``rho_function(t, eps, y, z)`` must return rho_{t,t+eps}(-y - z.Delta_eps W_t).

    The fit is weighted by ``eps**2``. The Monte Carlo sampling error of
    ``rho_function`` at fixed path count M is of roughly constant scale across
    eps_k (it is dominated by the terminal-value draw, not by eps), so the
    quotient's noise variance scales like ``eps**-2`` and an unweighted fit
    lets the smallest, noisiest eps dominate the extrapolated intercept. This
    inverse-variance weighting is a practical choice for the eps -> 0 limit,
    whose exact numerical criterion the paper leaves open (Theorem 3.12).
    """
    eps_values = np.asarray(eps_values, dtype=float)
    quotients = np.array(
        [(rho_function(t, eps, y, z) - y) / eps for eps in eps_values]
    )
    x = np.sqrt(eps_values)
    design = np.vander(x, N=degree + 1, increasing=True)
    weights = eps_values**2
    sqrt_w = np.sqrt(weights)
    coeffs, *_ = np.linalg.lstsq(design * sqrt_w[:, None], quotients * sqrt_w, rcond=None)
    g_hat = float(coeffs[0])  # the sqrt(eps)^0 term is the eps -> 0 extrapolated value
    return DriverRecoveryResult(
        eps_values=eps_values, quotients=quotients, g_hat=g_hat, fit_coeffs=coeffs
    )
