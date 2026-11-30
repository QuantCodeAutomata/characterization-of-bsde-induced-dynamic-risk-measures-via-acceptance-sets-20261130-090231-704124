"""Monte Carlo backward stochastic differential equation (BSDE) solver.

Custom implementation: no general-purpose quantitative-finance library
(portfolio optimization, backtesting, volatility, or regime-detection
packages) provides a BSDE solver. The solver discretizes, by regression
Monte Carlo (Gobet-Lemor-Warin / Bouchard-Touzi scheme), the BSDE of
Section 2.4 of the paper:

    Y_r = -X + int_r^t g(u, Y_u, Z_u) du - int_r^t Z_u . dW_u,  r in [0, t],

whose solution defines the BSDE-induced risk measure rho^g_{s,t}(X) := Y_s
(Section 2.4, just above Example 2.4). At each backward step the conditional
expectations E[Y_{i+1} | F_i] and E[Y_{i+1} (W_{i+1}-W_i) | F_i] are estimated
by least-squares regression of the simulated values on a polynomial basis of
the running Brownian increment, which is the natural Markovian state here
since every driver used in this repository depends on (t, y, z) only (not
directly on the path).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Driver = Callable[[float, np.ndarray, np.ndarray], np.ndarray]


@dataclass
class BSDESolution:
    """Output of :func:`solve_bsde`.

    Y: array (n_paths, n_steps + 1), the value process (Y[:, 0] holds the
        deterministic risk-measure evaluation rho_{t0, t0+horizon}(X)).
    Z: array (n_paths, n_steps, dim), the (regression-based) control process.
    times: array (n_steps + 1,), the time grid.
    """

    Y: np.ndarray
    Z: np.ndarray
    times: np.ndarray

    @property
    def y0(self) -> float:
        """rho_{t0,t0+horizon}(X) = Y_{t0}, identical across paths up to MC noise."""
        return float(np.mean(self.Y[:, 0]))

    @property
    def z0(self) -> np.ndarray:
        """Z at the initial time, identical across paths up to MC noise."""
        return np.mean(self.Z[:, 0, :], axis=0)


def _poly_basis(state: np.ndarray, degree: int) -> np.ndarray:
    """Polynomial basis [1, s_1, s_1^2, ..., s_d, s_d^2, ...] of degree ``degree``
    evaluated at ``state`` of shape (n_paths, dim)."""
    n_paths, dim = state.shape
    cols = [np.ones(n_paths)]
    for k in range(1, dim + 1):
        for power in range(1, degree + 1):
            cols.append(state[:, k - 1] ** power)
    return np.column_stack(cols)


def _regress(y: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Least-squares fitted values of ``y`` on ``basis`` (in-sample projection,
    i.e. the Monte Carlo estimate of E[y | state])."""
    coeffs, *_ = np.linalg.lstsq(basis, y, rcond=None)
    return basis @ coeffs


def solve_bsde(
    driver: Driver,
    times: np.ndarray,
    W: np.ndarray,
    terminal_value: np.ndarray,
    basis_degree: int = 2,
) -> BSDESolution:
    """Solve the BSDE with driver ``driver`` and terminal condition ``-X``
    (so that ``Y[:, -1] = -terminal_value = -X``), by backward induction.

    Parameters
    ----------
    driver: callable g(t, y, z) -> array of shape (n_paths,), vectorized over
        the Monte Carlo paths; y has shape (n_paths,), z has shape
        (n_paths, dim).
    times: array (n_steps + 1,) of the time grid of the simulated window.
    W: array (n_paths, n_steps + 1, dim), increments of W relative to the
        window's start (as returned by data.generate_synthetic).
    terminal_value: array (n_paths,), the terminal position X (so that
        Y[:, -1] = -X, matching rho_{s,t}^g(X) = Y_s in Section 2.4).
    basis_degree: degree of the polynomial regression basis in the running
        Brownian increment, used to estimate the conditional expectations at
        each backward step.
    """
    n_paths, n_steps_plus_1, dim = W.shape
    n_steps = n_steps_plus_1 - 1
    if terminal_value.shape != (n_paths,):
        raise ValueError("terminal_value must have shape (n_paths,)")

    Y = np.zeros((n_paths, n_steps + 1))
    Z = np.zeros((n_paths, n_steps, dim))
    Y[:, -1] = -terminal_value

    for i in range(n_steps - 1, -1, -1):
        dt = times[i + 1] - times[i]
        dW = W[:, i + 1, :] - W[:, i, :]
        state = W[:, i, :]  # running increment since the window's start (Markovian state)
        basis = _poly_basis(state, basis_degree)

        e_y_next = _regress(Y[:, i + 1], basis)
        z_i = np.column_stack(
            [_regress(Y[:, i + 1] * dW[:, k], basis) / dt for k in range(dim)]
        )
        g_val = driver(times[i], e_y_next, z_i)
        Y[:, i] = e_y_next + g_val * dt
        Z[:, i, :] = z_i

    return BSDESolution(Y=Y, Z=Z, times=times)
