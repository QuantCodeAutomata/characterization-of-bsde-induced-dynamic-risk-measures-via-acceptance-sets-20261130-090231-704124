"""Resilience rate of a BSDE-induced dynamic risk measure (Section 5.2).

Custom implementation of
    r_dot_t(X) = lim_{eps->0} (1/eps) E[rho_{t+eps,T}(X) - rho_{t,T}(X)]
                = -E[g(t, Y_t, Z_t)]  for a.e. t,
where (Y, Z) solves the BSDE with parameters (g, T, X) and rho_{t,T}(X) = Y_t
(Section 5.2, resilience rate formula). Reuses src.bsde_solver.solve_bsde: a
single backward solve on a fine time grid over [0, T] gives both Y_t, Z_t
directly (for the -E[g(t,Y_t,Z_t)] formula) and, via finite differences of Y
at grid multiples of the step size, convergent approximations of the
eps -> 0 limit used to define the resilience rate itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.bsde_solver import Driver, solve_bsde


@dataclass
class ResilienceResult:
    eps_values: np.ndarray  # eps = k * dt, k in eps_steps
    finite_difference_rate: np.ndarray  # E[Y_{t+eps} - Y_t] / eps for each eps
    direct_rate: float  # -E[g(t, Y_t, Z_t)], the a.e.-t closed-form resilience rate


def resilience_rate(
    driver: Driver,
    times: np.ndarray,
    W: np.ndarray,
    terminal_value: np.ndarray,
    t_index: int,
    eps_steps: tuple,
    basis_degree: int = 2,
) -> ResilienceResult:
    """Compute the resilience rate at grid time ``times[t_index]`` for the
    BSDE with driver ``driver`` and terminal condition ``terminal_value``,
    both by finite differences of Y and by the closed-form -E[g(t,Y_t,Z_t)]."""
    n_steps = W.shape[1] - 1
    max_step = max(eps_steps)
    if t_index + max_step > n_steps:
        raise ValueError("t_index + max(eps_steps) exceeds the simulated horizon")

    solution = solve_bsde(driver, times, W, terminal_value, basis_degree)
    Y, Z = solution.Y, solution.Z
    dt = times[1] - times[0]

    eps_values = np.array([k * dt for k in eps_steps])
    fd_rate = np.array(
        [np.mean(Y[:, t_index + k] - Y[:, t_index]) / (k * dt) for k in eps_steps]
    )
    direct_rate = -float(np.mean(driver(times[t_index], Y[:, t_index], Z[:, t_index])))
    return ResilienceResult(
        eps_values=eps_values, finite_difference_rate=fd_rate, direct_rate=direct_rate
    )
