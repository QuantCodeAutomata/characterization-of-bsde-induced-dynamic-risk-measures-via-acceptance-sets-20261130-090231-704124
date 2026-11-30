"""Synthetic data for the BSDE-induced risk-measure experiments.

All experiments in this repository are purely probabilistic: they study a
filtered probability space supporting a d-dimensional Brownian motion W on
[0, T] (Section 2.1 of the paper). There is no market-data input anywhere in
this replication; every position, scenario and benchmark is a function of
simulated Brownian paths. This module is the single place where such paths
are generated, so every experiment shares the same simulation routine.
"""

from __future__ import annotations

import numpy as np


def simulate_brownian_motion(
    t_start: float,
    horizon: float,
    n_steps: int,
    n_paths: int,
    dim: int = 1,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate ``n_paths`` independent paths of a ``dim``-dimensional
    standard Brownian motion on ``[t_start, t_start + horizon]``.

    Parameters
    ----------
    t_start: the initial time of the simulated window.
    horizon: the length of the simulated window (horizon = t_end - t_start).
    n_steps: number of equally spaced time increments.
    n_paths: number of Monte Carlo paths (independent realizations).
    dim: dimension d of the Brownian motion (Section 2.1).
    rng: a numpy random Generator; a fresh default_rng() is used if None.

    Returns
    -------
    times: array of shape (n_steps + 1,), the time grid.
    W: array of shape (n_paths, n_steps + 1, dim), with W[:, 0, :] == 0,
       i.e. paths of W_u - W_{t_start} started at zero.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if n_steps < 1:
        raise ValueError("n_steps must be a positive integer")
    if n_paths < 1:
        raise ValueError("n_paths must be a positive integer")
    rng = rng if rng is not None else np.random.default_rng()
    dt = horizon / n_steps
    times = t_start + dt * np.arange(n_steps + 1)
    increments = rng.standard_normal((n_paths, n_steps, dim)) * np.sqrt(dt)
    W = np.zeros((n_paths, n_steps + 1, dim))
    W[:, 1:, :] = np.cumsum(increments, axis=1)
    return times, W
