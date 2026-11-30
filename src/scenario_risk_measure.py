"""Worst-case-over-scenarios risk measure used in Example 5.8 (interest-rate
corridor) and, as its special case r = R = 0, in the reference risk measure
rho^mu of Example 5.9.

Custom implementation of Section 5.5's acceptance rule

    A^m_{s,t} = {X in L^p(F_t): m + E[Gamma^{beta,q}_{s,t} X | F_s] >= 0
                 for all (beta, q) in S},

whose induced risk measure is the worst-case expected discounted loss

    rho_{s,t}(X) = ess sup_{(beta,q) in S} E[-Gamma^{beta,q}_{s,t} X | F_s],

with stochastic discount factor
    Gamma^{beta,q}_{s,t} = exp(-int_s^t beta_u du + int_s^t q_u.dW_u - (1/2) int_s^t |q_u|^2 du)
(Section 5.5, just above Example 5.8). For constant scenarios (beta, q) on a
short window [t, t+eps] this reduces to
    Gamma^{beta,q}_{t,t+eps} = exp(-beta*eps + q.Delta_eps W_t - (1/2)|q|^2*eps).
S is discretized as beta in a grid over [r, R] and |q| <= kappa (a grid over
[-kappa, kappa] in the scalar, d=1 case used here).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


class ScenarioRiskMeasure:
    """Worst-case risk measure over scenarios (beta, q) with beta in [r, R]
    and |q| <= kappa (Example 5.8; r = R = 0 gives the Example 5.9 reference
    measure with Lipschitz constant kappa = mu)."""

    def __init__(
        self,
        r: float,
        R: float,
        kappa: float,
        n_paths: int,
        beta_grid_size: int,
        q_grid_size: int,
        seed: int,
    ):
        if r > R:
            raise ValueError("r must be <= R")
        if kappa < 0:
            raise ValueError("kappa must be non-negative")
        self.r, self.R, self.kappa = r, R, kappa
        self.n_paths = n_paths
        self.betas = np.linspace(r, R, beta_grid_size)
        self.qs = np.linspace(-kappa, kappa, q_grid_size)
        self.rng = np.random.default_rng(seed)
        self._cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def _paths(self, eps: float) -> tuple[np.ndarray, np.ndarray]:
        """Monte Carlo Gamma^{beta,q}_{t,t+eps} grid (n_beta, n_q, n_paths) and
        the Brownian increment dW (n_paths,), cached by eps so repeated calls
        at different (y, z) reuse the same simulated paths."""
        if eps not in self._cache:
            dW = self.rng.standard_normal(self.n_paths) * np.sqrt(eps)
            beta = self.betas[:, None, None]
            q = self.qs[None, :, None]
            gamma = np.exp(-beta * eps + q * dW[None, None, :] - 0.5 * q**2 * eps)
            self._cache[eps] = (gamma, dW)
        return self._cache[eps]

    def rho(self, eps: float, y: float, z: float) -> float:
        """Monte Carlo estimate of rho_{t,t+eps}(-y - z.Delta_eps W_t)
        = ess sup_{(beta,q)} E[Gamma^{beta,q}(y + z.Delta_eps W_t)]."""
        gamma, dW = self._paths(eps)
        payoff = y + z * dW[None, None, :]
        values = np.mean(gamma * payoff, axis=-1)  # shape (n_beta, n_q)
        return float(np.max(values))

    def rho_closed_form(self, eps: float, y: float, z: float) -> float:
        """Exact value on the same (beta, q) grid, without Monte Carlo noise:
        E[Gamma^{beta,q}(y + z.Delta W)] = e^{-beta*eps}(y + eps*q*z) (exact,
        since Gamma^{beta,q} is the density of the measure under which
        Delta W - q*eps is a standard Brownian increment)."""
        beta = self.betas[:, None]
        q = self.qs[None, :]
        values = np.exp(-beta * eps) * (y + eps * q * z)
        return float(np.max(values))
