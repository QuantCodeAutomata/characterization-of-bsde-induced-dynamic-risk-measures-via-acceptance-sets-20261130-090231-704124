"""Standard BSDE drivers and, where available, their closed-form risk
measures, used as reference cases across the experiments.

Custom implementation (paper Sections 3.2, 4.2, 4.3 and Examples); no
quantitative-finance library implements these driver-specific closed forms.
"""

from __future__ import annotations

import numpy as np


def zero_driver(t: float, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """g = 0: the BSDE-induced risk measure is the discounted conditional
    expectation rho_{s,t}(X) = E[-X | F_s] (paper, Example 2.4 / Section 2.4)."""
    return np.zeros_like(y)


def entropic_driver(gamma: float):
    """g(t, y, z) = (gamma/2)|z|^2, the entropic-risk-measure driver
    (Section 4.3; also used in Example 5.8's discussion and Corollary 5.2)."""

    def driver(t: float, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return 0.5 * gamma * np.sum(z**2, axis=-1)

    return driver


def entropic_risk_measure(gamma: float, y: float, z: np.ndarray, horizon: float) -> float:
    """Closed-form rho^gamma_{t,t+horizon}(-y - z.Delta_eps W_t) for the
    entropic driver, used only to validate the Monte Carlo BSDE solver:
    rho_{s,t}^gamma(X) = (1/gamma) log E[exp(-gamma X) | F_s]. For
    X = -y - z.Delta W with Delta W ~ N(0, horizon*I),
    rho = y + (gamma/2)|z|^2 * horizon (exact, not an approximation)."""
    return float(y + 0.5 * gamma * np.sum(np.asarray(z) ** 2) * horizon)


def worst_case_lipschitz_driver(mu: float):
    """g(t, y, z) = mu|z|: the driver of the model-uncertainty risk measure
    rho^mu_{s,t}(X) = ess sup_{|q|<=mu} E^Q[-X|F_s] (Section 3.2/Example 5.8
    with r = R = 0, kappa = mu)."""

    def driver(t: float, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return mu * np.sqrt(np.sum(z**2, axis=-1))

    return driver


def corridor_driver(r: float, R: float, kappa: float):
    """g(t, y, z) = R y^- - r y^+ + kappa|z| of Example 5.8, formula (5.10),
    with the standard convention y^+ = max(y, 0), y^- = max(-y, 0). Confirmed
    against the paper's equivalent form g = max{-beta*y + q.z : beta in
    [r,R], |q|<=kappa}: for y>0 the maximizing beta is r (g = -r*y), and for
    y<0 it is R (g = R*(-y)), so capital in surplus (y>0) accrues at the
    deposit rate r and a shortfall (y<0) is charged at the borrowing rate R
    (paper, Section 5.5, Example 5.8, just below formula (5.10))."""

    def driver(t: float, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        y_plus = np.maximum(y, 0.0)
        y_minus = np.maximum(-y, 0.0)
        return R * y_minus - r * y_plus + kappa * np.sqrt(np.sum(z**2, axis=-1))

    return driver


def corridor_driver_scalar(r: float, R: float, kappa: float, y: float, z: float) -> float:
    """Scalar evaluation of the Example 5.8 driver, g(t,y,z) = Ry^- - ry^+ + kappa|z|,
    with y^+ = max(y, 0), y^- = max(-y, 0) (see :func:`corridor_driver`)."""
    y_plus = max(y, 0.0)
    y_minus = max(-y, 0.0)
    return R * y_minus - r * y_plus + kappa * abs(z)


def benchmark_switching_driver(drifts: tuple, vols: tuple, mu: float):
    """g(u, z) = min_i {a^i + mu|z + b^i|} of Example 5.9, formula (5.11)."""
    a = np.asarray(drifts)
    b = np.asarray(vols)

    def driver(u: float, z: float) -> float:
        return float(np.min(a + mu * np.abs(z + b)))

    return driver


def benchmark_switching_driver_vectorized(drifts: tuple, vols: tuple, mu: float):
    """Vectorized g(t, y, z) = min_i {a^i + mu|z + b^i|} (Example 5.9, formula
    (5.11)), for use with :func:`src.bsde_solver.solve_bsde` and
    :func:`src.resilience.resilience_rate`. The driver is monetary (does not
    depend on y); z has shape (n_paths, 1)."""
    a = np.asarray(drifts, dtype=float)
    b = np.asarray(vols, dtype=float)

    def driver(t: float, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        z1 = z[..., 0]
        candidates = a[:, None] + mu * np.abs(z1[None, :] + b[:, None])
        return np.min(candidates, axis=0)

    return driver


def benchmark_component_driver(drift: float, vol: float, mu: float):
    """g_i(t, y, z) = a^i + mu|z + b^i|, a single benchmark's component driver
    used to recover g(u,z) = min_i g_i(u,z) via the representation formula
    (Example 5.9, Appendix C)."""

    def driver(t: float, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return drift + mu * np.sqrt(np.sum((z + vol) ** 2, axis=-1))

    return driver
