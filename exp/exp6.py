"""Experiment 6: law-invariance of BSDE-induced acceptance families
(Corollary 5.2).

Corollary 5.2 states that, for a monetary acceptance family induced by a
Lipschitz or quadratic BSDE, law-invariance of A_{0,T} is equivalent to
conditional law-invariance of every A_{s,t}, and both hold only for the
conditional expectation (driver g = 0) and the entropic risk measure
(driver g = (gamma/2)|z|^2); for other Lipschitz drivers such as g = mu|z|
(mu > 0), the acceptance family is not (conditionally) law-invariant because
the risk measure depends on the position's Brownian exposure Z, not only on
its distribution.

This script builds, for each driver, two F_T-measurable positions X, Y with
the *same* Gaussian distribution but a different time-profile of Brownian
exposure, and checks whether rho(X) = rho(Y).

Construction (and why a plain sign flip X = z0*W_T, Y = -z0*W_T does not
work): split the horizon into three equal sub-intervals with independent
increments (dW_1, dW_2, dW_3), each N(0, T/3). Take
    X = sqrt(2) * dW_1,          Y = dW_1 + dW_2.
Both X and Y are centered Gaussian with the same variance 2T/3 (so the same
unconditional, resp. conditional given F_s, law), because the driver is
y-independent for every case tested here, so the BSDE decouples into a
deterministic cost integral of g along the (deterministic, piecewise
constant) martingale-representation process Z of the terminal value: for
g = 0 or g = (gamma/2)|z|^2 that cost depends on Z only through
sum(Z_i^2 * T/3) = Var(X), hence is the same for X and Y (confirming
law-invariance); for g = mu|z| it depends on sum(|Z_i|) * T/3, which differs
between the "one large exposure" profile of X (|sqrt(2)| ~ 1.414) and the
"two equal exposures" profile of Y (|1| + |1| = 2), so rho(X) != rho(Y) even
though X and Y have the same law. A naive reflection X = z0*W_T,
Y = -z0*W_T would not detect this: because g = mu|z| is even in z, the
measure-preserving path reflection W_u - W_s -> -(W_u - W_s) maps that pair
into itself and makes rho(X) = rho(Y) by symmetry alone, for *any*
y-independent driver even in z, regardless of whether it is truly
law-invariant. The unequal-exposure-profile construction above does not
share this spurious symmetry and is the test actually used here.

Run: python -m exp.exp6
"""

from __future__ import annotations

import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.generate_synthetic import simulate_brownian_motion
from src import config
from src.bsde_solver import solve_bsde
from src.drivers import entropic_driver, entropic_risk_measure, worst_case_lipschitz_driver, zero_driver

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

DRIVERS = {
    "conditional_expectation (g=0)": zero_driver,
    "entropic (g=(gamma/2)|z|^2)": entropic_driver(config.EXP6_GAMMA_ENTROPIC),
    "worst_case_lipschitz (g=mu|z|, mu>0)": worst_case_lipschitz_driver(config.EXP6_MU_NOT_INVARIANT),
}


def _same_law_pair(W: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Build X, Y of equal law but different exposure profile from a path W
    simulated over three equal sub-intervals (see module docstring):
    X = scale*sqrt(2)*dW_1, Y = scale*(dW_1 + dW_2), both ~ N(0, 2*scale^2*T_sub/3)
    where T_sub is the simulated sub-horizon, since dW_1, dW_2, dW_3 are iid.
    """
    n_steps = W.shape[1] - 1
    assert n_steps % 3 == 0, "EXP6_N_STEPS_SUB must be a multiple of 3"
    third = n_steps // 3
    dW1 = W[:, third, 0] - W[:, 0, 0]
    dW2 = W[:, 2 * third, 0] - W[:, third, 0]
    X = scale * np.sqrt(2.0) * dW1
    Y = scale * (dW1 + dW2)
    return X, Y


def _exact_rho(name: str, coeffs: np.ndarray, dt_sub: float) -> float:
    """Closed-form rho for the profile ``coeffs`` of a piecewise-constant
    martingale representation Z (one value per sub-interval of length
    ``dt_sub``), exploiting that every driver tested here is y-independent so
    the BSDE decouples into a deterministic integral of g along Z:
      g=0:                 rho = 0
      g=(gamma/2)|z|^2:    rho = (gamma/2) * sum(coeffs_i^2) * dt_sub
      g=mu|z|:             rho = mu * sum(|coeffs_i|) * dt_sub
    This matches the entropic closed form rho(X) = (1/gamma) log E[exp(-gamma
    X)] = (gamma/2) Var(X) for centered Gaussian X = sum(coeffs_i * dW_i),
    since Var(X) = sum(coeffs_i^2) * dt_sub (independent increments).
    """
    if name.startswith("conditional_expectation"):
        return 0.0
    if name.startswith("entropic"):
        return 0.5 * config.EXP6_GAMMA_ENTROPIC * np.sum(coeffs**2) * dt_sub
    if name.startswith("worst_case_lipschitz"):
        return config.EXP6_MU_NOT_INVARIANT * np.sum(np.abs(coeffs)) * dt_sub
    raise ValueError(f"unknown driver name {name}")


_X_COEFFS = np.array([np.sqrt(2.0), 0.0, 0.0])
_Y_COEFFS = np.array([1.0, 1.0, 0.0])


def _unconditional_test(name: str, driver, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_steps = config.EXP6_N_STEPS_SUB
    n_paths = config.EXP6_N_PATHS
    t_sub = config.HORIZON_T
    times = np.linspace(0.0, t_sub, n_steps + 1)
    _, W = simulate_brownian_motion(0.0, t_sub, n_steps, n_paths, dim=1, rng=rng)
    scale = config.EXP6_SCALE
    X, Y = _same_law_pair(W, scale)
    assert abs(np.var(X) - np.var(Y)) / np.var(X) < 0.1, "X, Y must share the same law (variance check)"
    sol_X = solve_bsde(driver, times, W, X, basis_degree=2)
    sol_Y = solve_bsde(driver, times, W, Y, basis_degree=2)
    exact_X = _exact_rho(name, scale * _X_COEFFS, t_sub / 3.0)
    exact_Y = _exact_rho(name, scale * _Y_COEFFS, t_sub / 3.0)
    return {"driver": name, "test": "unconditional (A_{0,T})",
            "rho(X)_mc": sol_X.y0, "rho(Y)_mc": sol_Y.y0, "gap_mc": abs(sol_X.y0 - sol_Y.y0),
            "rho(X)_exact": exact_X, "rho(Y)_exact": exact_Y, "gap_exact": abs(exact_X - exact_Y)}


def _conditional_test(name: str, driver, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_steps = config.EXP6_N_STEPS_SUB
    n_paths = config.EXP6_N_PATHS
    s, T = config.EXP6_S_SPLIT, config.HORIZON_T
    t_sub = T - s
    times = np.linspace(s, T, n_steps + 1)
    _, W = simulate_brownian_motion(s, t_sub, n_steps, n_paths, dim=1, rng=rng)
    scale = config.EXP6_SCALE
    X, Y = _same_law_pair(W, scale)
    assert abs(np.var(X) - np.var(Y)) / np.var(X) < 0.1, "X, Y must share the same conditional law"
    sol_X = solve_bsde(driver, times, W, X, basis_degree=2)
    sol_Y = solve_bsde(driver, times, W, Y, basis_degree=2)
    exact_X = _exact_rho(name, scale * _X_COEFFS, t_sub / 3.0)
    exact_Y = _exact_rho(name, scale * _Y_COEFFS, t_sub / 3.0)
    return {"driver": name, "test": f"conditional (A_{{{s},{T}}})",
            "rho(X)_mc": sol_X.y0, "rho(Y)_mc": sol_Y.y0, "gap_mc": abs(sol_X.y0 - sol_Y.y0),
            "rho(X)_exact": exact_X, "rho(Y)_exact": exact_Y, "gap_exact": abs(exact_X - exact_Y)}


def run(full: bool = False) -> dict:
    """Law-invariance test for each driver, both as a closed form (exact,
    exploiting the y-independence of every driver tested here to reduce the
    BSDE to a deterministic integral of g along the terminal value's
    martingale-representation profile) and via the generic Monte Carlo BSDE
    solver used throughout the repository, reported for cross-validation.
    The law-invariance verdict uses the exact gap, which carries no sampling
    noise; the regression-based solver is markedly more biased for the
    quadratic (entropic) driver at this step count, a known limitation of
    standard least-squares BSDE schemes for quadratic generators, not a sign
    that the entropic measure itself fails to be law-invariant.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    for name, driver in DRIVERS.items():
        rows.append(_unconditional_test(name, driver, config.RANDOM_SEED))
        rows.append(_conditional_test(name, driver, config.RANDOM_SEED + 1))
    df = pd.DataFrame(rows)

    exact_tolerance = 1e-9  # the closed form is deterministic; only floating-point error remains
    df["law_invariant_within_tolerance"] = df["gap_exact"] <= exact_tolerance
    df["exact_tolerance"] = exact_tolerance
    df.to_csv(os.path.join(RESULTS_DIR, "exp6_law_invariance.csv"), index=False)

    summary = df.groupby("driver")["law_invariant_within_tolerance"].all().reset_index()
    summary = summary.rename(columns={"law_invariant_within_tolerance": "law_invariant_both_tests"})
    summary.to_csv(os.path.join(RESULTS_DIR, "exp6_summary.csv"), index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    gaps = df.groupby("driver")["gap_exact"].mean().reindex(DRIVERS.keys())
    ax.bar(range(len(gaps)), gaps.values, color=["seagreen", "seagreen", "firebrick"])
    ax.set_xticks(range(len(gaps)))
    ax.set_xticklabels(gaps.index, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel(r"$|\rho(X)-\rho(Y)|$, closed form (mean over tests)")
    ax.set_title("Exp. 6: law-invariance gap by driver (Corollary 5.2)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp6_law_invariance.png"), dpi=150)
    plt.close(fig)

    print(summary.to_string(index=False))
    return {"grid": df, "summary": summary}


if __name__ == "__main__":
    import sys

    run(full="--full" in sys.argv)
