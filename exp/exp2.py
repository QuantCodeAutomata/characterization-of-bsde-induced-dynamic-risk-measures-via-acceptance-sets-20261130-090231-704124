"""Experiment 2: Example 5.8, stress tests with an interest-rate corridor.

Acceptability at level m is m + E[Gamma^{beta,q}_{s,t} X | F_s] >= 0 for every
scenario (beta, q) with beta in [r, R] and |q| <= kappa (Section 5.5, just
above Example 5.8). The induced capital requirement is the worst-case expected
discounted loss

    rho_{s,t}(X) = ess sup_{(beta,q) in S} E[-Gamma^{beta,q}_{s,t} X | F_s],

and its BSDE driver is g(t,y,z) = max_{beta in [r,R], |q|<=kappa} {-beta*y + q*z}
= R*y^- - r*y^+ + kappa|z| (formula (5.10), Example 5.8).

This script (i) recovers the driver numerically via the representation
formula (3.5) and compares it with (5.10), (ii) checks the structural
properties Example 5.8 attributes to this driver -- convexity in (y,z),
the monetary property iff r = R, and cash-subadditivity (nonincreasing in y)
iff r >= 0 -- and (iii) corroborates the scalar building block rho(eps,y,z)
against its closed form, which is the quantitative content behind the
set-theoretic axioms (S_nor), (S_loc), (S_lrc), (S_dec), (S_Lip) of Section
5.5: those are proved analytically in the paper from the tower property and
linearity of Gamma^{beta,q}, and are not re-derived here from raw simulated
paths (see results/RESULTS.md).

Run: python -m exp.exp2
"""

from __future__ import annotations

import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.driver_recovery import recover_driver
from src.drivers import corridor_driver_scalar
from src.scenario_risk_measure import ScenarioRiskMeasure

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def _recover_on_grid(measure: ScenarioRiskMeasure) -> pd.DataFrame:
    eps_values = config.HORIZON_T * 2.0 ** (-config.EXP2_EPS_EXPONENTS.astype(float))
    rows = []
    for t in config.EXP2_T_EVAL:
        for y in config.EXP2_Y_GRID:
            for z in config.EXP2_Z_GRID:
                result = recover_driver(
                    lambda t_, eps_, y_, z_: measure.rho(eps_, y_, z_),
                    t, y, z, eps_values, degree=1,
                )
                g_true = corridor_driver_scalar(config.EXP2_RATE_r, config.EXP2_RATE_R, config.EXP2_KAPPA, y, z)
                rows.append({"t": t, "y": y, "z": z, "g_hat": result.g_hat, "g_analytical": g_true,
                             "abs_error": abs(result.g_hat - g_true)})
    return pd.DataFrame(rows)


def _check_axioms_S_nor(measure: ScenarioRiskMeasure) -> dict:
    """(S_nor): 0 in A^m iff m >= 0, i.e. rho(0) = 0 so that the acceptance
    condition m + E[Gamma*0|F_s] >= 0 reduces to m >= 0."""
    rho_zero = measure.rho_closed_form(eps=1e-3, y=0.0, z=0.0)
    return {"rho_of_zero_position": rho_zero, "S_nor_holds": bool(abs(rho_zero) < 1e-10)}


def _check_convexity(df: pd.DataFrame) -> float:
    """Midpoint convexity of g_hat in z at fixed (t, y): fraction of violated
    checks among adjacent triples on the z-grid (Example 5.8: g is convex)."""
    violations, checks = 0, 0
    for t in config.EXP2_T_EVAL:
        for y in config.EXP2_Y_GRID:
            sub = df[(df.t == t) & (df.y == y)].sort_values("z")
            z_vals, g_vals = sub["z"].values, sub["g_hat"].values
            for i in range(1, len(z_vals) - 1):
                lam = (z_vals[i + 1] - z_vals[i]) / (z_vals[i + 1] - z_vals[i - 1])
                bound = lam * g_vals[i - 1] + (1 - lam) * g_vals[i + 1]
                checks += 1
                if g_vals[i] > bound + 0.15:
                    violations += 1
    return violations / max(checks, 1)


def _check_monetary_property(r: float, R: float, kappa: float, seed: int) -> float:
    """g is monetary (independent of y) iff r = R (Example 5.8): with r = R,
    the recovered driver should not vary across the y-grid at fixed (t, z)."""
    measure = ScenarioRiskMeasure(r, R, kappa, config.EXP2_N_PATHS,
                                   config.EXP2_BETA_GRID_SIZE, config.EXP2_Q_GRID_SIZE, seed)
    eps_values = config.HORIZON_T * 2.0 ** (-config.EXP2_EPS_EXPONENTS.astype(float))
    vals = []
    for y in config.EXP2_Y_GRID:
        result = recover_driver(lambda t_, eps_, y_, z_: measure.rho(eps_, y_, z_),
                                 0.5, y, 0.4, eps_values, degree=1)
        vals.append(result.g_hat)
    return float(np.std(vals))


def _check_cash_subadditivity(r: float, R: float, kappa: float, seed: int) -> bool:
    """Cash-subadditivity (g nonincreasing in y) holds iff r >= 0 (Example
    5.8): check that g_hat(y) is nonincreasing (up to Monte Carlo tolerance)
    across an increasing y-grid at fixed (t, z)."""
    measure = ScenarioRiskMeasure(r, R, kappa, config.EXP2_N_PATHS,
                                   config.EXP2_BETA_GRID_SIZE, config.EXP2_Q_GRID_SIZE, seed)
    eps_values = config.HORIZON_T * 2.0 ** (-config.EXP2_EPS_EXPONENTS.astype(float))
    y_grid = np.linspace(-1.0, 1.0, 9)
    vals = [recover_driver(lambda t_, eps_, y_, z_: measure.rho(eps_, y_, z_), 0.5, y, 0.4,
                            eps_values, degree=1).g_hat for y in y_grid]
    diffs = np.diff(vals)
    return bool(np.all(diffs <= 0.05))


def run(full: bool = False) -> dict:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    measure = ScenarioRiskMeasure(
        config.EXP2_RATE_r, config.EXP2_RATE_R, config.EXP2_KAPPA, config.EXP2_N_PATHS,
        config.EXP2_BETA_GRID_SIZE, config.EXP2_Q_GRID_SIZE, config.RANDOM_SEED,
    )
    df = _recover_on_grid(measure)
    df.to_csv(os.path.join(RESULTS_DIR, "exp2_driver_recovery_grid.csv"), index=False)

    s_nor = _check_axioms_S_nor(measure)
    convexity_violation_rate = _check_convexity(df)
    monetary_gap_r_eq_R = _check_monetary_property(0.03, 0.03, config.EXP2_KAPPA, config.RANDOM_SEED + 1)
    cash_subadditive_r_pos = _check_cash_subadditivity(config.EXP2_RATE_r, config.EXP2_RATE_R, config.EXP2_KAPPA,
                                                         config.RANDOM_SEED + 2)
    cash_subadditive_r_neg = _check_cash_subadditivity(-0.02, config.EXP2_RATE_R, config.EXP2_KAPPA,
                                                         config.RANDOM_SEED + 3)

    summary = pd.DataFrame([{
        "mean_abs_error": df["abs_error"].mean(),
        "max_abs_error": df["abs_error"].max(),
        "S_nor_holds": s_nor["S_nor_holds"],
        "rho_of_zero_position": s_nor["rho_of_zero_position"],
        "convexity_violation_rate": convexity_violation_rate,
        "monetary_gap_when_r_eq_R": monetary_gap_r_eq_R,
        "cash_subadditive_holds_r_ge_0": cash_subadditive_r_pos,
        "cash_subadditive_holds_r_lt_0": cash_subadditive_r_neg,
    }])
    summary.to_csv(os.path.join(RESULTS_DIR, "exp2_summary.csv"), index=False)

    t_mid, y_mid = config.EXP2_T_EVAL[1], 0.0
    sub = df[(df.t == t_mid) & (df.y == y_mid)].sort_values("z")
    z_grid = np.array(sorted(config.EXP2_Z_GRID))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(sub["z"], sub["g_hat"], "o-", label="recovered $\\hat g(t,y,z)$")
    ax.plot(z_grid, [corridor_driver_scalar(config.EXP2_RATE_r, config.EXP2_RATE_R, config.EXP2_KAPPA, y_mid, z)
                     for z in z_grid], "--", label="analytical $Ry^- - ry^+ + \\kappa|z|$")
    ax.set_xlabel("z"); ax.set_ylabel("g(t, y, z)")
    ax.set_title(f"Exp. 2: interest-rate corridor driver at t={t_mid}, y={y_mid}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp2_driver_recovery.png"), dpi=150)
    plt.close(fig)

    print(summary.to_string(index=False))
    return {"grid": df, "summary": summary}


if __name__ == "__main__":
    import sys

    run(full="--full" in sys.argv)
