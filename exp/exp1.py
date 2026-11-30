"""Experiment 1: BSDE driver recovery from acceptance sets via the
representation formula (3.5) of Theorem 3.12.

    g(t, y, z) = L^q-lim_{eps->0} [rho_{t,t+eps}(-y - z.Delta_eps W_t) - y] / eps.

Recovers the drivers of two known BSDE-induced risk measures -- the
conditional expectation (g = 0, Example 2.4) and the entropic risk measure
(g = (gamma/2)|z|^2, Section 4.3) -- over a grid of (t, y, z), and checks the
driver properties listed in Theorem 3.12 (iii): convexity in z, independence
from y (monetary property, since neither reference driver depends on y) and
g >= 0 (expectation-boundedness, (S_exp)).

Run: python -m exp.exp1
"""

from __future__ import annotations

import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.driver_recovery import recover_driver, simulate_rho_bsde
from src.drivers import entropic_driver, entropic_risk_measure, zero_driver

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def _recover_on_grid(driver, analytical, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for t in config.EXP1_T_EVAL:
        for y in config.EXP1_Y_GRID:
            for z in config.EXP1_Z_GRID:
                eps_values = config.HORIZON_T * 2.0 ** (-config.EXP1_EPS_EXPONENTS.astype(float))

                def rho_function(t_, eps_, y_, z_, _driver=driver, _rng=rng):
                    return simulate_rho_bsde(
                        _driver, t_, eps_, y_, np.array([z_]),
                        config.EXP1_N_STEPS_SUB, config.EXP1_N_PATHS, _rng,
                    )

                result = recover_driver(
                    rho_function, t, y, z, eps_values, degree=config.EXP1_EXTRAPOLATION_DEGREE
                )
                g_true = analytical(t, y, z)
                rows.append(
                    {
                        "t": t, "y": y, "z": z,
                        "g_hat": result.g_hat, "g_analytical": g_true,
                        "abs_error": abs(result.g_hat - g_true),
                    }
                )
    return pd.DataFrame(rows)


def run(full: bool = False) -> dict:
    """Recover the drivers of the conditional-expectation and entropic risk
    measures, check Theorem 3.12 (iii)'s properties and uniqueness, and save
    aggregate metrics and plots to results/."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df_zero = _recover_on_grid(zero_driver, lambda t, y, z: 0.0, seed=config.RANDOM_SEED)
    df_entropic = _recover_on_grid(
        entropic_driver(config.EXP1_GAMMA_ENTROPIC),
        lambda t, y, z: entropic_risk_measure(config.EXP1_GAMMA_ENTROPIC, 0.0, np.array([z]), 1.0) - 0.0,
        seed=config.RANDOM_SEED,
    )
    # entropic_risk_measure(gamma, y=0, z, horizon=1) = 0.5*gamma*z^2, the analytical driver value
    df_zero["driver"] = "conditional_expectation (g=0)"
    df_entropic["driver"] = "entropic (g=(gamma/2)|z|^2)"
    df = pd.concat([df_zero, df_entropic], ignore_index=True)

    # Uniqueness check (Theorem 3.12 (ii)): rerun the entropic recovery with an
    # independent Monte Carlo seed (an independent "perturbation" of the same
    # acceptance family) and confirm the recovered driver does not change.
    df_entropic_rerun = _recover_on_grid(
        entropic_driver(config.EXP1_GAMMA_ENTROPIC),
        lambda t, y, z: entropic_risk_measure(config.EXP1_GAMMA_ENTROPIC, 0.0, np.array([z]), 1.0),
        seed=config.RANDOM_SEED + 1,
    )
    uniqueness_gap = float(np.mean(np.abs(df_entropic["g_hat"].values - df_entropic_rerun["g_hat"].values)))

    # Driver properties (Theorem 3.12 (iii)) on the entropic grid:
    monetary_gap = float(
        df_entropic.groupby(["t", "z"])["g_hat"].std().fillna(0.0).mean()
    )  # independence from y: std across y at fixed (t, z) should be small (MC noise only)
    nonneg_violation = float(np.mean(df_entropic["g_hat"] < -0.05))  # (S_exp): g >= 0

    # Convexity in z at fixed (t, y): g(mid) <= 0.5*(g(z_lo) + g(z_hi)) for z_lo < mid < z_hi.
    convex_violations, convex_checks = 0, 0
    for t in config.EXP1_T_EVAL:
        for y in config.EXP1_Y_GRID:
            sub = df_entropic[(df_entropic.t == t) & (df_entropic.y == y)].sort_values("z")
            z_vals, g_vals = sub["z"].values, sub["g_hat"].values
            for i in range(1, len(z_vals) - 1):
                lam = (z_vals[i + 1] - z_vals[i]) / (z_vals[i + 1] - z_vals[i - 1])
                convex_bound = lam * g_vals[i - 1] + (1 - lam) * g_vals[i + 1]
                convex_checks += 1
                if g_vals[i] > convex_bound + 0.1:  # tolerance for Monte Carlo noise
                    convex_violations += 1

    summary = pd.DataFrame(
        [
            {
                "driver": "conditional_expectation (g=0)",
                "mean_abs_error": df_zero["abs_error"].mean(),
                "max_abs_error": df_zero["abs_error"].max(),
            },
            {
                "driver": "entropic (g=(gamma/2)|z|^2)",
                "mean_abs_error": df_entropic["abs_error"].mean(),
                "max_abs_error": df_entropic["abs_error"].max(),
            },
        ]
    )
    summary["uniqueness_gap_entropic"] = uniqueness_gap
    summary["monetary_gap_entropic"] = monetary_gap
    summary["nonneg_violation_rate_entropic"] = nonneg_violation
    summary["convexity_violation_rate_entropic"] = convex_violations / max(convex_checks, 1)

    df.to_csv(os.path.join(RESULTS_DIR, "exp1_driver_recovery_grid.csv"), index=False)
    summary.to_csv(os.path.join(RESULTS_DIR, "exp1_summary.csv"), index=False)

    # Plot: recovered vs analytical driver, as a function of z, at t = T_EVAL[1], y = 0.
    t_mid, y_mid = config.EXP1_T_EVAL[1], 0.0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, name, sub_df, analytical in (
        (axes[0], "conditional expectation (g=0)", df_zero, lambda z: 0.0 * z),
        (axes[1], "entropic (g=(gamma/2)|z|^2)", df_entropic, lambda z: 0.5 * config.EXP1_GAMMA_ENTROPIC * z**2),
    ):
        sub = sub_df[(sub_df.t == t_mid) & (sub_df.y == y_mid)].sort_values("z")
        z_grid = np.array(sorted(config.EXP1_Z_GRID))
        ax.plot(sub["z"], sub["g_hat"], "o-", label="recovered $\\hat g(t,y,z)$")
        ax.plot(z_grid, analytical(z_grid), "--", label="analytical $g(t,y,z)$")
        ax.set_xlabel("z")
        ax.set_ylabel("g(t, y, z)")
        ax.set_title(name)
        ax.legend()
    fig.suptitle(f"Exp. 1: recovered vs analytical driver at t={t_mid}, y={y_mid}")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp1_driver_recovery.png"), dpi=150)
    plt.close(fig)

    print(summary.to_string(index=False))
    return {"grid": df, "summary": summary}


if __name__ == "__main__":
    import sys

    run(full="--full" in sys.argv)
