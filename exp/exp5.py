"""Experiment 5: resilience rate of BSDE-induced dynamic risk measures
(Section 5.2).

The resilience rate

    r_dot_t(X) = lim_{eps->0} (1/eps) E[rho_{t+eps,T}(X) - rho_{t,T}(X)]
               = -E[g(t, Y_t, Z_t)]   for a.e. t,

where (Y, Z) solves the BSDE with parameters (g, T, X), is computed for four
drivers: g = 0 (conditional expectation), g = (gamma/2)|z|^2 (entropic,
Section 4.3), g = mu|z| (worst-case Lipschitz, Section 3.2), and g(u,z) =
min_i{a^i+mu|z+b^i|} (Example 5.9's benchmark-switching driver). All four
satisfy g >= 0, i.e. (S_exp), so every position should be resilient or
resilience-neutral (r_dot_t(X) <= 0).

For each driver and evaluation time t, this script compares the
finite-difference estimator E[Y_{t+eps}-Y_t]/eps (extrapolated to eps -> 0)
with the closed-form -E[g(t,Y_t,Z_t)], and reports the sign of both.

Run: python -m exp.exp5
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
from src.drivers import benchmark_switching_driver_vectorized, entropic_driver, worst_case_lipschitz_driver, zero_driver
from src.resilience import resilience_rate

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

DRIVERS = {
    "conditional_expectation (g=0)": zero_driver,
    "entropic (g=(gamma/2)|z|^2)": entropic_driver(config.EXP5_GAMMA_ENTROPIC),
    "worst_case_lipschitz (g=mu|z|)": worst_case_lipschitz_driver(config.EXP5_MU_WORST_CASE),
    "benchmark_switching (g=min_i{a^i+mu|z+b^i|})": benchmark_switching_driver_vectorized(
        config.EXP3_BENCHMARK_DRIFTS, config.EXP3_BENCHMARK_VOLS, config.EXP3_MU
    ),
}


def _extrapolate_fd_rate(eps_values: np.ndarray, fd_rate: np.ndarray) -> float:
    """Linear extrapolation of the finite-difference rate to eps = 0 in
    sqrt(eps), matching the O(sqrt(eps)) leading-order discretization error
    used throughout (src.driver_recovery)."""
    x = np.sqrt(eps_values)
    coeffs = np.polyfit(x, fd_rate, deg=1)
    return float(coeffs[-1])


def run(full: bool = False) -> dict:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    for name, driver in DRIVERS.items():
        rng = np.random.default_rng(config.RANDOM_SEED)
        times, W = simulate_brownian_motion(0.0, config.HORIZON_T, config.EXP5_N_STEPS, config.EXP5_N_PATHS,
                                             dim=1, rng=rng)
        terminal_value = config.EXP5_TERMINAL_Z0 * W[:, -1, 0]
        for t_target in config.EXP5_T_EVAL:
            t_index = int(round(t_target / config.HORIZON_T * config.EXP5_N_STEPS))
            eps_steps = tuple(k for k in (2 ** p for p in config.EXP5_EPS_EXPONENTS)
                               if t_index + k <= config.EXP5_N_STEPS)
            res = resilience_rate(driver, times, W, terminal_value, t_index, eps_steps)
            fd_extrapolated = _extrapolate_fd_rate(res.eps_values, res.finite_difference_rate)
            rows.append({
                "driver": name, "t": times[t_index],
                "direct_rate": res.direct_rate,
                "fd_rate_extrapolated": fd_extrapolated,
                "abs_gap": abs(res.direct_rate - fd_extrapolated),
                "resilient_or_neutral": bool(res.direct_rate <= 1e-3),
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "exp5_resilience_grid.csv"), index=False)

    summary = df.groupby("driver").agg(
        mean_direct_rate=("direct_rate", "mean"),
        mean_abs_gap_fd_vs_direct=("abs_gap", "mean"),
        all_resilient_or_neutral=("resilient_or_neutral", "all"),
    ).reset_index()
    summary.to_csv(os.path.join(RESULTS_DIR, "exp5_summary.csv"), index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in DRIVERS:
        sub = df[df.driver == name].sort_values("t")
        ax.plot(sub["t"], sub["direct_rate"], "o-", label=name)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("t"); ax.set_ylabel(r"resilience rate $\dot r_t(X)$")
    ax.set_title("Exp. 5: resilience rate $-E[g(t,Y_t,Z_t)]$ across drivers")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp5_resilience.png"), dpi=150)
    plt.close(fig)

    print(summary.to_string(index=False))
    return {"grid": df, "summary": summary}


if __name__ == "__main__":
    import sys

    run(full="--full" in sys.argv)
