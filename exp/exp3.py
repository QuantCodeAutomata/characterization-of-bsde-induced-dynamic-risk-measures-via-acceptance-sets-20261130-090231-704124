"""Experiment 3: Example 5.9, capital requirements relative to approved
benchmarks.

A position is acceptable if, up to an error acceptable for the reference
risk measure rho^mu (driver g^mu(z) = mu|z|), its P&L can be replicated by a
switching strategy among benchmarks G^0 = 0, G^1, ..., G^n (Itô processes
with drifts a^i >= 0 and volatilities b^i). The induced capital requirement
rho^A_{s,t}(X) = ess inf_{H in H_{s,t}} rho^mu_{s,t}(X - H) is BSDE-induced
with driver (formula (5.11), Appendix C)

    g(u, z) = min_{0<=i<=n} { a^i_u + mu|z + b^i_u| }.

This script recovers g via the representation formula (4.6)/(3.5) applied to
the infimum over the benchmarks' component drivers g_i(u,z) = a^i + mu|z+b^i|
(the shift argument of Appendix C: ess inf_i rho^{g_i}), compares it with the
analytical formula, demonstrates that g is generally not convex (the
pointwise minimum of convex functions need not be convex), checks the
martingale-benchmark special case g = mu*dist(z, {-b^i}), and computes the
resilience rate -E[g(t,Y_t,Z_t)] <= 0 (every position is resilient, since
a^i >= 0 and mu|.| >= 0 give g >= 0, i.e. (S_exp) holds).

Run: python -m exp.exp3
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
from src.driver_recovery import recover_driver, simulate_rho_bsde
from src.drivers import benchmark_component_driver, benchmark_switching_driver_vectorized
from src.resilience import resilience_rate

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def _analytical_driver(a: tuple, b: tuple, mu: float, z: float) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.min(a + mu * np.abs(z + b)))


def _rho_infimum(t: float, eps: float, y: float, z: float, drifts, vols, mu, n_paths, rng) -> float:
    """rho^A_{t,t+eps}(-y - z.Delta_eps W_t) = min_i rho^{g_i}_{t,t+eps}(-y - z.Delta_eps W_t),
    the infimum over benchmarks of the reference BSDE evaluated on the same
    perturbation (Appendix C's shift argument applied directly via the
    representation formula)."""
    values = [
        simulate_rho_bsde(benchmark_component_driver(a_i, b_i, mu), t, eps, y, np.array([z]),
                           config.EXP1_N_STEPS_SUB, n_paths, rng)
        for a_i, b_i in zip(drifts, vols)
    ]
    return float(min(values))


def _recover_on_grid(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    eps_values = config.HORIZON_T * 2.0 ** (-config.EXP3_EPS_EXPONENTS.astype(float))
    rows = []
    for t in config.EXP3_T_EVAL:
        for z in config.EXP3_Z_GRID:
            result = recover_driver(
                lambda t_, eps_, y_, z_: _rho_infimum(
                    t_, eps_, y_, z_, config.EXP3_BENCHMARK_DRIFTS, config.EXP3_BENCHMARK_VOLS,
                    config.EXP3_MU, config.EXP3_N_PATHS, rng,
                ),
                t, 0.0, z, eps_values, degree=1,
            )
            g_true = _analytical_driver(config.EXP3_BENCHMARK_DRIFTS, config.EXP3_BENCHMARK_VOLS, config.EXP3_MU, z)
            rows.append({"t": t, "z": z, "g_hat": result.g_hat, "g_analytical": g_true,
                         "abs_error": abs(result.g_hat - g_true)})
    return pd.DataFrame(rows)


def _check_nonconvexity(df: pd.DataFrame) -> dict:
    """Find a midpoint-convexity violation of g_hat in z (Example 5.9: the
    pointwise minimum of the benchmarks' component drivers is generally not
    convex)."""
    t0 = config.EXP3_T_EVAL[0]
    sub = df[df.t == t0].sort_values("z")
    z_vals, g_vals = sub["z"].values, sub["g_hat"].values
    worst_gap, worst_z = -np.inf, None
    for i in range(1, len(z_vals) - 1):
        lam = (z_vals[i + 1] - z_vals[i]) / (z_vals[i + 1] - z_vals[i - 1])
        bound = lam * g_vals[i - 1] + (1 - lam) * g_vals[i + 1]
        gap = g_vals[i] - bound
        if gap > worst_gap:
            worst_gap, worst_z = gap, z_vals[i]
    return {"max_convexity_violation": float(worst_gap), "z_at_violation": float(worst_z),
            "is_nonconvex": bool(worst_gap > 0.02)}


def _check_martingale_case() -> dict:
    """When all drifts are zero, g(u,z) = mu*dist(z, {-b^0,...,-b^n}); in
    particular g = 0 when z replicates a benchmark's volatility exactly, i.e.
    replicating a benchmark is free (Example 5.9)."""
    zero_drifts = (0.0,) * len(config.EXP3_BENCHMARK_VOLS)
    z_at_benchmark = -config.EXP3_BENCHMARK_VOLS[1]
    g_at_benchmark = _analytical_driver(zero_drifts, config.EXP3_BENCHMARK_VOLS, config.EXP3_MU, z_at_benchmark)
    dist_formula = config.EXP3_MU * min(abs(z_at_benchmark - (-b)) for b in config.EXP3_BENCHMARK_VOLS)
    return {"g_at_replicated_benchmark": g_at_benchmark, "distance_formula_value": dist_formula,
            "replication_is_free": bool(abs(g_at_benchmark) < 1e-10)}


def _resilience_summary() -> pd.DataFrame:
    driver = benchmark_switching_driver_vectorized(config.EXP3_BENCHMARK_DRIFTS, config.EXP3_BENCHMARK_VOLS,
                                                    config.EXP3_MU)
    rng = np.random.default_rng(config.RANDOM_SEED + 7)
    times, W = simulate_brownian_motion(0.0, config.HORIZON_T, config.EXP5_N_STEPS, config.EXP3_N_PATHS,
                                         dim=1, rng=rng)
    terminal_value = config.EXP5_TERMINAL_Z0 * W[:, -1, 0]
    rows = []
    for t_target in config.EXP3_T_EVAL:
        t_index = int(round(t_target / config.HORIZON_T * config.EXP5_N_STEPS))
        eps_steps = tuple(k for k in (1, 2, 4, 8) if t_index + k <= config.EXP5_N_STEPS)
        res = resilience_rate(driver, times, W, terminal_value, t_index, eps_steps)
        rows.append({"t": times[t_index], "direct_rate": res.direct_rate,
                     "fd_rate_smallest_eps": res.finite_difference_rate[0], "resilient": res.direct_rate <= 1e-6})
    return pd.DataFrame(rows)


def run(full: bool = False) -> dict:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = _recover_on_grid(config.RANDOM_SEED)
    df.to_csv(os.path.join(RESULTS_DIR, "exp3_driver_recovery_grid.csv"), index=False)

    nonconvexity = _check_nonconvexity(df)
    martingale_case = _check_martingale_case()
    resilience_df = _resilience_summary()
    resilience_df.to_csv(os.path.join(RESULTS_DIR, "exp3_resilience.csv"), index=False)

    summary = pd.DataFrame([{
        "mean_abs_error": df["abs_error"].mean(),
        "max_abs_error": df["abs_error"].max(),
        "max_convexity_violation": nonconvexity["max_convexity_violation"],
        "is_nonconvex": nonconvexity["is_nonconvex"],
        "replication_is_free_martingale_case": martingale_case["replication_is_free"],
        "all_resilient": bool(resilience_df["direct_rate"].le(1e-6).all()),
    }])
    summary.to_csv(os.path.join(RESULTS_DIR, "exp3_summary.csv"), index=False)

    z_grid = np.array(sorted(config.EXP3_Z_GRID))
    t0 = config.EXP3_T_EVAL[0]
    sub = df[df.t == t0].sort_values("z")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(sub["z"], sub["g_hat"], "o-", label="recovered $\\hat g(u,z)$")
    ax.plot(z_grid, [_analytical_driver(config.EXP3_BENCHMARK_DRIFTS, config.EXP3_BENCHMARK_VOLS, config.EXP3_MU, z)
                     for z in z_grid], "--", label="analytical $\\min_i\\{a^i+\\mu|z+b^i|\\}$")
    ax.set_xlabel("z"); ax.set_ylabel("g(u, z)")
    ax.set_title(f"Exp. 3: benchmark-switching driver at u={t0} (non-convex)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp3_driver_recovery.png"), dpi=150)
    plt.close(fig)

    print(summary.to_string(index=False))
    return {"grid": df, "summary": summary, "resilience": resilience_df}


if __name__ == "__main__":
    import sys

    run(full="--full" in sys.argv)
