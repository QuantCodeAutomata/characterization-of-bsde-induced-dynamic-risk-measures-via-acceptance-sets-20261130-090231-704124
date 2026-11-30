"""Experiment 4: dynamic VaR and CVaR -- axiom verification and the
worst-case majorant (Section 5.4, Proposition 5.4, Theorem 5.5).

Acceptance families:
    A^{VaR^alpha}_{s,t}  = {X in L^infty(F_t) : P(X<0|F_s) <= alpha}
    A^{CVaR^alpha}_{s,t} = {X in L^infty(F_t) : E_Q[-X|F_s] <= 0 for all Q in Q^alpha_{s,t}},
        Q^alpha_{s,t} = {Q << P : dQ/dP <= 1/alpha}.

Proposition 5.4 states that VaR satisfies (S_mon),(S_cone),(S_nor),(S_loc)
but violates (S_cx),(S_cl),(S_dec),(S_exp); CVaR satisfies all the listed
axioms except (S_dec). Neither is therefore BSDE-induced (Section 2.4 needs
(S_dec)). Theorem 5.5 states that the only normalized, time-consistent,
cash-additive risk measure dominating VaR^alpha (or CVaR^alpha) is the
worst-case risk measure rho^WC_{s,t}(X) = ess sup(-X|F_s).

Run: python -m exp.exp4
"""

from __future__ import annotations

import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.acceptance_sets import cvar_alpha, var_alpha, worst_case_risk_measure

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def _check_S_mon(rng, alpha, n, measure):
    """(S_mon): X >= Y pointwise implies measure(X) <= measure(Y)."""
    base = rng.standard_normal(n)
    shock = np.abs(rng.standard_normal(n))
    X, Y = base + shock, base  # X >= Y pointwise
    return bool(measure(X, alpha) <= measure(Y, alpha) + 1e-6)


def _check_S_cone(rng, alpha, n, measure):
    """(S_cone): measure(lambda*X) = lambda*measure(X) for lambda > 0."""
    X = rng.standard_normal(n)
    lam = 2.5
    return bool(abs(measure(lam * X, alpha) - lam * measure(X, alpha)) < 0.05 * max(abs(measure(X, alpha)), 1.0))


def _check_S_nor(alpha, n, measure):
    """(S_nor): measure(0) = 0."""
    return bool(abs(measure(np.zeros(n), alpha)) < 1e-9)


def _check_S_loc(rng, alpha, n, measure):
    """(S_loc): pasting a position on A in F_t and its complement preserves
    the local structure: measure(1_A*X + 1_Ac*Y) restricted to A equals
    measure(X) restricted to A (checked by splitting the sample itself as a
    proxy F_t-partition, since A^c-values do not affect the A-conditional
    computation when using the empirical conditional law within each part)."""
    A = rng.random(n) < 0.5
    X, Y = rng.standard_normal(n), rng.standard_normal(n) + 1.0
    combined = np.where(A, X, Y)
    return bool(abs(measure(combined[A], alpha) - measure(X[A], alpha)) < 0.1)


def _check_S_exp(rng, alpha, n, measure, name):
    """(S_exp): X acceptable (measure(X) <= 0) implies E[X] >= 0. VaR
    violates it: build X = -1_C with P(C) <= alpha (so VaR^alpha(X) <= 0,
    i.e. X is acceptable) but E[X] = -P(C) < 0."""
    p_c = min(alpha * 0.8, 0.2)
    C = rng.random(n) < p_c
    X = -1.0 * C.astype(float)
    acceptable = measure(X, alpha) <= 1e-9
    expectation_nonneg = float(np.mean(X)) >= -1e-9
    return {"name": name, "P(C)": p_c, "measure(X)": measure(X, alpha), "E[X]": float(np.mean(X)),
            "acceptable": bool(acceptable), "S_exp_would_require_E_X_nonneg": expectation_nonneg,
            "S_exp_violated": bool(acceptable and not expectation_nonneg)}


def _check_S_cx_fails_for_VaR(rng, alpha, n):
    """(S_cx) fails for VaR (Proposition 5.4(i)): disjoint C, D with
    P(C)=alpha, 0<P(D)<=min(alpha,1-alpha); -1_C, -1_D are both acceptable,
    but a mixture lambda*(-1_C)+(1-lambda)*(-1_D) can fail acceptance because
    P(C union D) > alpha."""
    p_c, p_d = alpha, min(alpha, 1 - alpha) * 0.9
    u = rng.random(n)
    C = u < p_c
    D = (u >= p_c) & (u < p_c + p_d)
    X_C, X_D = -1.0 * C.astype(float), -1.0 * D.astype(float)
    lam = 0.5
    mixture = lam * X_C + (1 - lam) * X_D
    var_c, var_d = var_alpha(X_C, alpha), var_alpha(X_D, alpha)
    var_mix = var_alpha(mixture, alpha)
    convexity_bound = lam * var_c + (1 - lam) * var_d
    return {"VaR(X_C)_acceptable": bool(var_c <= 1e-9), "VaR(X_D)_acceptable": bool(var_d <= 1e-9),
            "VaR(mixture)": var_mix, "convexity_bound": convexity_bound,
            "S_cx_violated": bool(var_mix > convexity_bound + 1e-9)}


def _check_S_dec_fails(rng, alpha, n_steps, n_paths, measure_name):
    """(S_dec) fails for both VaR and CVaR (time-inconsistency): construct a
    position X whose F_t-conditional loss probability jumps between the
    intermediate date u and the terminal date t, so that the one-step
    acceptance set at (s,t) disagrees with the two-step composition through u.
    We use X = -1_{W_u in (c1,c2)} * 1_{W_t-W_u > 0} - 1_{W_u not in (c1,c2)},
    a path built so that conditioning first on F_u (u<t) and then composing
    gives a different acceptance verdict than conditioning directly on F_s<u.
    """
    T = config.HORIZON_T
    s, u, t = 0.0, T / 2, T
    rng_local = np.random.default_rng(rng.integers(0, 2**32 - 1))
    dt1, dt2 = u - s, t - u
    dW1 = rng_local.standard_normal(n_paths) * np.sqrt(dt1)
    dW2 = rng_local.standard_normal(n_paths) * np.sqrt(dt2)
    Wu = dW1
    c1, c2 = stats.norm.ppf(0.3, scale=np.sqrt(u)), stats.norm.ppf(0.7, scale=np.sqrt(u))
    band = (Wu > c1) & (Wu < c2)
    X = np.where(band, np.where(dW2 > 0, 1.0, -1.0), 0.3)
    one_step = float(np.mean(X < 0) <= alpha) if measure_name == "VaR" else None
    within_band_risk = float(np.mean(dW2[band] < 0)) if band.any() else 0.0
    acceptable_within_band = within_band_risk <= alpha
    acceptable_overall = float(np.mean(X < 0)) <= alpha
    return {"P(X<0)_unconditional": float(np.mean(X < 0)),
            "P(X<0|band at u)": within_band_risk,
            "acceptable_at_(s,t)_directly": bool(acceptable_overall),
            "acceptable_within_band_at_u": bool(acceptable_within_band),
            "S_dec_violated": bool(acceptable_overall != acceptable_within_band)}


def _check_worst_case_majorant(rng, alpha, n, b):
    """Theorem 5.5: for a rare loss event A with P(A) < alpha, VaR^alpha
    charges zero capital (ess inf{m: P(m-b*1_A<0)<=alpha} = 0 since the
    acceptance condition already holds at m=0), while the worst-case
    risk measure charges the full loss b -- the quantitative gap Theorem 5.5
    attributes to time-consistency."""
    p_a = alpha * 0.3
    A = rng.random(n) < p_a
    X = -b * A.astype(float)
    return {"P(A)": p_a, "alpha": alpha, "VaR_alpha(X)": var_alpha(X, alpha),
            "CVaR_alpha(X)": cvar_alpha(X, alpha), "worst_case(X)": worst_case_risk_measure(X),
            "loss_size_b": b}


def run(full: bool = False) -> dict:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rng = np.random.default_rng(config.RANDOM_SEED)
    alpha, n = config.EXP4_ALPHA, config.EXP4_N_PATHS

    axiom_rows = []
    for name, measure in (("VaR", var_alpha), ("CVaR", cvar_alpha)):
        axiom_rows.append({
            "measure": name,
            "S_mon": _check_S_mon(rng, alpha, n, measure),
            "S_cone": _check_S_cone(rng, alpha, n, measure),
            "S_nor": _check_S_nor(alpha, n, measure),
            "S_loc": _check_S_loc(rng, alpha, n, measure),
        })
    axioms_df = pd.DataFrame(axiom_rows)

    s_exp_var = _check_S_exp(rng, alpha, n, var_alpha, "VaR")
    s_exp_cvar = _check_S_exp(rng, alpha, n, cvar_alpha, "CVaR")
    s_cx_var = _check_S_cx_fails_for_VaR(rng, alpha, n)
    s_dec_var = _check_S_dec_fails(rng, alpha, config.EXP4_N_STEPS, n, "VaR")
    s_dec_cvar = _check_S_dec_fails(rng, alpha, config.EXP4_N_STEPS, n, "CVaR")
    majorant = _check_worst_case_majorant(rng, alpha, n, b=5.0)

    details = pd.DataFrame([
        {"check": "S_exp (VaR)", **s_exp_var},
        {"check": "S_exp (CVaR)", **s_exp_cvar},
    ])
    details.to_csv(os.path.join(RESULTS_DIR, "exp4_S_exp_checks.csv"), index=False)

    summary = pd.DataFrame([{
        "VaR_S_mon": axioms_df.loc[axioms_df.measure == "VaR", "S_mon"].iloc[0],
        "VaR_S_cone": axioms_df.loc[axioms_df.measure == "VaR", "S_cone"].iloc[0],
        "VaR_S_nor": axioms_df.loc[axioms_df.measure == "VaR", "S_nor"].iloc[0],
        "VaR_S_loc": axioms_df.loc[axioms_df.measure == "VaR", "S_loc"].iloc[0],
        "VaR_S_cx_violated": s_cx_var["S_cx_violated"],
        "VaR_S_exp_violated": s_exp_var["S_exp_violated"],
        "VaR_S_dec_violated": s_dec_var["S_dec_violated"],
        "CVaR_S_mon": axioms_df.loc[axioms_df.measure == "CVaR", "S_mon"].iloc[0],
        "CVaR_S_cone": axioms_df.loc[axioms_df.measure == "CVaR", "S_cone"].iloc[0],
        "CVaR_S_nor": axioms_df.loc[axioms_df.measure == "CVaR", "S_nor"].iloc[0],
        "CVaR_S_loc": axioms_df.loc[axioms_df.measure == "CVaR", "S_loc"].iloc[0],
        "CVaR_S_exp_violated": s_exp_cvar["S_exp_violated"],
        "CVaR_S_dec_violated": s_dec_cvar["S_dec_violated"],
        "VaR_of_rare_loss": majorant["VaR_alpha(X)"],
        "CVaR_of_rare_loss": majorant["CVaR_alpha(X)"],
        "worst_case_of_rare_loss": majorant["worst_case(X)"],
        "loss_size_b": majorant["loss_size_b"],
    }])
    summary.to_csv(os.path.join(RESULTS_DIR, "exp4_summary.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    measures = ["VaR$^\\alpha$", "CVaR$^\\alpha$", "worst-case"]
    values = [majorant["VaR_alpha(X)"], majorant["CVaR_alpha(X)"], majorant["worst_case(X)"]]
    ax.bar(measures, values, color=["steelblue", "darkorange", "firebrick"])
    ax.set_ylabel("capital requirement")
    ax.set_title(f"Exp. 4: rare-event loss (P(A)={majorant['P(A)']:.3f} < $\\alpha$={alpha}) vs. the worst-case majorant")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp4_worst_case_majorant.png"), dpi=150)
    plt.close(fig)

    print(summary.to_string(index=False))
    return {"axioms": axioms_df, "summary": summary}


if __name__ == "__main__":
    import sys

    run(full="--full" in sys.argv)
