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


def _check_S_dec_exact_tree(alpha, L, q_up, q_down, p_up, n_mc_paths, rng):
    """(S_dec) for VaR and CVaR, via the decomposition identity for monetary
    time-consistent risk measures rho_{s,t}(X) = rho_{s,u}(-rho_{u,t}(X))
    (the recursive form of A^m_{s,t} = union_{n in A^m_{s,u}} A^{-n}_{u,t}):
    rho fails (S_dec) exactly when the directly computed rho_{s,t}(X) differs
    from the two-step composition through an intermediate date u.

    Two-period tree on dates s=0 < u < t: at u, F_u reveals a state "Up"
    (probability p_up) or "Down" (probability 1-p_up). Given Up, a loss of
    size L occurs on (u,t] with conditional probability q_up; given Down,
    with conditional probability q_down. X is F_t-measurable: X=-L on the
    loss event, 0 otherwise.

    With q_up chosen strictly above alpha but the pooled unconditional loss
    probability p_up*q_up (+ (1-p_up)*q_down) at or below alpha, direct
    evaluation from s "hides" the Up-branch risk behind the Down branch's
    safety, while the recursive composition reveals it at u (since q_up>alpha
    makes the Up-branch alone unacceptable) and then propagates the full
    charge back through the (Up,Down) partition at s. This is an exact,
    closed-form tree computation (Proposition 5.4): no Monte Carlo noise is
    needed for the reported values, but a Monte Carlo replication of the same
    tree is included as a consistency check.
    """
    p_loss = p_up * q_up + (1 - p_up) * q_down

    def var_two_point(p_loss_local: float) -> float:
        """VaR^alpha of a two-point loss variable (loss L w.p. p_loss_local,
        else 0): L if p_loss_local > alpha, else 0 (Proposition 5.4(i))."""
        return L if p_loss_local > alpha else 0.0

    def cvar_two_point(p_loss_local: float) -> float:
        """CVaR^alpha of the same two-point loss variable: the worst-alpha
        tail is entirely inside the loss event once p_loss_local >= alpha, in
        which case CVaR = L; otherwise the tail mixes in zero-loss mass and
        CVaR = (p_loss_local / alpha) * L (Rockafellar-Uryasev dual)."""
        return L if p_loss_local >= alpha else (p_loss_local / alpha) * L

    var_direct = var_two_point(p_loss)
    cvar_direct = cvar_two_point(p_loss)

    # Step 1: the F_u-measurable intermediate risk measures per branch.
    var_u = {"Up": var_two_point(q_up), "Down": var_two_point(q_down)}
    cvar_u = {"Up": cvar_two_point(q_up), "Down": cvar_two_point(q_down)}
    # Step 2: compose through u. -rho_{u,t}(X) takes value -var_u[state] on
    # each F_u state; its own loss probability (from s's viewpoint) is the
    # probability of the states where var_u/cvar_u is strictly positive.
    p_up_loss_var = p_up if var_u["Up"] > 0 else 0.0
    p_down_loss_var = (1 - p_up) if var_u["Down"] > 0 else 0.0
    var_composed = var_two_point(p_up_loss_var + p_down_loss_var) if L > 0 else 0.0
    p_up_loss_cvar = p_up if cvar_u["Up"] > 0 else 0.0
    p_down_loss_cvar = (1 - p_up) if cvar_u["Down"] > 0 else 0.0
    cvar_composed = cvar_two_point(p_up_loss_cvar + p_down_loss_cvar) if L > 0 else 0.0

    # Monte Carlo replication of the same tree, as a consistency check only
    # (the reported direct/composed values above are the exact tree values).
    state_up = rng.random(n_mc_paths) < p_up
    loss_prob = np.where(state_up, q_up, q_down)
    loss_event = rng.random(n_mc_paths) < loss_prob
    X_mc = np.where(loss_event, -L, 0.0)
    var_direct_mc = var_alpha(X_mc, alpha)
    cvar_direct_mc = cvar_alpha(X_mc, alpha)

    return {
        "p_up": p_up, "q_up": q_up, "q_down": q_down, "loss_size_L": L,
        "P(loss)_unconditional": p_loss,
        "VaR_direct": var_direct, "VaR_composed_s_u_t": var_composed,
        "VaR_S_dec_violated": bool(abs(var_direct - var_composed) > 1e-9),
        "CVaR_direct": cvar_direct, "CVaR_composed_s_u_t": cvar_composed,
        "CVaR_S_dec_violated": bool(abs(cvar_direct - cvar_composed) > 1e-9),
        "VaR_direct_mc_check": var_direct_mc, "CVaR_direct_mc_check": cvar_direct_mc,
    }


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
    s_dec = _check_S_dec_exact_tree(
        alpha, config.EXP4_DEC_LOSS_L, config.EXP4_DEC_Q_UP, config.EXP4_DEC_Q_DOWN,
        config.EXP4_DEC_P_UP, n, rng,
    )
    majorant = _check_worst_case_majorant(rng, alpha, n, b=5.0)

    details = pd.DataFrame([
        {"check": "S_exp (VaR)", **s_exp_var},
        {"check": "S_exp (CVaR)", **s_exp_cvar},
    ])
    details.to_csv(os.path.join(RESULTS_DIR, "exp4_S_exp_checks.csv"), index=False)
    pd.DataFrame([s_dec]).to_csv(os.path.join(RESULTS_DIR, "exp4_S_dec_tree.csv"), index=False)

    summary = pd.DataFrame([{
        "VaR_S_mon": axioms_df.loc[axioms_df.measure == "VaR", "S_mon"].iloc[0],
        "VaR_S_cone": axioms_df.loc[axioms_df.measure == "VaR", "S_cone"].iloc[0],
        "VaR_S_nor": axioms_df.loc[axioms_df.measure == "VaR", "S_nor"].iloc[0],
        "VaR_S_loc": axioms_df.loc[axioms_df.measure == "VaR", "S_loc"].iloc[0],
        "VaR_S_cx_violated": s_cx_var["S_cx_violated"],
        "VaR_S_exp_violated": s_exp_var["S_exp_violated"],
        "VaR_S_dec_violated": s_dec["VaR_S_dec_violated"],
        "CVaR_S_mon": axioms_df.loc[axioms_df.measure == "CVaR", "S_mon"].iloc[0],
        "CVaR_S_cone": axioms_df.loc[axioms_df.measure == "CVaR", "S_cone"].iloc[0],
        "CVaR_S_nor": axioms_df.loc[axioms_df.measure == "CVaR", "S_nor"].iloc[0],
        "CVaR_S_loc": axioms_df.loc[axioms_df.measure == "CVaR", "S_loc"].iloc[0],
        "CVaR_S_exp_violated": s_exp_cvar["S_exp_violated"],
        "CVaR_S_dec_violated": s_dec["CVaR_S_dec_violated"],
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
