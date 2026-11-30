"""Core building blocks for dynamic Value-at-Risk (VaR) and Conditional
Value-at-Risk (CVaR) acceptance families (Section 5.4, Proposition 5.4).

Custom implementation of:
    A^{VaR^alpha}_{s,t} = {X in L^infty(F_t): P(X<0|F_s) <= alpha}
    A^{CVaR^alpha}_{s,t} = {X in L^infty(F_t): E_Q[-X|F_s] <= 0 for all Q in Q^alpha_{s,t}},
    Q^alpha_{s,t} = {Q << P : dQ/dP <= 1/alpha}.
The duality sup_{Q: dQ/dP<=1/alpha} E_Q[L] = min_q {q + (1/alpha) E[(L-q)^+]}
(Rockafellar-Uryasev) is the standard dual representation of CVaR (checked
via Context7: scipy.stats/statsmodels do not provide a conditional dynamic
CVaR implementation, so the formula is implemented directly from its
definition).
"""

from __future__ import annotations

import numpy as np


def var_alpha(x: np.ndarray, alpha: float) -> float:
    """Unconditional VaR^alpha_{0,T}(X) = ess inf{m: P(m+X<0)<=alpha}
    = inf{m : P(L>m)<=alpha} with L = -X. This is the generalized-inverse
    (lower, right-continuous) empirical quantile Q(p) = inf{x: F(x)>=p} at
    p=1-alpha, i.e. numpy's 'inverted_cdf' method; the default linear
    interpolation would smear an exact empirical mass point straddling the
    alpha boundary and misstate the inf{...} definition at that boundary."""
    losses = -np.asarray(x)
    return float(np.quantile(losses, 1.0 - alpha, method="inverted_cdf"))


def cvar_alpha(x: np.ndarray, alpha: float) -> float:
    """Unconditional CVaR^alpha_{0,T}(X) = sup_{Q: dQ/dP<=1/alpha} E_Q[-X],
    computed via the Rockafellar-Uryasev dual: min_q {q + (1/alpha)E[(L-q)^+]}
    with L = -X, evaluated at q = VaR^alpha(X) (the minimizer)."""
    losses = -np.asarray(x)
    q = np.quantile(losses, 1.0 - alpha, method="inverted_cdf")
    return float(q + np.mean(np.maximum(losses - q, 0.0)) / alpha)


def prob_below_zero_conditional(x: np.ndarray, state: np.ndarray, n_bins: int = 20) -> np.ndarray:
    """Binned Monte Carlo estimate of P(X<0|F_s): bin the conditioning
    variable ``state`` (an F_s-measurable statistic, e.g. W_s) into
    ``n_bins`` equal-probability bins and compute the empirical fraction of
    X<0 within each bin, broadcast back to every path. This implements the
    'binning' approach suggested for conditional-probability estimation."""
    x = np.asarray(x)
    state = np.asarray(state)
    edges = np.quantile(state, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-12
    bin_idx = np.clip(np.digitize(state, edges[1:-1]), 0, n_bins - 1)
    probs = np.zeros(n_bins)
    for b in range(n_bins):
        mask = bin_idx == b
        probs[b] = np.mean(x[mask] < 0) if mask.any() else np.nan
    return probs[bin_idx]


def cvar_conditional(x: np.ndarray, state: np.ndarray, alpha: float, n_bins: int = 20) -> np.ndarray:
    """Binned Monte Carlo estimate of CVaR^alpha_{s,t}(X) = ess sup_Q E_Q[-X|F_s],
    via the Rockafellar-Uryasev dual applied within each bin of ``state``."""
    x = np.asarray(x)
    state = np.asarray(state)
    edges = np.quantile(state, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-12
    bin_idx = np.clip(np.digitize(state, edges[1:-1]), 0, n_bins - 1)
    values = np.zeros(n_bins)
    for b in range(n_bins):
        mask = bin_idx == b
        values[b] = cvar_alpha(x[mask], alpha) if mask.sum() > 1 else np.nan
    return values[bin_idx]


def worst_case_risk_measure(x: np.ndarray) -> float:
    """rho^WC_{0,T}(X) = ess sup(-X) (Theorem 5.5), the only normalized,
    time-consistent, cash-additive majorant of VaR^alpha and CVaR^alpha."""
    return float(np.max(-np.asarray(x)))
