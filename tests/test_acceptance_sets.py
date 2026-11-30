"""Unit tests for src/acceptance_sets.py: VaR and CVaR axiom behaviour
(Proposition 5.4) on direct, small, deterministic examples."""

from __future__ import annotations

import numpy as np

from src.acceptance_sets import cvar_alpha, var_alpha, worst_case_risk_measure


def test_var_matches_quantile_definition():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200000)
    alpha = 0.05
    computed = var_alpha(x, alpha)
    expected = -np.quantile(x, alpha)  # VaR of a loss at the alpha quantile
    assert abs(computed - expected) < 0.05


def test_cvar_at_least_var_coherent_tail_property():
    """CVaR^alpha(X) >= VaR^alpha(X) always (CVaR averages tail losses beyond
    the VaR quantile, Proposition 5.4(ii))."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal(100000)
    alpha = 0.05
    assert cvar_alpha(x, alpha) >= var_alpha(x, alpha) - 1e-6


def test_var_cone_property():
    """(S_cone): VaR^alpha(lambda X) = lambda VaR^alpha(X) for lambda > 0."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal(50000)
    alpha = 0.1
    lam = 3.0
    assert abs(var_alpha(lam * x, alpha) - lam * var_alpha(x, alpha)) < 0.05


def test_var_nor_property():
    """(S_nor): VaR^alpha(0) = 0."""
    assert abs(var_alpha(np.zeros(1000), 0.05)) < 1e-12


def test_var_cx_violated_by_construction():
    """(S_cx) fails for VaR (Proposition 5.4(i)): two acceptable indicator
    losses whose equal-weight mixture is not acceptable. C and D get exact
    (not sampled) counts so that P(C) is exactly at the alpha boundary,
    avoiding sampling noise flipping the acceptance inequality P(X<0)<=alpha."""
    n = 200000
    alpha = 0.1
    n_c, n_d = int(round(alpha * n)), int(round(min(alpha, 1 - alpha) * 0.9 * n))
    idx = np.arange(n)
    C = idx < n_c
    D = (idx >= n_c) & (idx < n_c + n_d)
    X_C, X_D = -1.0 * C.astype(float), -1.0 * D.astype(float)
    mixture = 0.5 * X_C + 0.5 * X_D
    assert var_alpha(X_C, alpha) <= 1e-6 and var_alpha(X_D, alpha) <= 1e-6
    convexity_bound = 0.5 * var_alpha(X_C, alpha) + 0.5 * var_alpha(X_D, alpha)
    assert var_alpha(mixture, alpha) > convexity_bound + 1e-6


def test_worst_case_dominates_var_and_cvar():
    """Theorem 5.5: the worst-case risk measure majorizes both VaR^alpha and
    CVaR^alpha pointwise."""
    rng = np.random.default_rng(4)
    x = rng.standard_normal(20000)
    alpha = 0.05
    assert worst_case_risk_measure(x) >= cvar_alpha(x, alpha) - 1e-6
    assert worst_case_risk_measure(x) >= var_alpha(x, alpha) - 1e-6


def test_worst_case_charges_full_rare_loss():
    """For X = -b*1_A with P(A) < alpha, VaR charges 0 but the worst-case
    measure charges the full loss b."""
    rng = np.random.default_rng(5)
    n, alpha, b = 100000, 0.05, 5.0
    A = rng.random(n) < alpha * 0.3
    X = -b * A.astype(float)
    assert var_alpha(X, alpha) <= 1e-6
    assert abs(worst_case_risk_measure(X) - b) < 1e-9
