"""Parameters for every experiment, as module-level variables.

The paper (Sections 2.1, 3.2, 4.2, 4.3, 5.2-5.5) states the mathematical
assumptions (finite horizon T > 0, dimension d, p in (1, +infinity],
Lipschitz constant mu > 0, entropic parameter gamma > 0) but does not fix
numerical values for a simulation study: those are left to the implementer
(Section 3.2, Theorem 3.12; Example 5.8; Example 5.9). Each parameter below
states its role and, where applicable, the paper section that introduces it.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Shared simulation parameters (all experiments)
# ---------------------------------------------------------------------------
HORIZON_T = 1.0  # finite time horizon T > 0 (Section 2.1); not numerically specified in the paper
BROWNIAN_DIM = 1  # dimension d of the driving Brownian motion W (Section 2.1); scalar case used throughout
RANDOM_SEED = 12345  # seed for reproducibility of all Monte Carlo simulations; not specified in the paper

# ---------------------------------------------------------------------------
# exp_1: driver recovery via the representation formula (3.5), Theorem 3.12
# ---------------------------------------------------------------------------
EXP1_N_PATHS = 100000  # Monte Carlo paths M; implementation_notes suggests M >= 10000. Raised from an initial 20000 after a sensitivity check showed the driver-recovery error shrinking with M and the step density, consistent with Theorem 3.12's L^q-limit (no stated convergence rate)
EXP1_N_STEPS_SUB = 150  # backward-Euler step density (steps per unit time) used to resolve each short interval [t, t+eps]
EXP1_EPS_EXPONENTS = np.arange(2, 11)  # eps_k = T * 2**-k, k in this range (implementation_notes: eps_k = T*2^-k)
EXP1_T_EVAL = (0.25, 0.5, 0.75)  # evaluation times t in [0, T) for the (t, y, z) grid
EXP1_Y_GRID = (-1.0, 0.0, 1.0)  # y-values of the (t, y, z) grid over which g is recovered
EXP1_Z_GRID = (-1.5, -0.5, 0.0, 0.5, 1.5)  # z-values of the (t, y, z) grid
EXP1_GAMMA_ENTROPIC = 2.0  # risk-aversion parameter gamma of the entropic driver g = (gamma/2)|z|^2 (Section 4.3)
EXP1_EXTRAPOLATION_DEGREE = 2  # degree of the polynomial fit of [rho_eps - y]/eps against sqrt(eps) used for the eps -> 0 extrapolation

# ---------------------------------------------------------------------------
# exp_2: Example 5.8, interest-rate corridor
# ---------------------------------------------------------------------------
EXP2_RATE_r = 0.01  # lower rate of the corridor [r, R] (Example 5.8); illustrative value, not fixed by the paper
EXP2_RATE_R = 0.05  # upper rate of the corridor [r, R] (Example 5.8)
EXP2_KAPPA = 0.30  # Girsanov-kernel bound kappa > 0 (Example 5.8)
EXP2_N_PATHS = 10000  # Monte Carlo paths used to estimate each scenario expectation; not specified in the paper
EXP2_BETA_GRID_SIZE = 21  # number of short-rate values in [r, R] used to discretize the scenario set S
EXP2_Q_GRID_SIZE = 21  # number of Girsanov-kernel values in [-kappa, kappa] used to discretize S
EXP2_EPS_EXPONENTS = np.arange(2, 11)  # eps_k = T * 2**-k for the driver-recovery extrapolation
EXP2_T_EVAL = (0.25, 0.5, 0.75)
EXP2_Y_GRID = (-1.0, -0.3, 0.0, 0.3, 1.0)
EXP2_Z_GRID = (-1.0, -0.4, 0.0, 0.4, 1.0)

# ---------------------------------------------------------------------------
# exp_3: Example 5.9, switching strategies among approved benchmarks
# ---------------------------------------------------------------------------
EXP3_MU = 0.30  # reference-measure Lipschitz constant mu > 0 (Example 5.9); matches EXP2_KAPPA's role
EXP3_BENCHMARK_DRIFTS = (0.0, 0.02, 0.05)  # drifts a^i >= 0 of the benchmarks G^0=0, G^1, G^2 (Example 5.9)
EXP3_BENCHMARK_VOLS = (0.0, 0.4, -0.6)  # volatilities b^i of the benchmarks (G^0 is the null benchmark)
EXP3_N_PATHS = 10000  # Monte Carlo paths; not specified in the paper
EXP3_Q_GRID_SIZE = 41  # grid for the reference measure's Girsanov kernel q in [-mu, mu]
EXP3_EPS_EXPONENTS = np.arange(2, 11)
EXP3_T_EVAL = (0.25, 0.5, 0.75)
EXP3_Z_GRID = tuple(np.linspace(-1.5, 1.5, 13))  # z-grid used to plot/recover g(u, z) = min_i {a^i + mu|z + b^i|}

# ---------------------------------------------------------------------------
# exp_4: dynamic VaR / CVaR axiom checks and worst-case majorant (Section 5.4)
# ---------------------------------------------------------------------------
EXP4_ALPHA = 0.05  # VaR/CVaR confidence level alpha in (0,1) (Section 5.4); illustrative, not fixed by the paper
EXP4_N_PATHS = 50000  # Monte Carlo paths for probability/expectation estimation; not specified in the paper
EXP4_N_STEPS = 252  # time steps on [0, T] used for the martingale M_u = P(A | F_u) in the Theorem 5.5 illustration
EXP4_SMALL_PROB_THRESHOLD = 0.01  # P(A) threshold (< alpha) used to illustrate that VaR ignores a small-probability loss
EXP4_CVAR_Q_GRID_SIZE = 201  # grid of densities dQ/dP in [0, 1/alpha] used to evaluate CVaR's dual representation
# Two-period tree (s=0 < u < t) for the (S_dec) exact counterexample (Proposition 5.4): not specified in the
# paper beyond "well known"/not explicitly constructed; parameters chosen so q_up>alpha while the pooled
# unconditional loss probability p_up*q_up+(1-p_up)*q_down <= alpha.
EXP4_DEC_P_UP = 0.5  # P(F_u-state = "Up")
EXP4_DEC_Q_UP = 0.08  # P(loss on (u,t] | Up), chosen > EXP4_ALPHA
EXP4_DEC_Q_DOWN = 0.0  # P(loss on (u,t] | Down)
EXP4_DEC_LOSS_L = 1.0  # loss size L if the loss event occurs

# ---------------------------------------------------------------------------
# exp_5: resilience rate (Section 5.2)
# ---------------------------------------------------------------------------
EXP5_N_PATHS = 20000  # not specified in the paper
EXP5_N_STEPS = 100  # backward-Euler steps used to solve the full-horizon BSDE on [0, T]
EXP5_EPS_EXPONENTS = np.arange(2, 9)  # eps_k = T * 2**-k used in the finite-difference resilience-rate estimator
EXP5_T_EVAL = (0.2, 0.4, 0.6, 0.8)
EXP5_GAMMA_ENTROPIC = 2.0  # entropic driver parameter, shared with exp_1
EXP5_MU_WORST_CASE = 0.30  # Lipschitz constant of the driver g = mu|z|, shared with exp_2/exp_3's kappa/mu
EXP5_TERMINAL_Z0 = 1.0  # coefficient z0 of the linear terminal position X = z0 * W_T used for all drivers tested

# ---------------------------------------------------------------------------
# exp_6: law-invariance of acceptance families (Corollary 5.2)
# ---------------------------------------------------------------------------
EXP6_N_PATHS = 20000  # not specified in the paper
EXP6_N_STEPS_SUB = 60
EXP6_GAMMA_ENTROPIC = 2.0  # entropic driver, law-invariant case (Corollary 5.2)
EXP6_MU_NOT_INVARIANT = 0.30  # Lipschitz constant of driver g = mu|z|, not law-invariant for mu > 0 (Corollary 5.2)
EXP6_SCALE = 1.0  # overall scale of the equal-law pair X = scale*sqrt(2)*dW1, Y = scale*(dW1+dW2) (not specified in the paper)
EXP6_S_SPLIT = 0.5  # intermediate time s in (0, T) used to test conditional law-invariance of A_{s,T}
