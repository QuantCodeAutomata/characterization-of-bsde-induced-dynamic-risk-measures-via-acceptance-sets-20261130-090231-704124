# Characterization of BSDE-induced dynamic risk measures via acceptance sets

Reproduction of six numerical experiments from the paper *"Characterization
of BSDE-induced dynamic risk measures via acceptance sets"*.

This paper is purely theoretical: every experiment is a Monte Carlo
simulation of Brownian motion and backward stochastic differential equations
(BSDEs); no market data is used anywhere in this repository.

## What is implemented

- `exp_1` — Driver recovery from acceptance sets via the representation
  formula (3.5) of Theorem 3.12, for the conditional-expectation driver
  (g = 0) and the entropic driver (g = (gamma/2)|z|^2).
- `exp_2` — Example 5.8 (interest-rate corridor): acceptance rule
  m + E[Gamma^{beta,q} X | F_s] >= 0, recovery of the driver
  g(t,y,z) = R y^- - r y^+ + kappa|z| (formula (5.10)), and its structural
  properties (convexity, monetary property iff r = R, cash-subadditivity
  iff r >= 0).
- `exp_3` — Example 5.9 (capital requirements relative to approved
  benchmarks): switching strategies among Itô benchmarks, recovery of the
  driver g(u,z) = min_i{a^i_u + mu|z + b^i_u|}, non-convexity, the
  martingale-benchmark distance special case, and the resilience rate.
- `exp_4` — Dynamic VaR and CVaR: numerical check of the axioms of
  Proposition 5.4 (which of (S_mon), (S_cx), (S_cone), (S_nor), (S_cl),
  (S_loc), (S_dec), (S_exp) hold) and of the worst-case majorant of
  Theorem 5.5.
- `exp_5` — Resilience rate r_dot_t(X) = -E[g(t,Y_t,Z_t)] for four drivers
  (conditional expectation, entropic, worst-case Lipschitz, and the
  Example 5.9 benchmark-switching driver), checking that (S_exp) (g >= 0)
  implies resilience (r_dot_t <= 0).
- `exp_6` — Law-invariance of BSDE-induced acceptance families
  (Corollary 5.2): law-invariance holds only for the conditional
  expectation and the entropic risk measure among the drivers tested, and
  fails for the worst-case Lipschitz driver g = mu|z|.

## Repository layout

```
src/     shared BSDE solver, driver definitions, acceptance-set / axiom
         checks, driver-recovery (representation-formula) machinery,
         resilience-rate computation, and src/config.py (all parameters)
exp/     one script per experiment, exp1.py .. exp6.py
data/    data/generate_synthetic.py: Brownian-motion / Itô-process simulation
tests/   pytest unit tests for every src/ module
results/ RESULTS.md, aggregate CSV tables and static PNG figures produced by
         the experiment scripts
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

No API keys or market data are required: all inputs are simulated Brownian
motion paths generated in `data/generate_synthetic.py`.

## Running the tests

```bash
python -m pytest
```

## Running the experiments

```bash
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
python -m exp.exp6
```

Each script writes its aggregate tables (`.csv`) and static figures (`.png`)
directly into `results/`, overwriting any previous run's outputs.
`results/RESULTS.md` records the parameters each run used and the
comparison with the paper's qualitative and quantitative claims.

## Reproduce everything

```bash
./reproduce.sh
```

runs the test suite followed by all six experiment scripts in sequence.
