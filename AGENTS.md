# AGENTS.md

Guide for coding agents and contributors working in this repository.

## What this repository implements

A numerical reproduction of six Monte Carlo experiments from the paper
*"Characterization of BSDE-induced dynamic risk measures via acceptance
sets"*: driver recovery from acceptance sets via the representation formula
of Theorem 3.12 (`exp_1`), the interest-rate corridor acceptance rule of
Example 5.8 (`exp_2`), the benchmark-switching acceptance rule of Example 5.9
(`exp_3`), the axiom verification and worst-case majorant for dynamic VaR and
CVaR of Proposition 5.4 and Theorem 5.5 (`exp_4`), the resilience rate of
Section 5.2 (`exp_5`), and the law-invariance characterization of Corollary
5.2 (`exp_6`). The paper is purely theoretical: every experiment simulates
Brownian motion and backward stochastic differential equations (BSDEs); no
market data is used anywhere.

## Layout

```
src/            Flat modules: BSDE solver (backward-Euler, Lipschitz and
                quadratic drivers), driver definitions for every example,
                the representation-formula driver-recovery machinery,
                acceptance-set / axiom checks (VaR, CVaR, worst-case),
                resilience-rate computation, and config.py (every parameter
                as a module-level UPPER_CASE variable with a comment on its
                meaning and paper source).
exp/            One script per experiment (exp1.py .. exp6.py), each calling
                only the src/ functions above and writing its outputs to
                results/.
data/           generate_synthetic.py: Brownian-motion / Itô-process path
                simulation used by every experiment (no market data loader
                is needed or present).
tests/          pytest unit tests for every src/ module (BSDE solver
                correctness on known closed-form solutions, driver-recovery
                convergence, axiom-check logic, resilience-rate identities).
results/        RESULTS.md plus the aggregate CSV tables and static PNG
                figures produced by the experiment scripts.
```

## Commands

Setup:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tests:

```bash
python -m pytest
```

(there is no `market_data` marker: no experiment here depends on external
market data, so there is nothing to exclude from the default test run).

Experiments (each overwrites its own files in `results/`):

```bash
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
python -m exp.exp6
```

Everything at once:

```bash
./reproduce.sh
```

## Conventions

- All experiment parameters live only in `src/config.py` as module-level
  UPPER_CASE variables, each with a comment stating its meaning, unit, and
  the paper section that introduces the corresponding quantity (or "not
  specified in the paper" when the paper fixes no numerical value, which is
  the case for every simulation parameter in this repository).
- Data preparation code lives only in `data/`. `data/generate_synthetic.py`
  simulates the Brownian motion and Itô-process paths every experiment
  uses; `src/` and `exp/` never generate paths themselves.
- `exp/*.py` scripts call only the public functions of `src/` with the
  argument names and return keys those functions define; they do not define
  their own simulation or evaluation logic.
- After rerunning the experiment commands, the files in `results/` are
  overwritten by the new run. The numbers and verdicts written in
  `results/RESULTS.md` are not regenerated automatically: check them against
  the freshly written files and update the Markdown table by hand if they
  changed.
- No API keys are used or required anywhere in this repository.
