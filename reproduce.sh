#!/usr/bin/env bash
# Runs the test suite and every experiment of the replication in sequence.
set -e

python -m pytest

python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
python -m exp.exp6
