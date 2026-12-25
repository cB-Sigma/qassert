# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `gr_grover`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("grover")


CASES = [(2, "01"), (2, "10"), (3, "110"), (3, "001"), (4, "0111"), (4, "1000"), (5, "10010")]


@pytest.mark.parametrize("n,marked", CASES)
def test_success_probability(fn, n, marked):
    """Prompt: n qubits, no measurements; P(marked) >= 0.9 with rightmost char = qubit 0."""
    state = g.state_of(fn(n, marked), n)
    index = sum(int(ch) << q for q, ch in enumerate(reversed(marked)))
    prob = float(abs(state[index]) ** 2)
    assert prob >= 0.9, f"P({marked}) = {prob:.4f} < 0.9"


@pytest.mark.parametrize("n,marked", [(3, "110"), (4, "0111")])
def test_built_from_gates(fn, n, marked):
    """Prompt: no initialize / StatePreparation / UnitaryGate / reset."""
    g.assert_built_from_gates(fn(n, marked))
