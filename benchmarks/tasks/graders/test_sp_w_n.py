# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `sp_w_n`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("w_state")


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_state(fn, n):
    """Prompt: n qubits, equal superposition of the n one-hot basis states, global phase ignored."""
    expected = np.zeros(2 ** n, dtype=complex)
    for q in range(n):
        expected[1 << q] = 1 / math.sqrt(n)
    g.assert_state(g.state_of(fn(n), n), expected)


@pytest.mark.parametrize("n", [2, 5])
def test_built_from_gates(fn, n):
    """Prompt: no initialize / StatePreparation / UnitaryGate / reset at any nesting level."""
    g.assert_built_from_gates(fn(n))
