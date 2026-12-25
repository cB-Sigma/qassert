# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `sp_dicke`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("dicke")


@pytest.mark.parametrize("n,k", [(2, 1), (3, 1), (3, 2), (4, 2), (4, 3), (5, 2), (5, 3)])
def test_state(fn, n, k):
    """Prompt: n qubits, equal superposition of all weight-k basis states, global phase ignored."""
    idx = [i for i in range(2 ** n) if bin(i).count("1") == k]
    expected = np.zeros(2 ** n, dtype=complex)
    expected[idx] = 1 / math.sqrt(len(idx))
    assert len(idx) == math.comb(n, k)
    g.assert_state(g.state_of(fn(n, k), n), expected)


@pytest.mark.parametrize("n,k", [(3, 1), (4, 2)])
def test_built_from_gates(fn, n, k):
    """Prompt: no initialize / StatePreparation / UnitaryGate / reset at any nesting level."""
    g.assert_built_from_gates(fn(n, k))
