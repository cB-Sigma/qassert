# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `sp_ghz`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("ghz")


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_state(fn, n):
    """Prompt: n qubits, output (|0..0> + |1..1>)/sqrt(2), global phase ignored."""
    expected = np.zeros(2 ** n, dtype=complex)
    expected[0] = expected[-1] = 1 / math.sqrt(2)
    g.assert_state(g.state_of(fn(n), n), expected)


@pytest.mark.parametrize("n", [2, 5])
def test_gate_set(fn, n):
    """Prompt: use only h and cx gates."""
    g.assert_only_gates(fn(n), {"h", "cx"})
