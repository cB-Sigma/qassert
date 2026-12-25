# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `rw_toffoli_clifford_t`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("toffoli")


def test_unitary(fn):
    """Prompt: 3 qubits; equals CCX (controls 0,1; target 2) up to global phase."""
    expected = g.perm_unitary(3, lambda i: i ^ ((g.bit(i, 0) & g.bit(i, 1)) << 2))
    g.assert_unitary(g.unitary_of(fn(), 3), expected)


def test_gate_set(fn):
    """Prompt: only h, t, tdg and cx gates."""
    g.assert_only_gates(fn(), {"h", "t", "tdg", "cx"})
