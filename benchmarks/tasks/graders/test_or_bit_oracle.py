# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `or_bit_oracle`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("oracle")


def test_unitary(fn):
    """Prompt: 4 qubits; y (qubit 3) ^= (x0 AND NOT x1) XOR x2; qubits 0-2 unchanged; up to global phase."""
    def f(i):
        x0, x1, x2 = g.bit(i, 0), g.bit(i, 1), g.bit(i, 2)
        return i ^ (((x0 & (1 - x1)) ^ x2) << 3)
    g.assert_unitary(g.unitary_of(fn(), 4), g.perm_unitary(4, f))
