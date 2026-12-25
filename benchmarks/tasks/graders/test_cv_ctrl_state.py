# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `cv_ctrl_state`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("selective_x")


def test_unitary(fn):
    """Prompt: flip qubit 3 iff q0 = 1, q1 = 1, q2 = 0; other qubits unchanged; up to global phase."""
    def f(i):
        hit = g.bit(i, 0) == 1 and g.bit(i, 1) == 1 and g.bit(i, 2) == 0
        return i ^ (int(hit) << 3)
    g.assert_unitary(g.unitary_of(fn(), 4), g.perm_unitary(4, f))
