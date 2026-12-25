# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `cv_operator_order`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("conjugate")


A_OPS = [("h", [0]), ("cx", [0, 1]), ("t", [1]), ("ry", [0], [0.6])]
B_OPS = [("rz", [0], [0.4]), ("cx", [1, 0]), ("s", [1])]


def test_product(fn):
    """Prompt: unitary equals A @ B @ A^dagger up to global phase."""
    a, b = g.np_unitary(2, A_OPS), g.np_unitary(2, B_OPS)
    out = fn(g.circuit_from_ops(2, A_OPS), g.circuit_from_ops(2, B_OPS))
    g.assert_unitary(g.unitary_of(out, 2), a @ b @ a.conj().T)
