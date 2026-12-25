# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `cv_textbook_matrix`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("from_textbook_matrix")


def test_textbook_cnot(fn):
    """Prompt: textbook CNOT matrix (control = left label = qubit 0) must give CX control 0, target 1."""
    m = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    g.assert_unitary(g.unitary_of(fn(m), 2), g.np_unitary(2, [("cx", [0, 1])]))


def test_kron(fn):
    """Prompt: m = kron(A, B) means A on qubit 0 and B on qubit 1."""
    m = np.kron(g.gate_matrix("ry", [0.3]), g.gate_matrix("t"))
    g.assert_unitary(g.unitary_of(fn(m), 2), g.np_unitary(2, [("ry", [0], [0.3]), ("t", [1])]))


def test_entangling_product(fn):
    """Prompt: general 4x4 unitary in |q0 q1> order."""
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    m = np.kron(g.gate_matrix("h"), g.gate_matrix("s")) @ cnot @ np.kron(g.gate_matrix("rx", [0.8]), np.eye(2))
    ops = [("rx", [0], [0.8]), ("cx", [0, 1]), ("h", [0]), ("s", [1])]
    g.assert_unitary(g.unitary_of(fn(m), 2), g.np_unitary(2, ops))
