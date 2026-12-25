# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `gr_diffuser`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("diffuser")


@pytest.mark.parametrize("n", [2, 3, 4])
def test_unitary(fn, n):
    """Prompt: n qubits; unitary 2|s><s| - I with |s> the uniform superposition; up to global phase."""
    dim = 2 ** n
    expected = 2 * np.full((dim, dim), 1 / dim, dtype=complex) - np.eye(dim)
    g.assert_unitary(g.unitary_of(fn(n), n), expected)
