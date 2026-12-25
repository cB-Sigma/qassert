# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `ar_add_const`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("add_const")


@pytest.mark.parametrize("n,c", [(1, 1), (2, 1), (3, 3), (3, 5), (4, 7), (4, 10), (3, 0)])
def test_unitary(fn, n, c):
    """Prompt: n qubits; |x> -> |x+c mod 2^n> with qubit 0 = LSB; up to global phase."""
    g.assert_unitary(g.unitary_of(fn(n, c), n), g.perm_unitary(n, lambda x: (x + c) % 2 ** n))
