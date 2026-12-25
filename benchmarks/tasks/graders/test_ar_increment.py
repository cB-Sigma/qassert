# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `ar_increment`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("increment")


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_unitary(fn, n):
    """Prompt: n qubits; |x> -> |x+1 mod 2^n> with qubit 0 = LSB; up to global phase."""
    g.assert_unitary(g.unitary_of(fn(n), n), g.perm_unitary(n, lambda x: (x + 1) % 2 ** n))
