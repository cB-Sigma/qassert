# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `qft_matrix`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("qft")


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_unitary(fn, n):
    """Prompt: unitary F[j,k] = exp(2 pi i jk / 2^n)/sqrt(2^n), qubit 0 = LSB, up to global phase."""
    dim = 2 ** n
    j, k = np.meshgrid(np.arange(dim), np.arange(dim), indexing="ij")
    expected = np.exp(2j * np.pi * j * k / dim) / math.sqrt(dim)
    g.assert_unitary(g.unitary_of(fn(n), n), expected)
