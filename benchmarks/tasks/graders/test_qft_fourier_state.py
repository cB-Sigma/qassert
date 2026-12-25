# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `qft_fourier_state`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("fourier_state")


CASES = [(1, 1), (2, 1), (3, 3), (3, 5), (4, 7), (4, 2)]


@pytest.mark.parametrize("n,k", CASES)
def test_state(fn, n, k):
    """Prompt: amplitudes exp(2 pi i jk/2^n)/sqrt(2^n) on index j (qubit 0 = LSB), up to global phase."""
    dim = 2 ** n
    expected = np.exp(2j * np.pi * np.arange(dim) * k / dim) / math.sqrt(dim)
    g.assert_state(g.state_of(fn(n, k), n), expected)


@pytest.mark.parametrize("n,k", [(3, 5)])
def test_gate_set(fn, n, k):
    """Prompt: use only h and p gates."""
    g.assert_only_gates(fn(n, k), {"h", "p"})
