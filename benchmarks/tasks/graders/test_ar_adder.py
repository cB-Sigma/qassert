# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `ar_adder`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("adder")


@pytest.mark.parametrize("n", [1, 2, 3])
def test_unitary(fn, n):
    """Prompt: 2n qubits; A = qubits 0..n-1, B = qubits n..2n-1 (LSB first); B <- (A+B) mod 2^n."""
    mask = 2 ** n - 1

    def f(i):
        a, b = i & mask, i >> n
        return a | (((a + b) & mask) << n)
    g.assert_unitary(g.unitary_of(fn(n), 2 * n), g.perm_unitary(2 * n, f))
