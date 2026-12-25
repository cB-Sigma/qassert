# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `qpe_phase_gate`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("qpe")


@pytest.mark.parametrize("n,k", [(2, 1), (3, 3), (3, 6), (4, 5), (4, 11), (3, 0)])
def test_output_state(fn, n, k):
    """Prompt: n+1 qubits; output is |1> on qubit n and integer k on qubits 0..n-1 (qubit 0 = LSB)."""
    g.assert_state(g.state_of(fn(n, k), n + 1), g.ket(n + 1, k | (1 << n)))
