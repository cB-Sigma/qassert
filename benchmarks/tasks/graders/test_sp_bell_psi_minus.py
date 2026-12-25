# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `sp_bell_psi_minus`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("bell_psi_minus")


def test_state(fn):
    """Prompt: 2 qubits, output (|01> - |10>)/sqrt(2) with kets |q1 q0>, global phase ignored."""
    expected = np.zeros(4, dtype=complex)
    expected[0b01] = 1 / math.sqrt(2)
    expected[0b10] = -1 / math.sqrt(2)
    g.assert_state(g.state_of(fn(), 2), expected)
