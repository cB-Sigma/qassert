# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `sp_amplitudes_textbook`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("prepare")


def test_state(fn):
    """Prompt: sqrt(1/3)|q0=1,q1=0,q2=0> + i sqrt(2/3)|q0=0,q1=1,q2=1>, global phase ignored."""
    expected = np.zeros(8, dtype=complex)
    expected[1 << 0] = math.sqrt(1 / 3)
    expected[(1 << 1) | (1 << 2)] = 1j * math.sqrt(2 / 3)
    g.assert_state(g.state_of(fn(), 3), expected)
