# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `sp_ry_angle`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("rotated")


@pytest.mark.parametrize("theta", [0.3, 1.0, math.pi / 2, 2.0, -0.7])
def test_state(fn, theta):
    """Prompt: 1 qubit, output cos(theta)|0> + sin(theta)|1>, global phase ignored."""
    expected = np.array([math.cos(theta), math.sin(theta)], dtype=complex)
    g.assert_state(g.state_of(fn(theta), 1), expected)
