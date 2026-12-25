# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `cv_exact_phase_gate`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("phase_gate")


@pytest.mark.parametrize("theta", [0.3, 1.7, -0.9, math.pi])
def test_exact_matrix(fn, theta):
    """Prompt: Operator(circuit).data equals diag(1, e^{i theta}) exactly, global phase included."""
    expected = np.diag([1, np.exp(1j * theta)])
    g.assert_unitary(g.unitary_of(fn(theta), 1), expected, global_phase_ok=False)
