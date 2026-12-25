# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `api_estimator_pauli`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("expectation")


@pytest.mark.parametrize("theta", [0.0, 0.5, 1.2, 2.8, -0.7])
def test_value(fn, theta):
    """Prompt: <Z on qubit 0 * X on qubit 1> for RY(theta) on q0, RY(pi/3) on q1, within 1e-6."""
    # <Z> of RY(a)|0> is cos(a); <X> of RY(b)|0> is sin(b).
    expected = math.cos(theta) * math.sin(math.pi / 3)
    value = fn(theta)
    assert isinstance(value, (float, np.floating)), f"expected a float, got {type(value).__name__}"
    assert abs(value - expected) < 1e-6, f"got {value:.8f}, expected {expected:.8f}"
