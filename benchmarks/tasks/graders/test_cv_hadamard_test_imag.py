# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `cv_hadamard_test_imag`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("hadamard_test_imag")


@pytest.mark.parametrize("theta", [0.4, 1.3, -0.9, 2.5])
def test_ancilla_bias(fn, theta):
    """Prompt: 2 qubits, no measurements; P(q0=0) - P(q0=1) = sin(theta)."""
    probs = np.abs(g.state_of(fn(theta), 2)) ** 2
    bias = sum(p if g.bit(i, 0) == 0 else -p for i, p in enumerate(probs))
    assert abs(bias - math.sin(theta)) < 1e-6, f"P0 - P1 = {bias:.6f}, expected sin(theta) = {math.sin(theta):.6f}"
