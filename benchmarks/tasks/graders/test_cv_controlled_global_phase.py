# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `cv_controlled_global_phase`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("controlled_gate")


@pytest.mark.parametrize("alpha,theta", [(0.7, 1.1), (-0.4, 2.3), (math.pi / 2, 0.5), (1.9, 0.0)])
def test_unitary(fn, alpha, theta):
    """Prompt: controlled-(e^{i alpha} RX(theta)), control qubit 0, target qubit 1, up to global phase."""
    u = np.exp(1j * alpha) * g.gate_matrix("rx", [theta])
    g.assert_unitary(g.unitary_of(fn(alpha, theta), 2), g.embed(2, g.controlled(u), [0, 1]))
