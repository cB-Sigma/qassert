# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `api_port_legacy_gates`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("ported")


def _u(theta, phi, lam):
    # Qiskit 0.x u3(theta, phi, lambda); u2(phi, lambda) = u3(pi/2, phi, lambda); u1(lambda) = u3(0, 0, lambda)
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -np.exp(1j * lam) * s],
                     [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]])


def test_unitary(fn):
    """Prompt: same unitary as the legacy function under Qiskit 0.x gate definitions, up to global phase."""
    steps = [
        g.embed(3, _u(0.4, 0.2, -0.3), [0]),
        g.embed(3, _u(math.pi / 2, 0.5, 1.1), [1]),
        g.embed(3, _u(0, 0, 0.7), [2]),
        g.embed(3, g.gate_matrix("cx"), [0, 1]),
        g.embed(3, g.controlled(_u(0, 0, 0.9)), [1, 2]),
        g.embed(3, g.gate_matrix("ccx"), [0, 1, 2]),
        g.embed(3, g.gate_matrix("ccx"), [2, 0, 1]),
    ]
    expected = np.eye(8, dtype=complex)
    for step in steps:
        expected = step @ expected
    g.assert_unitary(g.unitary_of(fn(), 3), expected)
