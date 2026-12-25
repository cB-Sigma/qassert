# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `api_assign_parameters`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("bound")


@pytest.mark.parametrize("t,p", [(0.3, 1.4), (1.4, 0.3), (2.0, -0.8)])
def test_bound_circuit(fn, t, p):
    """Prompt: 2 qubits, no free parameters, theta = t and phi = p; repeated calls work."""
    ops = [("ry", [0], [t]), ("cx", [0, 1]), ("rz", [1], [p])]
    g.assert_unitary(g.unitary_of(fn(t, p), 2), g.np_unitary(2, ops))
