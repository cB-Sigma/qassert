# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `cv_cy_from_cx`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("controlled_y")


def test_unitary(fn):
    """Prompt: 3 qubits; controlled-Y with control qubit 2, target qubit 0, up to global phase."""
    expected = g.embed(3, g.controlled(g.gate_matrix("y")), [2, 0])
    g.assert_unitary(g.unitary_of(fn(), 3), expected)


def test_gate_set(fn):
    """Prompt: only cx, s and sdg gates."""
    g.assert_only_gates(fn(), {"cx", "s", "sdg"})
