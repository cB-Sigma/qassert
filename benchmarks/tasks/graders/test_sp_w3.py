# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `sp_w3`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("w3")


def test_state(fn):
    """Prompt: 3 qubits, output (|001> + |010> + |100>)/sqrt(3), global phase ignored."""
    expected = np.zeros(8, dtype=complex)
    expected[[1, 2, 4]] = 1 / math.sqrt(3)
    g.assert_state(g.state_of(fn(), 3), expected)


def test_built_from_gates(fn):
    """Prompt: no initialize / StatePreparation / UnitaryGate / reset at any nesting level."""
    g.assert_built_from_gates(fn())
