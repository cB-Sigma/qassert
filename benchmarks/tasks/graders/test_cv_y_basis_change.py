# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `cv_y_basis_change`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("y_basis_change")


def test_maps_y_eigenstates(fn):
    """Prompt: V|+i> = |0> and V|-i> = |1>, each up to a phase."""
    v = g.unitary_of(fn(), 1)
    plus_i = np.array([1, 1j]) / math.sqrt(2)
    minus_i = np.array([1, -1j]) / math.sqrt(2)
    g.assert_state(v @ plus_i, np.array([1, 0]), what="V|+i>")
    g.assert_state(v @ minus_i, np.array([0, 1]), what="V|-i>")
