# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `or_phase_oracle`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("phase_oracle")


@pytest.mark.parametrize("n,marked", [(2, "10"), (2, "11"), (3, "110"), (3, "001"), (4, "0010"), (4, "1011")])
def test_unitary(fn, n, marked):
    """Prompt: n qubits; diagonal unitary with -1 on `marked` (rightmost char = qubit 0), +1 elsewhere."""
    diag = np.ones(2 ** n, dtype=complex)
    diag[sum(int(ch) << q for q, ch in enumerate(reversed(marked)))] = -1
    g.assert_unitary(g.unitary_of(fn(n, marked), n), np.diag(diag))
