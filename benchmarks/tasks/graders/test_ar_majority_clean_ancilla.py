# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `ar_majority_clean_ancilla`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("majority")


def test_mapping(fn):
    """Prompt: on the 16 inputs with q4=0: q3 ^= MAJ(q0,q1,q2), q0-q2 unchanged, q4 back to 0; one global phase."""
    u = g.unitary_of(fn(), 5)
    expected = np.zeros((32, 16), dtype=complex)
    for i in range(16):
        a, b, c = g.bit(i, 0), g.bit(i, 1), g.bit(i, 2)
        expected[i ^ (int(a + b + c >= 2) << 3), i] = 1
    got = u[:, :16]
    tr = np.trace(expected.conj().T @ got)
    assert abs(tr) > 1e-9, "outputs are wrong on the 16 graded inputs"
    got = got * (tr.conjugate() / abs(tr))
    assert np.allclose(got, expected, atol=1e-6), "wrong output (or workspace qubit not restored) on a graded input"
