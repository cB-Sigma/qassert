# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `ar_full_adder`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("full_adder")


def test_mapping(fn):
    """Prompt: on the 8 inputs with q3=0: q2 = a^b^cin, q3 = MAJ(a,b,cin), q0,q1 unchanged; one global phase."""
    u = g.unitary_of(fn(), 4)
    expected = np.zeros((16, 8), dtype=complex)
    for i in range(8):
        a, b, c = g.bit(i, 0), g.bit(i, 1), g.bit(i, 2)
        out = a | (b << 1) | ((a ^ b ^ c) << 2) | (int(a + b + c >= 2) << 3)
        expected[out, i] = 1
    got = u[:, :8]
    tr = np.trace(expected.conj().T @ got)
    assert abs(tr) > 1e-9, "outputs are wrong on the 8 graded inputs"
    got = got * (tr.conjugate() / abs(tr))
    assert np.allclose(got, expected, atol=1e-6), "wrong output on at least one of the 8 graded inputs"
