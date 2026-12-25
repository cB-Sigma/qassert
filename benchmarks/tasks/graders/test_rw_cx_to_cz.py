# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `rw_cx_to_cz`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("to_cz_basis")


CASES = {
    "two_qubits": (2, [("h", [0]), ("cx", [0, 1]), ("t", [1]), ("cx", [1, 0]), ("s", [0])]),
    "three_qubits": (3, [("h", [0]), ("cx", [0, 2]), ("rz", [2], [0.7]), ("cx", [2, 1]), ("x", [1]),
                         ("cx", [0, 1]), ("t", [0]), ("h", [2])]),
    "four_qubits": (4, [("cx", [3, 0]), ("s", [3]), ("h", [1]), ("cx", [1, 2]), ("rz", [0], [-1.3]),
                        ("cx", [2, 3]), ("t", [2]), ("cx", [0, 1])]),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_same_unitary(fn, case):
    """Prompt: same unitary as the input up to global phase, same qubits."""
    n, ops = CASES[case]
    out = fn(g.circuit_from_ops(n, ops))
    g.assert_unitary(g.unitary_of(out, n), g.np_unitary(n, ops))


@pytest.mark.parametrize("case", sorted(CASES))
def test_gate_set(fn, case):
    """Prompt: no cx; only h, x, s, t, rz, cz allowed."""
    n, ops = CASES[case]
    g.assert_only_gates(fn(g.circuit_from_ops(n, ops)), {"h", "x", "s", "t", "rz", "cz"})
