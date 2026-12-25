# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `rw_cx_direction`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("fix_direction")


CASES = {
    "two_qubits": (2, [("h", [0]), ("cx", [1, 0]), ("t", [0]), ("cx", [0, 1])]),
    "three_qubits": (3, [("cx", [2, 0]), ("s", [1]), ("cx", [1, 0]), ("h", [2]), ("cx", [2, 1]), ("x", [0]),
                         ("cx", [0, 2])]),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_same_unitary(fn, case):
    """Prompt: same unitary as the input up to global phase, same qubits."""
    n, ops = CASES[case]
    g.assert_unitary(g.unitary_of(fn(g.circuit_from_ops(n, ops)), n), g.np_unitary(n, ops))


@pytest.mark.parametrize("case", sorted(CASES))
def test_direction_and_gate_set(fn, case):
    """Prompt: only h, s, t, x, cx; every cx has control index < target index."""
    n, ops = CASES[case]
    out = fn(g.circuit_from_ops(n, ops))
    g.assert_only_gates(out, {"h", "s", "t", "x", "cx"})
    for inst in out.data:
        if inst.operation.name == "cx":
            c, t = (out.find_bit(q).index for q in inst.qubits)
            assert c < t, f"cx with control {c} and target {t}"
