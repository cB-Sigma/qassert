# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `tp_route_line`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("compile_to_line")


CASES = {
    "three": (3, [("h", [0]), ("cx", [0, 2]), ("t", [2]), ("cx", [2, 0]), ("rz", [1], [0.4]), ("cz", [0, 1])]),
    "four_star": (4, [("h", [0]), ("cx", [0, 1]), ("cx", [0, 2]), ("cx", [0, 3]), ("rz", [3], [0.3]),
                      ("cx", [3, 1]), ("h", [2])]),
    "five": (5, [("h", [4]), ("cx", [4, 0]), ("t", [0]), ("cx", [1, 3]), ("cz", [0, 2]), ("rz", [2], [1.1]),
                 ("cx", [2, 4]), ("h", [1]), ("cx", [3, 0])]),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_same_unitary_without_permutation(fn, case):
    """Prompt (1, 4): n qubits; Operator(output) equals the input unitary up to global phase."""
    n, ops = CASES[case]
    g.assert_unitary(g.unitary_of(fn(g.circuit_from_ops(n, ops)), n), g.np_unitary(n, ops))


@pytest.mark.parametrize("case", sorted(CASES))
def test_basis_and_connectivity(fn, case):
    """Prompt (2, 3): only cx, rz, sx, x; cx only between neighbouring qubits."""
    n, ops = CASES[case]
    out = fn(g.circuit_from_ops(n, ops))
    g.assert_only_gates(out, {"cx", "rz", "sx", "x"})
    for inst in out.data:
        if inst.operation.name == "cx":
            a, b = (out.find_bit(q).index for q in inst.qubits)
            assert abs(a - b) == 1, f"cx between non-neighbouring qubits {a} and {b}"
