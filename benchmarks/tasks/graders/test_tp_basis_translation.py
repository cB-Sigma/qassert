# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `tp_basis_translation`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("to_basis")


CASES = {
    "no_swap": (2, [("h", [0]), ("cz", [0, 1]), ("ry", [1], [0.3]), ("t", [0]), ("x", [1])]),
    "with_swap": (3, [("h", [0]), ("t", [1]), ("x", [2]), ("ccx", [0, 1, 2]), ("swap", [0, 2]), ("ry", [1], [0.3]),
                      ("cz", [1, 2])]),
    "swap_last": (4, [("ry", [0], [1.2]), ("cz", [0, 3]), ("h", [2]), ("ccx", [3, 2, 1]), ("t", [1]),
                      ("swap", [1, 3])]),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_same_unitary_without_permutation(fn, case):
    """Prompt (1, 3): n qubits; Operator(output) equals the input unitary up to global phase."""
    n, ops = CASES[case]
    g.assert_unitary(g.unitary_of(fn(g.circuit_from_ops(n, ops)), n), g.np_unitary(n, ops))


@pytest.mark.parametrize("case", sorted(CASES))
def test_gate_set(fn, case):
    """Prompt (2): only rz, sx and cx gates."""
    n, ops = CASES[case]
    g.assert_only_gates(fn(g.circuit_from_ops(n, ops)), {"rz", "sx", "cx"})
