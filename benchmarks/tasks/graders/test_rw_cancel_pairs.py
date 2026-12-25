# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `rw_cancel_pairs`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("optimize")


# (num_qubits, gate list, number of gates the prompt's procedure leaves)
CASES = {
    "simple": (2, [("h", [0]), ("h", [0]), ("cx", [0, 1]), ("cx", [0, 1]), ("x", [1])], 1),
    "cx_direction": (2, [("cx", [0, 1]), ("cx", [1, 0]), ("cx", [0, 1]), ("h", [0]), ("x", [1]), ("x", [1]),
                         ("h", [0])], 3),
    "blocked_and_nested": (3, [("h", [0]), ("x", [0]), ("x", [0]), ("h", [0]), ("cx", [1, 2]), ("z", [2]),
                               ("cx", [1, 2]), ("t", [1]), ("t", [1]), ("cx", [0, 1]), ("cx", [0, 1])], 5),
    "nothing_to_do": (2, [("h", [0]), ("cx", [0, 1]), ("h", [0]), ("t", [1]), ("x", [0])], 5),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_same_unitary(fn, case):
    """Prompt (1): same unitary as the input up to global phase, same qubits."""
    n, ops, _ = CASES[case]
    g.assert_unitary(g.unitary_of(fn(g.circuit_from_ops(n, ops)), n), g.np_unitary(n, ops))


@pytest.mark.parametrize("case", sorted(CASES))
def test_gate_set(fn, case):
    """Prompt (2): only h, x, z, t, cx gates."""
    n, ops, _ = CASES[case]
    g.assert_only_gates(fn(g.circuit_from_ops(n, ops)), {"h", "x", "z", "t", "cx"})


@pytest.mark.parametrize("case", sorted(CASES))
def test_gate_count(fn, case):
    """Prompt (3): at most as many gates as repeated adjacent-pair cancellation leaves."""
    n, ops, bound = CASES[case]
    out = fn(g.circuit_from_ops(n, ops))
    size = sum(1 for inst in out.data if inst.operation.name != "barrier")
    assert size <= bound, f"{size} gates left, the procedure in the prompt leaves {bound}"
