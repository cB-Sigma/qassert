# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `tp_logical_unitary`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("logical_unitary")


from qiskit import transpile
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap

OPS = [("h", [0]), ("cx", [0, 1]), ("cx", [0, 2]), ("cx", [0, 3]), ("rz", [3], [0.3]), ("cx", [3, 1]),
       ("h", [2]), ("t", [1]), ("cx", [2, 0])]


def _transpiled(seed):
    return transpile(g.circuit_from_ops(4, OPS), coupling_map=CouplingMap.from_line(4),
                     basis_gates=["cx", "rz", "sx", "x"], seed_transpiler=seed, optimization_level=1)


def _is_expected(mat):
    try:
        g.assert_unitary(mat, g.np_unitary(4, OPS))
    except AssertionError:
        return False
    return True


def test_fixture_is_nontrivial():
    """Grader self-check (not a prompt requirement): the transpiled inputs really are permuted."""
    assert all(not _is_expected(Operator(_transpiled(seed)).data) for seed in (0, 3)), \
        "grader bug: transpile produced a trivial layout, the task no longer tests anything"


@pytest.mark.parametrize("seed", [0, 3])
def test_logical_unitary(fn, seed):
    """Prompt: returns the (2^n, 2^n) unitary of the original logical circuit, up to global phase."""
    out = np.asarray(fn(_transpiled(seed)))
    assert out.shape == (16, 16), f"expected shape (16, 16), got {out.shape}"
    g.assert_unitary(out, g.np_unitary(4, OPS))
