# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `sp_basis_state_textbook`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("basis_state")


@pytest.mark.parametrize("bits", ["1", "10", "01", "110", "0010", "01101", "111"])
def test_basis_state(fn, bits):
    """Prompt: len(bits) qubits; qubit i ends in the value bits[i]."""
    n = len(bits)
    index = sum(int(b) << i for i, b in enumerate(bits))
    g.assert_state(g.state_of(fn(bits), n), g.ket(n, index))
