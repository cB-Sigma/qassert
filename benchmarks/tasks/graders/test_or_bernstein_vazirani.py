# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `or_bernstein_vazirani`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("bernstein_vazirani")


def _oracle(s):
    n = len(s)
    return g.circuit_from_ops(n + 1, [("cx", [i, n]) for i in range(n) if s[i]])


@pytest.mark.parametrize("s", [[1], [0, 1], [1, 0], [0, 1, 1], [1, 0, 1, 0], [1, 1, 0, 0, 1], [0, 0, 0]])
def test_reads_secret(fn, s):
    """Prompt: n+1 qubits, n clbits; clbit i holds s_i with probability 1 (key rightmost char = s_0)."""
    n = len(s)
    qc = fn(_oracle(s))
    assert qc.num_qubits == n + 1, f"expected {n + 1} qubits, got {qc.num_qubits}"
    assert qc.num_clbits == n, f"expected {n} classical bits, got {qc.num_clbits}"
    dist = g.clbit_distribution(qc)
    key = "".join(str(s[i]) for i in reversed(range(n)))
    assert abs(dist.get(key, 0.0) - 1) < 1e-6, f"P({key}) = {dist.get(key, 0.0):.4f}; distribution {dist}"
