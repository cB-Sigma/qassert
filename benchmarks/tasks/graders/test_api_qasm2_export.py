# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `api_qasm2_export`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("ghz_qasm")


from qiskit import qasm2


def test_program(fn):
    """Prompt: str accepted by qiskit.qasm2.loads; 3 qubits; no measurements; prepares GHZ."""
    text = fn()
    assert isinstance(text, str), f"expected a str, got {type(text).__name__}"
    qc = qasm2.loads(text)
    expected = np.zeros(8, dtype=complex)
    expected[0] = expected[7] = 1 / math.sqrt(2)
    g.assert_state(g.state_of(qc, 3), expected)
