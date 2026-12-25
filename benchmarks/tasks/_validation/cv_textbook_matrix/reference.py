# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
import numpy as np
from qiskit import QuantumCircuit


def from_textbook_matrix(m: np.ndarray) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.unitary(m, [1, 0])   # first listed qubit is the least significant index bit
    return qc
