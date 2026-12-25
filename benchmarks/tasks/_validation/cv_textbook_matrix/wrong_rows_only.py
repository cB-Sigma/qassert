# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Reorders the rows to Qiskit order but not the columns.
import numpy as np
from qiskit import QuantumCircuit


def from_textbook_matrix(m: np.ndarray) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.unitary(np.asarray(m)[[0, 2, 1, 3], :], [0, 1])
    return qc
