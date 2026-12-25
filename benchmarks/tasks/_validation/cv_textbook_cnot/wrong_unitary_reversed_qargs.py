# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Over-corrects: loads the matrix with qubits [1, 0], which reverses it.
import numpy as np
from qiskit import QuantumCircuit


def textbook_cnot() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.unitary(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]), [1, 0])
    return qc
