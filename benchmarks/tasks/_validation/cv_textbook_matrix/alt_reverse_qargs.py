# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: Operator.reverse_qargs
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


def from_textbook_matrix(m: np.ndarray) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.unitary(Operator(m).reverse_qargs(), [0, 1])
    return qc
