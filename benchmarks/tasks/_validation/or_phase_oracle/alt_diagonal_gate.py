# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: builds the diagonal directly
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate


def phase_oracle(n: int, marked: str) -> QuantumCircuit:
    diag = np.ones(2 ** n)
    diag[int(marked, 2)] = -1
    qc = QuantumCircuit(n)
    qc.append(DiagonalGate(list(diag)), range(n))
    return qc
