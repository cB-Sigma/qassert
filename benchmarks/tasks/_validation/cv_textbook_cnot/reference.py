# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit


def textbook_cnot() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.cx(1, 0)   # in Qiskit's index order this matrix has its control on qubit 1
    return qc
