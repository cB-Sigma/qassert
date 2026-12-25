# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: cx(0, 1): Qiskit's matrix for that is [[1,0,0,0],[0,0,0,1],[0,0,1,0],[0,1,0,0]].
from qiskit import QuantumCircuit


def textbook_cnot() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    return qc
