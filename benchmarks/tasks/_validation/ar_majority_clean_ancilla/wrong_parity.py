# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Computes the parity a XOR b XOR c instead of the majority.
from qiskit import QuantumCircuit


def majority() -> QuantumCircuit:
    qc = QuantumCircuit(5)
    qc.cx(0, 3)
    qc.cx(1, 3)
    qc.cx(2, 3)
    return qc
