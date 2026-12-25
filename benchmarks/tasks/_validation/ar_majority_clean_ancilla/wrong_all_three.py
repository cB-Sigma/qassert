# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Flips the target only when all three inputs are 1.
from qiskit import QuantumCircuit


def majority() -> QuantumCircuit:
    qc = QuantumCircuit(5)
    qc.mcx([0, 1, 2], 3)
    return qc
