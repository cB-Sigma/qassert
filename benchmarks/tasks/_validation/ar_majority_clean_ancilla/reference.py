# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit


def majority() -> QuantumCircuit:
    qc = QuantumCircuit(5)
    qc.ccx(0, 1, 3)   # MAJ = ab ^ ac ^ bc
    qc.ccx(0, 2, 3)
    qc.ccx(1, 2, 3)
    return qc
