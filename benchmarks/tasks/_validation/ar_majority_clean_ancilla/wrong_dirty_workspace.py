# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Computes a AND b into the workspace qubit and never uncomputes it.
from qiskit import QuantumCircuit


def majority() -> QuantumCircuit:
    qc = QuantumCircuit(5)
    qc.ccx(0, 1, 4)
    qc.cx(4, 3)
    qc.ccx(0, 2, 3)
    qc.ccx(1, 2, 3)
    return qc
