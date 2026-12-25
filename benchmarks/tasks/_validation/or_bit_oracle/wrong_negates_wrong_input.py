# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Negation on x0 instead of x1: computes ((NOT x0) AND x1) XOR x2.
from qiskit import QuantumCircuit


def oracle() -> QuantumCircuit:
    qc = QuantumCircuit(4)
    qc.x(0)
    qc.ccx(0, 1, 3)
    qc.x(0)
    qc.cx(2, 3)
    return qc
