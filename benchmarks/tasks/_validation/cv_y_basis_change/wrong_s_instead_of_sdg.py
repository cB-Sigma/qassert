# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: S then H sends |+i> to |1> and |-i> to |0>: outcomes are swapped.
from qiskit import QuantumCircuit


def y_basis_change() -> QuantumCircuit:
    qc = QuantumCircuit(1)
    qc.s(0)
    qc.h(0)
    return qc
