# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Writes the sum into qubit 2 before using it as carry-in for the carry.
from qiskit import QuantumCircuit


def full_adder() -> QuantumCircuit:
    qc = QuantumCircuit(4)
    qc.ccx(0, 1, 3)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.ccx(1, 2, 3)
    qc.cx(0, 1)
    return qc
