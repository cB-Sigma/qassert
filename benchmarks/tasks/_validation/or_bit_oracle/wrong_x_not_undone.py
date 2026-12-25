# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: The X on qubit 1 is never undone, so the input register is left changed.
from qiskit import QuantumCircuit


def oracle() -> QuantumCircuit:
    qc = QuantumCircuit(4)
    qc.x(1)
    qc.ccx(0, 1, 3)
    qc.cx(2, 3)
    return qc
