# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: CX points from qubit 0 to qubit 2.
from qiskit import QuantumCircuit


def controlled_y() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.sdg(0)
    qc.cx(0, 2)
    qc.s(0)
    return qc
