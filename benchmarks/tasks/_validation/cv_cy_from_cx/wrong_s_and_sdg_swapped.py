# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: S before and Sdg after gives S^dagger X S = -Y, so this is controlled-(-Y).
from qiskit import QuantumCircuit


def controlled_y() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.s(0)
    qc.cx(2, 0)
    qc.sdg(0)
    return qc
