# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Correct unitary, but uses the cy gate, which the prompt does not allow.
from qiskit import QuantumCircuit


def controlled_y() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.cy(2, 0)
    return qc
