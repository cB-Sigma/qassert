# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit


def rotated(theta: float) -> QuantumCircuit:
    qc = QuantumCircuit(1)
    qc.ry(2 * theta, 0)
    return qc
