# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: rx(2*theta) gives cos(theta)|0> - i sin(theta)|1>: right probabilities, wrong relative phase.
from qiskit import QuantumCircuit


def rotated(theta: float) -> QuantumCircuit:
    qc = QuantumCircuit(1)
    qc.rx(2 * theta, 0)
    return qc
