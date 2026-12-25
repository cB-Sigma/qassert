# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit


def controlled_gate(alpha: float, theta: float) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.crx(theta, 0, 1)
    qc.p(alpha, 0)   # the phase of U becomes a relative phase on the control
    return qc
