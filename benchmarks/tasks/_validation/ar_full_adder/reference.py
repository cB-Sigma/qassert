# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit


def full_adder() -> QuantumCircuit:
    qc = QuantumCircuit(4)
    qc.ccx(0, 1, 3)   # carry ^= a b
    qc.cx(0, 1)       # q1 = a ^ b
    qc.ccx(1, 2, 3)   # carry ^= (a ^ b) cin
    qc.cx(1, 2)       # q2 = a ^ b ^ cin
    qc.cx(0, 1)       # restore b
    return qc
