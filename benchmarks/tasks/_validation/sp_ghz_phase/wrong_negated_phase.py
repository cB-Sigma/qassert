# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Sign of the angle flipped: relative phase is exp(-i*phi).
from qiskit import QuantumCircuit


def ghz_phase(n: int, phi: float) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.rz(-phi, 0)
    return qc
