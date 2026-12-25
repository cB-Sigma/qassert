# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Has the minus sign but on the wrong pair: prepares (|00> - |11>)/sqrt(2).
from qiskit import QuantumCircuit


def bell_psi_minus() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.z(0)
    return qc
