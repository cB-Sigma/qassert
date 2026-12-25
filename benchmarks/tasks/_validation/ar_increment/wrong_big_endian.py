# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Treats qubit n-1 as the least significant bit.
from qiskit import QuantumCircuit


def increment(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for t in range(n - 1):
        qc.mcx(list(range(t + 1, n)), t)
    qc.x(n - 1)
    return qc
