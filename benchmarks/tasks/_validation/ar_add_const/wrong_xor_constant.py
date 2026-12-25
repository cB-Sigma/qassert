# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Applies X on the set bits of c: computes x XOR c, not x + c.
from qiskit import QuantumCircuit


def add_const(n: int, c: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for i in range(n):
        if (c >> i) & 1:
            qc.x(i)
    return qc
