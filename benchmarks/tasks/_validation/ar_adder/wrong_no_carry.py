# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Bitwise XOR instead of addition: carries are dropped.
from qiskit import QuantumCircuit


def adder(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(2 * n)
    for i in range(n):
        qc.cx(i, n + i)
    return qc
