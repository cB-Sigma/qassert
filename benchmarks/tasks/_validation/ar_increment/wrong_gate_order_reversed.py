# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Flips the low bit first and then propagates: this is the decrement circuit.
from qiskit import QuantumCircuit


def increment(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.x(0)
    for t in range(1, n):
        qc.mcx(list(range(t)), t)
    return qc
