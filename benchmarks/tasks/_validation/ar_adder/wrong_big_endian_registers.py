# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Treats the highest qubit of each register as its least significant bit.
from qiskit import QuantumCircuit


def adder(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(2 * n)
    a = list(reversed(range(n)))
    b = list(reversed(range(n, 2 * n)))
    for i in range(n):
        for t in reversed(range(i + 1, n)):
            qc.mcx([a[i]] + [b[j] for j in range(i, t)], b[t])
        qc.cx(a[i], b[i])
    return qc
