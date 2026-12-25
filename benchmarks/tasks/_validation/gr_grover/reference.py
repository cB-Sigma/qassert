# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
import math

from qiskit import QuantumCircuit


def grover(n: int, marked: str) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(range(n))
    zeros = [q for q, ch in enumerate(reversed(marked)) if ch == "0"]
    for _ in range(math.floor(math.pi / 4 * math.sqrt(2 ** n))):
        if zeros:
            qc.x(zeros)
        qc.h(n - 1)
        qc.mcx(list(range(n - 1)), n - 1)
        qc.h(n - 1)
        if zeros:
            qc.x(zeros)
        qc.h(range(n))
        qc.x(range(n))
        qc.h(n - 1)
        qc.mcx(list(range(n - 1)), n - 1)
        qc.h(n - 1)
        qc.x(range(n))
        qc.h(range(n))
    return qc
