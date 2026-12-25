# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: different oracle construction and iteration formula
import math

from qiskit import QuantumCircuit


def grover(n: int, marked: str) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(range(n))
    zeros = [n - 1 - i for i, ch in enumerate(marked) if ch == "0"]
    iterations = round(math.pi / (4 * math.asin(1 / math.sqrt(2 ** n))) - 0.5)
    for _ in range(iterations):
        for q in zeros:
            qc.x(q)
        qc.mcp(math.pi, list(range(n - 1)), n - 1)
        for q in zeros:
            qc.x(q)
        qc.barrier()
        qc.h(range(n))
        qc.x(range(n))
        qc.mcp(math.pi, list(range(n - 1)), n - 1)
        qc.x(range(n))
        qc.h(range(n))
    return qc
