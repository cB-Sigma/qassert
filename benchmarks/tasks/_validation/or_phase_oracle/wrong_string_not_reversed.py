# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Treats marked[i] as qubit i, i.e. reads the string in the wrong direction.
from qiskit import QuantumCircuit


def phase_oracle(n: int, marked: str) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    zeros = [q for q, ch in enumerate(marked) if ch == "0"]
    if zeros:
        qc.x(zeros)
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)
    if zeros:
        qc.x(zeros)
    return qc
