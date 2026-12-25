# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit


def _increment_from(qc: QuantumCircuit, low: int, n: int) -> None:
    for t in reversed(range(low + 1, n)):
        qc.mcx(list(range(low, t)), t)
    qc.x(low)


def add_const(n: int, c: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for i in range(n):
        if (c >> i) & 1:
            _increment_from(qc, i, n)
    return qc
