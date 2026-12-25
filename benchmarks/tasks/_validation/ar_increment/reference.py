# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit


def increment(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for t in reversed(range(1, n)):
        qc.mcx(list(range(t)), t)   # flip bit t if all lower bits are 1
    qc.x(0)
    return qc
