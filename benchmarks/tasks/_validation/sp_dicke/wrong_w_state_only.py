# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Ignores k and always prepares the W state (correct only for k = 1).
import math

from qiskit import QuantumCircuit


def dicke(n: int, k: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.x(0)
    for i in range(n - 1):
        qc.cry(2 * math.acos(math.sqrt(1 / (n - i))), i, i + 1)
        qc.cx(i + 1, i)
    return qc
