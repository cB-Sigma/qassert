# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Rotates every qubit to P(1) = k/n independently: a product state with binomial weights, not a Dicke state.
import math

from qiskit import QuantumCircuit


def dicke(n: int, k: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.ry(2 * math.asin(math.sqrt(k / n)), q)
    return qc
