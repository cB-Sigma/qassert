# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Gives qubit q the weight 2**(n-1-q): correct for a big-endian register, not Qiskit's.
import math

from qiskit import QuantumCircuit


def fourier_state(n: int, k: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
        qc.p(2 * math.pi * k * 2 ** (n - 1 - q) / 2 ** n, q)
    return qc
