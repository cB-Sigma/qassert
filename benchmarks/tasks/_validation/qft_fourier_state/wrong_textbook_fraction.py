# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Uses the textbook 0.k_1k_2... angle 2*pi*k / 2**(q+1) on qubit q, i.e. weights reversed.
import math

from qiskit import QuantumCircuit


def fourier_state(n: int, k: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
        qc.p(2 * math.pi * k / 2 ** (q + 1), q)
    return qc
