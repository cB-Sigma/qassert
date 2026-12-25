# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Applies U**(2**(n-1-j)) from counting qubit j: controlled powers in the wrong order.
import math

from qiskit import QuantumCircuit


def _qft(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for t in reversed(range(n)):
        qc.h(t)
        for c in reversed(range(t)):
            qc.cp(math.pi / 2 ** (t - c), c, t)
    for q in range(n // 2):
        qc.swap(q, n - 1 - q)
    return qc


def qpe(n: int, k: int) -> QuantumCircuit:
    qc = QuantumCircuit(n + 1)
    qc.x(n)
    qc.h(range(n))
    for j in range(n):
        qc.cp(2 * math.pi * k / 2 ** n * 2 ** (n - 1 - j), j, n)
    qc.compose(_qft(n).inverse(), range(n), inplace=True)
    return qc
