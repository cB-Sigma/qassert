# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Final swaps omitted: the output is bit-reversed.
import math

from qiskit import QuantumCircuit


def qft(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for t in reversed(range(n)):
        qc.h(t)
        for c in reversed(range(t)):
            qc.cp(math.pi / 2 ** (t - c), c, t)
    pass
    return qc
