# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Uses theta = acos(...) instead of 2*acos(...): amplitudes are not equal.
import math

from qiskit import QuantumCircuit


def w_state(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.x(0)
    for i in range(n - 1):
        theta = math.acos(math.sqrt(1 / (n - i)))
        qc.cry(theta, i, i + 1)
        qc.cx(i + 1, i)
    return qc
