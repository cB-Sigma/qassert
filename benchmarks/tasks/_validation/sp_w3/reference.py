# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
import math

from qiskit import QuantumCircuit


def w3() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.ry(2 * math.asin(1 / math.sqrt(3)), 0)  # P(q0 = 1) = 1/3
    qc.x(0)
    qc.ch(0, 1)                                 # if q0 = 0: q1 -> (|0> + |1>)/sqrt(2)
    qc.x(1)
    qc.ccx(0, 1, 2)                             # if q0 = q1 = 0: q2 -> 1
    qc.x(0)
    qc.x(1)
    return qc
