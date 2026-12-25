# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Right basis states and probabilities, but the factor i is missing.
import math

from qiskit import QuantumCircuit


def prepare() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.ry(2 * math.asin(math.sqrt(2 / 3)), 1)
    qc.cx(1, 2)
    qc.x(0)
    qc.cx(1, 0)
    return qc
