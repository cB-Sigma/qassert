# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: moves one excitation along the chain with controlled rotations
import math

from qiskit import QuantumCircuit


def w3() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.cry(2 * math.acos(math.sqrt(1 / 3)), 0, 1)
    qc.cx(1, 0)
    qc.cry(2 * math.acos(math.sqrt(1 / 2)), 1, 2)
    qc.cx(2, 1)
    return qc
