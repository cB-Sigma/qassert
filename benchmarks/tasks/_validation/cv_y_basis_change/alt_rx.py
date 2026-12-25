# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: a single rx(pi/2)
import math

from qiskit import QuantumCircuit


def y_basis_change() -> QuantumCircuit:
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2, 0)
    return qc
