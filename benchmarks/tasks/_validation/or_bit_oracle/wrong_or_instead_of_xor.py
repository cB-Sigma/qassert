# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Combines the two terms with OR instead of XOR.
from qiskit import QuantumCircuit


def oracle() -> QuantumCircuit:
    qc = QuantumCircuit(4)
    # y ^= t OR x2 = t ^ x2 ^ (t AND x2), with t = x0 AND NOT x1
    qc.x(1)
    qc.ccx(0, 1, 3)
    qc.mcx([0, 1, 2], 3)
    qc.x(1)
    qc.cx(2, 3)
    return qc
