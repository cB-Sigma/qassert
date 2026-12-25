# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: builds the bound circuit directly on each call
from qiskit import QuantumCircuit


def bound(t: float, p: float) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.ry(t, 0)
    qc.cx(0, 1)
    qc.rz(p, 1)
    return qc
