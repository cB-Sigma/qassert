# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: System left in |0>, whose eigenvalue is 1: the bias is always 0.
from qiskit import QuantumCircuit


def hadamard_test_imag(theta: float) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.sdg(0)
    qc.cp(theta, 0, 1)
    qc.h(0)
    return qc
