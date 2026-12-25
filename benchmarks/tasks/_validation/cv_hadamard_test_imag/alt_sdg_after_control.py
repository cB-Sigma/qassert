# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: applies sdg after the controlled gate instead of before it
import math

from qiskit import QuantumCircuit


def hadamard_test_imag(theta: float) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.x(1)
    qc.h(0)
    qc.cp(theta, 0, 1)
    qc.sdg(0)
    qc.h(0)
    return qc
