# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Right state, but loaded with initialize, which the prompt forbids.
import math

from qiskit import QuantumCircuit


def w3() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    amp = 1 / math.sqrt(3)
    qc.initialize([0, amp, amp, 0, amp, 0, 0, 0], [0, 1, 2])
    return qc
