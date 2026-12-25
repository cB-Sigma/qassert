# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: No X conjugation: always marks |1...1> whatever `marked` is.
from qiskit import QuantumCircuit


def phase_oracle(n: int, marked: str) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)
    return qc
