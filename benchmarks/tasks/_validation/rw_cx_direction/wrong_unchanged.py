# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Returns the input unchanged.
from qiskit import QuantumCircuit


def fix_direction(qc: QuantumCircuit) -> QuantumCircuit:
    return qc.copy()
