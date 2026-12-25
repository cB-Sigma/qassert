# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Translates to u/cx instead of rz/sx/cx.
from qiskit import QuantumCircuit, transpile


def to_basis(qc: QuantumCircuit) -> QuantumCircuit:
    return transpile(qc, basis_gates=["u", "cx"], optimization_level=1)
