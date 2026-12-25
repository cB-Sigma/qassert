# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit


def conjugate(a: QuantumCircuit, b: QuantumCircuit) -> QuantumCircuit:
    qc = QuantumCircuit(a.num_qubits)
    qc.compose(a.inverse(), inplace=True)   # rightmost factor acts first
    qc.compose(b, inplace=True)
    qc.compose(a, inplace=True)
    return qc
