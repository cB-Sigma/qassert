# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit


def basis_state(bits: str) -> QuantumCircuit:
    qc = QuantumCircuit(len(bits))
    for i, b in enumerate(bits):
        if b == "1":
            qc.x(i)
    return qc
