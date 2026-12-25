# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Reads the string in Qiskit print order (bits[0] = highest qubit).
from qiskit import QuantumCircuit


def basis_state(bits: str) -> QuantumCircuit:
    n = len(bits)
    qc = QuantumCircuit(n)
    for i, b in enumerate(bits):
        if b == "1":
            qc.x(n - 1 - i)
    return qc
