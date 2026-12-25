# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: uses initialize with an integer built in Qiskit order
from qiskit import QuantumCircuit


def basis_state(bits: str) -> QuantumCircuit:
    n = len(bits)
    qc = QuantumCircuit(n)
    qc.initialize(int(bits[::-1], 2), range(n))
    return qc
