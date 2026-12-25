# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: negates qubit 2 around a plain multi-controlled X
from qiskit import QuantumCircuit


def selective_x() -> QuantumCircuit:
    qc = QuantumCircuit(4)
    qc.x(2)
    qc.mcx([0, 1, 2], 3)
    qc.x(2)
    return qc
