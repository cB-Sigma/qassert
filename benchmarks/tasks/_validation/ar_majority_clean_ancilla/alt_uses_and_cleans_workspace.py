# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: really uses the workspace qubit and uncomputes it
from qiskit import QuantumCircuit


def majority() -> QuantumCircuit:
    qc = QuantumCircuit(5)
    # MAJ(a, b, c) = ab XOR c(a XOR b)
    qc.ccx(0, 1, 3)
    qc.cx(0, 4)
    qc.cx(1, 4)        # workspace = a XOR b
    qc.ccx(2, 4, 3)
    qc.cx(1, 4)
    qc.cx(0, 4)        # workspace back to 0
    return qc
