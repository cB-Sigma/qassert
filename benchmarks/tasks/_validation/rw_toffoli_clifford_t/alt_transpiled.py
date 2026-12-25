# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: lets the transpiler produce the Clifford+T circuit
from qiskit import QuantumCircuit, transpile


def toffoli() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    return transpile(qc, basis_gates=["h", "t", "tdg", "cx"], optimization_level=0)
