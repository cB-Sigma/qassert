# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit, transpile


# optimization_level=1: levels 2 and 3 remove swap gates and record them only as a
# final layout, which changes Operator(circuit).
def to_basis(qc: QuantumCircuit) -> QuantumCircuit:
    return transpile(qc, basis_gates=["rz", "sx", "cx"], optimization_level=1)
