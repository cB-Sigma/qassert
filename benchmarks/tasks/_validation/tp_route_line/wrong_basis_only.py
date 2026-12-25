# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Translates the gates but ignores connectivity.
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap


def compile_to_line(qc: QuantumCircuit) -> QuantumCircuit:
    return transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1)
