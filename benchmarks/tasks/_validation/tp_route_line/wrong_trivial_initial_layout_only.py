# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Pins the initial layout but does not undo the final routing permutation.
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap


def compile_to_line(qc: QuantumCircuit) -> QuantumCircuit:
    return transpile(qc, coupling_map=CouplingMap.from_line(qc.num_qubits),
                     basis_gates=["cx", "rz", "sx", "x"], seed_transpiler=1,
                     initial_layout=list(range(qc.num_qubits)))
