# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Uses Statevector.from_label(bits), whose labels are in Qiskit print order, so qubits are reversed.
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def basis_state(bits: str) -> QuantumCircuit:
    qc = QuantumCircuit(len(bits))
    qc.initialize(Statevector.from_label(bits), range(len(bits)))
    return qc
