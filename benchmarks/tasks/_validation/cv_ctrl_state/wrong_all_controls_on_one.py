# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Plain triple-controlled X: fires on q2 = 1 instead of q2 = 0.
from qiskit import QuantumCircuit
from qiskit.circuit.library import XGate


def selective_x() -> QuantumCircuit:
    qc = QuantumCircuit(4)
    qc.mcx([0, 1, 2], 3)
    return qc
