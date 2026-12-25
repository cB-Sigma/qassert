# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Writes ctrl_state in q0 q1 q2 order ('110'), but its rightmost character is the first control.
from qiskit import QuantumCircuit
from qiskit.circuit.library import XGate


def selective_x() -> QuantumCircuit:
    qc = QuantumCircuit(4)
    qc.append(XGate().control(3, ctrl_state="110"), [0, 1, 2, 3])
    return qc
