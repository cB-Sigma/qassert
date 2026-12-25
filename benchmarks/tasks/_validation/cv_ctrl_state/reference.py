# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit
from qiskit.circuit.library import XGate


def selective_x() -> QuantumCircuit:
    qc = QuantumCircuit(4)
    # ctrl_state is read like a Qiskit bitstring: its rightmost character is the first control
    qc.append(XGate().control(3, ctrl_state="011"), [0, 1, 2, 3])
    return qc
