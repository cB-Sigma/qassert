# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: rz with the circuit's global_phase set to compensate
from qiskit import QuantumCircuit


def phase_gate(theta: float) -> QuantumCircuit:
    qc = QuantumCircuit(1, global_phase=theta / 2)
    qc.rz(theta, 0)
    return qc
