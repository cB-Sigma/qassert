# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: puts the phase in a sub-circuit's global_phase and lets .control() handle it
from qiskit import QuantumCircuit


def controlled_gate(alpha: float, theta: float) -> QuantumCircuit:
    u = QuantumCircuit(1, global_phase=alpha)
    u.rx(theta, 0)
    qc = QuantumCircuit(2)
    qc.append(u.to_gate().control(1), [0, 1])
    return qc
