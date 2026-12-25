# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: appends library gate objects
import math

from qiskit import QuantumCircuit
from qiskit.circuit.library import CCXGate, CPhaseGate, CXGate, PhaseGate, UGate


def ported() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.append(UGate(0.4, 0.2, -0.3), [0])
    qc.append(UGate(math.pi / 2, 0.5, 1.1), [1])
    qc.append(PhaseGate(0.7), [2])
    qc.append(CXGate(), [0, 1])
    qc.append(CPhaseGate(0.9), [1, 2])
    qc.append(CCXGate(), [0, 1, 2])
    qc.append(CCXGate(), [2, 0, 1])
    return qc
